# Monitoring

Phase 2 (work plan v4, section 5) drafted the Grafana dashboard and Prometheus alert rules
against a mock exporter. Phase 3 (work plan v5, 6.1) runs this stack on the ops VM: batch jobs
(the canary and drift_ingest_dag's checks) push model and drift metrics to the **Pushgateway**,
Prometheus scrapes it, and Grafana reads Prometheus plus Cloud Run's built-in service metrics
from Google Cloud Monitoring. There is no sidecar on Cloud Run. The automatic retraining trigger
is `check_thresholds` in `drift_ingest_dag`; Grafana's alerts are for people.

| File | What it is |
|---|---|
| `mock_service.py` | Mock of the serving API (v4 2.4): `POST /predict`, `GET /health`, and `GET /metrics` with the 2.4 metric names, counted from real traffic, plus any `*.prom` files in `--textfile-dir` (the canary's). Bad input is a 422 (a request, not a service error); any failure on its side is a counted 500. Standard library only |
| `prometheus/alert_rules.yml` | The **active** rules (8): service health (the local mock's), canary quality, and drift against Wikipedia train. Uses only metrics that exist today; Prometheus loads it |
| `prometheus/alert_rules_planned.yml` | The **planned** rules (7), not loaded yet: the canary retrain rule (waits on the promoted model's reference AUC), the two canary freshness rules (wait on a continuous canary schedule), the three drift rules on the `civil_start` reference (not built yet) and the delayed-label AUC rule (waits on a two-batch mean). All three `action: retrain` rules are here. The latency rule moved to Cloud Run's own metric, in Grafana |
| `prometheus/alert_rules_test.yml`, `alert_rules_planned_test.yml` | `promtool` unit tests: no flag-rate alert when traffic goes idle, service down fires, drift against Wikipedia train fires on the obfuscation scenario's PSI but not a normal batch's; a missing or stale canary fires (planned) |
| `prometheus/prometheus.yml` | Scrape config for the local stack: the mock and the Pushgateway; loads the active rules only |
| `prometheus/prometheus.ops.yml` | Scrape config for the ops VM: the Pushgateway only (no mock) |
| `grafana/dashboards/distillate_dashboard.json` | Dashboard: service (Cloud Run's built-in metrics from Cloud Monitoring: p50/p95 latency, requests, 5xx errors, instances), decisions (local mock only, since `/metrics` is off on Cloud Run), canary, drift. Panels that need Phase 3 metrics are titled "(planned)" |
| `grafana/provisioning/` | The two data sources (Prometheus, and Google Cloud Monitoring signing in as the ops VM's service account) and the dashboard provider |
| `grafana_rules.py`, `grafana/alerting/rules.yml` | Grafana alert rules **generated** from `prometheus/alert_rules.yml` (same PromQL, `for`, labels and annotations), so alerts can reach Slack: Prometheus here has no Alertmanager. Plus two rules on Cloud Run's own metrics (Cloud Monitoring data source): latency (`request_latencies`, p95 above 500 ms in every window with traffic over 15 minutes, at least two) and errors (`request_count`, more than 5% answered 5xx). Regenerate with `python grafana_rules.py`; a test fails if the file is stale |
| `grafana/alerting/contact_points.yml` | The Slack contact point (webhook from `SLACK_WEBHOOK_URL`, never in the repo) and the policy sending every alert to it. Ops VM only |
| `docker-compose.yml` | Prometheus, the **Pushgateway** (holds the canary's and drift checks' pushed metrics, saved across restarts) and Grafana. On the ops VM, `../ops/monitoring.ops.yaml` overrides it |
| `thresholds.md` | Every threshold and why it is set where it is |
| `tests/` | The mock follows 2.4; active rules and unplanned panels use only metrics that exist (canary names read from `canary.py`); the thresholds doc covers every rule |
| `ruff.toml` | Data-Pipeline's ruff settings, so lint gives the same result from the repo root or here |

CI: `.github/workflows/monitoring-ci.yml` runs ruff, the tests, and `promtool check rules` and
`promtool test rules` on every PR that touches this folder or `Data-Pipeline/scripts/canary.py`.

## Running it locally

From this folder:

```bash
# 1. The mock, serving the canary's metrics file too
python mock_service.py --host 0.0.0.0 --port 8000 --textfile-dir ../../Data-Pipeline/reports/canary

# 2. In another terminal, from Data-Pipeline: replay the canary sets against the mock
#    (127.0.0.1, not localhost: on Windows localhost tries IPv6 first, about 2 s per request)
python -m scripts.canary --url http://127.0.0.1:8000

# 3. Prometheus and Grafana
docker compose up -d
```

Prometheus is at http://localhost:9090 (Status > Rules shows the alert rules loaded), and
Grafana at http://localhost:3000 (admin / admin), dashboard "Distillate: service, canary and
drift". The mock's scores carry no signal, so canary AUCs against it sit near 0.5; the point is
the plumbing, not the numbers.

**Checked end to end:** the canary replayed all 6,000 real canary comments through the mock in
about 4 s with no errors (Wikipedia mean AUC 0.509; flag false positive rate about 11%, as the
mock is designed to flag), and Prometheus scraped the mock and loaded the rules with no errors.

Check and test the rule files with Prometheus's own tool:

```bash
docker run --rm -v "$PWD/prometheus:/p" --entrypoint promtool prom/prometheus:v2.55.1 check rules /p/alert_rules.yml /p/alert_rules_planned.yml
docker run --rm -v "$PWD/prometheus:/p" --entrypoint promtool prom/prometheus:v2.55.1 test rules /p/alert_rules_test.yml
```

## Tests

```bash
python -m pytest tests -v
```

Needs `pytest` and `pyyaml`, plus `pandas`, `numpy` and `scikit-learn` for the test that reads
`Data-Pipeline/scripts/canary.py` (all in Data-Pipeline's `requirements-dev.txt`).
