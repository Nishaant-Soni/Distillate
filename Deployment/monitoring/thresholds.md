# Alert thresholds

Every threshold in the alert rules, what it watches, and why it is set where it is (work plan
v4 section 5: "document the alert thresholds"). These are Phase 2 drafts against the mock;
Phase 3 revisits them once the live endpoint and real traffic exist.

The rules are in two files:

- `prometheus/alert_rules.yml`, **active**: Prometheus loads it. Every rule uses only metrics
  that exist today (the service's section 2.4 metrics and `scripts/canary.py`'s).
- `prometheus/alert_rules_planned.yml`, **planned**: not loaded yet. Each rule waits on a metric
  nothing emits yet, or on a continuous canary schedule. Move a rule into the active file once
  what it needs exists.
- `grafana/alerting/rules.yml`, **what actually notifies**: Grafana's alert rules, generated from
  the active file by `grafana_rules.py`, plus the latency alert on Cloud Run's own metric. They
  send to Slack (contact point in `grafana/alerting/contact_points.yml`), on the ops VM only.

Alerts are for people (work plan v5, 6.1): the automatic retraining trigger is the
`check_thresholds` task in `drift_ingest_dag`, which checks its own limits after each batch and
starts `retrain_dag` with a cooldown, without depending on any alert. Rules labelled
`action: retrain` mirror the conditions `check_thresholds` retrains on (canary AUC drop,
delayed-label AUC, PSI), so when one fires, people can see why a retrain started. All three are
planned, and none of them starts anything.

## Summary

| Alert | Fires when | Severity | Status |
|---|---|---|---|
| `DistillateServiceDown` | Scrape fails for 2 min | critical | active |
| `DistillateHighErrorRate` | Service-side errors above 2% of requests for 5 min | warning | active |
| `DistillateErrorRateCritical` | Service-side errors above 5% for 5 min | critical | active |
| `DistillateFlagRateShift` | Hourly flag rate under 0.5x or over 2x its 7-day average, for 30 min, with real traffic | warning | active |
| `DistillateCanaryAUCDrop` | Canary mean AUC more than 0.02 below its 7-day average, for 3 runs | warning | active (notify only) |
| `DistillateCanaryFlagRecallDrop` | Canary flag recall more than 5 points below its 7-day average, for 3 runs | warning | active |
| `DistillateCanaryStale` | Last canary run over 2 hours ago | warning | planned (continuous canary schedule) |
| `DistillateCanaryMissing` | No canary series at all for 2 hours | warning | planned (continuous canary schedule) |
| `DistillateCanaryErrors` | The last canary run had failed calls | warning | active |
| `DistillateLatencyP95High` | Cloud Run's p95 latency for `distillate-api` above 500 ms for 10 min | warning | active (Grafana, Cloud Monitoring) |
| `DistillateCanaryAUCDropVsPromoted` | Canary mean AUC more than 0.02 below the promoted model's, for 3 runs | critical | planned, **retrain** |
| `DistillateInputDriftWarning` | PSI at or above 0.1 against the start of the Civil stream | warning | planned |
| `DistillateInputDriftAlert` | PSI at or above 0.25 against the start of the Civil stream | critical | planned, **retrain** |
| `DistillateDomainShiftBeyondKnown` | PSI at or above 0.25 against Wikipedia train | warning | planned |
| `DistillateOutputDrift` | Flag-rate PSI at or above 0.25 against the start of the stream | warning | planned |
| `DistillateDelayedLabelAUCDrop` | Delayed-label mean AUC more than 0.03 below its 7-day average | critical | planned, **retrain** |

Tests: `prometheus/alert_rules_test.yml` (`promtool test rules`) covers the misfires found in
review; `tests/test_rules_and_dashboard.py` checks that active rules and unplanned panels only use
metrics that exist, reading the canary's metric names from `canary.py` itself.

## Service health

**Error rate: 2% warning, 5% critical, over 5 minutes.** `distillate_errors_total` counts failures
on the service's side only. Bad client input (a 422, such as a body without `text` or text that
can't be encoded) counts as a request but not as an error, so malformed requests can't trip these
alerts. Below 2% is ordinary noise (timeouts); above 5% means a real fraction of comments are going
unmoderated, which is worth a rollback decision. The 5-minute window keeps a single burst from
firing it.

**Flag rate: 0.5x to 2x its 7-day average, for 30 minutes, with real traffic.** The flag rate is
the one signal available instantly, with no labels. A halving or doubling within an hour is a large
change for moderation traffic, and the 30-minute hold avoids firing on a single unusual thread.
The rule only applies above one request a minute over the hour: with no traffic the hourly ratio
is 0, which would otherwise read as "flag rate halved" and fire every quiet night (found in review
with a promtool test: 6 hours of traffic then 3 hours idle fired with ratio 0.00; now covered by
`alert_rules_test.yml`).

**p95 latency: 500 ms, for 10 minutes, on Cloud Run's own metric.** v5 moves the latency rule to
Cloud Run's `request_latencies` metric (Cloud Monitoring), so it is a Grafana rule, not a
Prometheus one: p95 over 5-minute windows for `distillate-api`, in Grafana's Builder query format
(the PromQL query type has a reported bug in Grafana alert rules). The threshold follows what is
deployed, not the goal: v5's 50 ms budget is for the int8 package, which isn't built, and the
deployed fp32 model's p95 is about 360 ms on Cloud Run (spot check). 500 ms catches a real
slowdown without firing on normal traffic; it should be revisited with the serving decision and
the load test. With no traffic, Cloud Run scales to zero and the query has no data, which is
healthy, so `noDataState` is OK. The mock's latency histogram still has buckets at 0.15 and 0.2 s,
so local p95s near 144 ms resolve correctly.

## Canary (`scripts/canary.py`)

The canary replays the same fixed comments every run (`canary_wikipedia`, 2,000, and
`canary_civil`, 4,000). So for an unchanged model, the canary AUC is identical on every run:
there is no sampling noise between runs. A drop means the service itself changed (a different
model version, a tokenizer or preprocessing mismatch, a partial outage).

**Mean AUC: more than 0.02 below a reference, for 3 runs.** 0.02 is about the size of the
difference that matters: it is roughly two standard errors of the Wikipedia canary's AUC (about
0.0086 at AUC 0.97, Hanley-McNeil), so a 0.02 drop also generalises beyond these particular
comments. Three consecutive runs (with hourly runs, `for: 3h`) mean a transient problem doesn't
trigger anything. Two versions of the rule:

- **Active, notify only** (`DistillateCanaryAUCDrop`): against the 7-day average. It can't stand
  for a retraining condition: after a legitimately promoted model with a slightly lower canary
  AUC, it would keep firing for days.
- **Planned, a retraining condition** (`DistillateCanaryAUCDropVsPromoted`): against the promoted
  model's own canary value, recorded at promotion as `distillate_canary_reference_mean_auc{set}`.
  A new promotion sets a new reference instead of firing.

**Flag recall: more than 5 points below the 7-day average, for 3 runs.** Recall is the share of
toxic canary comments the service flags. A drop is the failure moderation cares about most
(toxic comments getting through), so it notifies even when AUC holds, for example after a
threshold change.

**Staleness and absence (planned).** `DistillateCanaryStale` would fire when the last run is over
2 hours old, and `DistillateCanaryMissing` (`absent()`, for 2 hours) when the series disappears
entirely. Both assume an hourly canary. Since #81 the canary runs as a task of `drift_ingest_dag`,
so only when a drift batch runs: by hand, every 5 minutes on the demo schedule, or weekly on the
real one. With that, and the ops VM off by default, 2-hour windows would fire almost all the
time, and on every VM start; no single window fits both a 5-minute and a weekly schedule. So
both are planned until the canary has a continuous schedule on an always-on host. The canary's
quality alerts stay active, since they compare values rather than timing.

**Errors.** `DistillateCanaryErrors` fires when the last run had any failed calls. The gauge holds
the last run's count until the next run, so the alert stays active until a clean run (up to the
canary interval): it reports "the last run was not clean", which matters because the canary sends
the same comments every time. The canary itself refuses to report metrics when more than 1% of
calls fail (`canary.max_error_fraction`).

**Rare labels make the canary's mean AUC fragile (open for Phase 3).** Replaying the real canary
sets through the mock showed how few positives some labels have: `canary_civil` has 286 toxicity
and 221 insult positives, but only 14 identity_attack, 12 obscene and **3 threat**. With the mock's
signal-free scores the common labels sat at AUC 0.48, while threat landed at 0.25 by chance,
pulling the Civil mean down to 0.42. A real model's AUC on 3 threat comments is just as fragile,
and the unweighted mean gives those 3 comments the same weight as 286. Before a canary AUC drop
serves as a retraining condition (here or in `check_thresholds`), it should use a mean weighted
by positives, or toxicity AUC alone (with flag recall alongside).

## Drift (`scripts/drift.py`, via `drift_ingest_dag`; planned)

All drift rules are planned: `distillate_drift_psi{feature, reference}` and
`distillate_delayed_label_mean_auc` are exported by `drift_ingest_dag` in Phase 3, and the
`civil_start` reference isn't built yet (#45 builds the Wikipedia baseline only).

PSI thresholds are the usual rules of thumb: below 0.1 no meaningful change, 0.1 to 0.25 a
moderate shift, 0.25 or more a large one (`drift.psi_warn`, `drift.psi_alert` in config).

**Two references, because of the domain shift.** On the real data (#45), every one of the 20
Civil batches sits at `warn` against the Wikipedia training baseline: non-alphabetic share PSI
0.10 to 0.18 (Civil has fewer non-letter characters, 5.4% vs 7.3%, since Wikipedia talk pages
carry markup, timestamps and signatures) and OOV-rate PSI 0.05 to 0.13 (1.9% vs 1.3% unfamiliar
words), with no trend across the batches. The teacher lane's
`Model-Pipeline/artifacts/stack/drift_check.json` shows the same. So:

- **Against the start of the Civil stream** (`reference="civil_start"`): warn at 0.1, alert and
  retrain at 0.25 (`DistillateInputDriftWarning`, `DistillateInputDriftAlert`). This reference
  separates "the stream is changing" from "Civil differs from Wikipedia". It should be built from
  the first few drift batches or from `canary_civil` (4,000 comments), not batch 0 alone: 2,000
  comments is a thin vocabulary for the OOV feature. This needs a second baseline entry in config
  and a second `input_drift` call per batch.
- **Against Wikipedia train** (`reference="wikipedia_train"`): only alert-level PSI is acted on
  (`DistillateDomainShiftBeyondKnown`). The known Civil shift tops out around 0.18, so 0.25 means
  traffic further from the training data than anything measured so far. Warning on this reference
  would fire on every batch, permanently.

**Flag rate, 0.25 against the start of the stream** (`DistillateOutputDrift`). The flag-rate
reference must be Civil too: thresholds tuned on Wikipedia validation don't transfer to Civil
(toxicity recall is 38% on H2), so a Wikipedia flag rate would differ from every Civil batch for
that reason alone.

**Delayed-label mean AUC: more than 0.03 below its 7-day average** (`DistillateDelayedLabelAUCDrop`).
Unlike the canary, each drift batch is different comments, so its AUC does carry sampling noise.
For a 2,000-comment batch at AUC 0.83 with about 8% positives, the standard error is about 0.020,
so a single batch moves by up to about 0.04 by chance alone. The exporter will publish the mean
over the last two batches (standard error about 0.014), and 0.03 is about two standard errors of
that mean. The mean is over the five Civil labels; no alert uses a single rare label per batch (a
batch has about 4 threats, so threat AUC moves by about 0.25 by chance).

## Metric names

The service metrics are exactly the v4 section 2.4 names. The others:

| Metric | Labels | Source | Status |
|---|---|---|---|
| `distillate_canary_auc`, `distillate_canary_f1` | `set`, `label` | `scripts/canary.py` (`canary.prom`) | exists |
| `distillate_canary_mean_auc`, `distillate_canary_flag_{precision,recall,f1,false_positive_rate}`, `distillate_canary_rows_scored`, `distillate_canary_errors` | `set` | `scripts/canary.py` | exists |
| `distillate_canary_last_run_timestamp_seconds` | none | `scripts/canary.py` | exists |
| `distillate_canary_reference_mean_auc` | `set` | recorded at promotion (Phase 3) | planned |
| `distillate_drift_psi` | `feature` (`char_len`, `oov_rate`, `nonalpha_share`, `flag_rate`), `reference` (`wikipedia_train`, `civil_start`) | `drift.prometheus_text()`, pushed by `drift_ingest_dag` as job `distillate_drift` | named; pushes pending (`civil_start` not built yet) |
| `distillate_delayed_label_mean_auc` | none | `drift.prometheus_text(delayed_mean_auc=...)`, mean over the last two batches, job `distillate_drift` | named; pushes pending |
| `distillate_drift_batch` | none | `drift.prometheus_text(batch=...)`: which batch the drift metrics describe | named; pushes pending |

The canary's metrics reach Prometheus by the same path: the text of `canary.prom`, pushed as job
`distillate_canary`. Both jobs are pushed with `scripts/metrics_push.py` (a `PUT`, which replaces
the job's previous metrics) to `PUSHGATEWAY_URL` (`http://pushgateway:9091` on the ops VM), and
Prometheus keeps the pushed `job` label through `honor_labels`.

## What changes in Phase 3

- **The canary's own metrics target: done.** The canary and the drift checks push to a
  Pushgateway in the monitoring stack (`scripts/metrics_push.py`), with persistence, so the
  series no longer depend on the service being up and survive the ops VM's restarts.
- Revisit `DistillateLatencyP95High`'s 500 ms threshold with the serving decision (int8 or
  MiniLM) and the load test.
- Record `distillate_canary_reference_mean_auc` at promotion and activate
  `DistillateCanaryAUCDropVsPromoted`; switch it to a positives-weighted mean or toxicity AUC
  (see "Rare labels").
- Build the `civil_start` drift reference, export `distillate_drift_psi` and
  `distillate_delayed_label_mean_auc` from `drift_ingest_dag`, and activate the drift rules.
- **Alerts to Slack: done for the Prometheus-based rules.** Prometheus here has no Alertmanager,
  so Grafana does the notifying: `grafana_rules.py` turns every active rule into a Grafana alert
  rule on the Prometheus data source (`grafana/alerting/rules.yml`, kept in sync by a test), and
  `grafana/alerting/contact_points.yml` sends every alert to Slack, with the webhook from Secret
  Manager. Loaded on the ops VM only. Verified locally: a pushed canary error made
  `DistillateCanaryErrors` fire, and Grafana posted it to the configured webhook. Grafana's alerts
  only run while the ops VM is on, which is off by default to save credits.
- **The latency alert on Cloud Run's own latency metric: done** (Grafana rule on the Cloud
  Monitoring data source, 500 ms). Its query is checked locally for format only; it returns real
  data only on the ops VM, where Grafana can sign in to Cloud Monitoring.
