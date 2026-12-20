"""Consistency checks: the alert rules, dashboard and thresholds doc agree with each other, and
active rules and panels only use metrics that exist today.

"Exist today" means emitted by the mock (the serving API's metric names), by scripts/canary.py, or
by drift.prometheus_text (pushed by drift_ingest_dag), whose names are read from that code itself
rather than a hand-copied list. Metrics nothing emits yet may appear only in
alert_rules_planned.yml and in dashboard panels titled "(planned)".
"""

import json
import re
import sys
from pathlib import Path

import pytest
import yaml

import mock_service as mock

HERE = Path(__file__).resolve().parents[1]
DATA_PIPELINE = HERE.parents[1] / "Data-Pipeline"
PROMETHEUS = HERE / "prometheus"
DASHBOARD = HERE / "grafana" / "dashboards" / "distillate_dashboard.json"
THRESHOLDS = HERE / "thresholds.md"

# Named in thresholds.md and alert_rules_planned.yml, but not emitted yet.
PLANNED_METRICS = {"distillate_canary_reference_mean_auc"}
METRIC = re.compile(r"\b(distillate_[a-z_]+)\b")


def _family(name):
    """distillate_x_bucket / _sum / _count belong to the histogram distillate_x."""
    return re.sub(r"_(bucket|sum|count)$", "", name)


def _families(exposition):
    return {line.split()[2] for line in exposition.splitlines() if line.startswith("# TYPE")}


def _used(expr):
    return {_family(m) for m in METRIC.findall(expr)}


def _rules(name):
    return [rule for group in yaml.safe_load((PROMETHEUS / name).read_text())["groups"]
            for rule in group["rules"]]


@pytest.fixture(scope="module")
def canary_metrics():
    """The metric families scripts/canary.py actually writes, from its own prometheus_text."""
    sys.path.insert(0, str(DATA_PIPELINE))
    canary = pytest.importorskip("scripts.canary", reason="needs Data-Pipeline/scripts/canary.py")
    report = {"finished_at": 1.0, "sets": {"civil": {
        "labels": {"toxicity": {"auc": 0.9, "f1": 0.5}}, "mean_auc": 0.9, "rows_scored": 1,
        "errors": 0,
        "flag": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "false_positive_rate": 0.0}}}}
    return _families(canary.prometheus_text(report))


@pytest.fixture(scope="module")
def drift_metrics():
    """The metric families drift_ingest_dag pushes, from drift.prometheus_text itself."""
    sys.path.insert(0, str(DATA_PIPELINE))
    drift = pytest.importorskip("scripts.drift", reason="needs Data-Pipeline/scripts/drift.py")
    text = drift.prometheus_text({"features": {"nonalpha_share": {"psi": 0.2}}},
                                 {"psi": 0.1}, delayed_mean_auc=0.9, batch=3)
    return _families(text)


@pytest.fixture(scope="module")
def known(canary_metrics, drift_metrics):
    return _families(mock.Metrics().text()) | canary_metrics | drift_metrics


@pytest.fixture(scope="module")
def active():
    return _rules("alert_rules.yml")


@pytest.fixture(scope="module")
def planned():
    return _rules("alert_rules_planned.yml")


@pytest.fixture(scope="module")
def dashboard():
    return json.loads(DASHBOARD.read_text(encoding="utf-8"))


def _targets(dashboard):
    """Every Prometheus query in the dashboard (Cloud Monitoring targets have no expr)."""
    for panel in dashboard["panels"]:
        for target in panel.get("targets", []):
            if "expr" in target:
                yield panel, target["expr"]


def test_every_rule_is_well_formed(active, planned):
    names = [rule["alert"] for rule in active + planned]
    assert len(names) == len(set(names)), "alert names must be unique across both files"
    for rule in active + planned:
        assert rule["expr"].strip() and rule["annotations"]["summary"], rule["alert"]
        assert rule["labels"]["severity"] in {"warning", "critical"}, rule["alert"]
        assert rule["labels"].get("action", "retrain") == "retrain", rule["alert"]


def test_active_rules_only_use_metrics_that_exist_today(active, known):
    for rule in active:
        assert _used(rule["expr"]) <= known, (rule["alert"], _used(rule["expr"]) - known)


def test_planned_rules_only_use_existing_or_named_planned_metrics(planned, known):
    for rule in planned:
        extra = _used(rule["expr"]) - known - PLANNED_METRICS
        assert not extra, (rule["alert"], extra)


def test_no_active_rule_can_trigger_a_retrain(active, planned):
    """Every retrain rule waits on a Phase 3 metric, so none is active yet."""
    assert not [r["alert"] for r in active if r["labels"].get("action") == "retrain"]
    retrain = {r["alert"] for r in planned if r["labels"].get("action") == "retrain"}
    assert retrain == {"DistillateCanaryAUCDropVsPromoted", "DistillateInputDriftAlert",
                       "DistillateDelayedLabelAUCDrop"}


def test_dashboard_marks_every_panel_that_needs_a_planned_metric(dashboard, known):
    for panel, expr in _targets(dashboard):
        used = _used(expr)
        if "(planned)" in panel["title"]:
            assert used <= known | PLANNED_METRICS, (panel["title"], used)
        else:
            assert used <= known, (panel["title"], used - known)


def test_dashboard_is_well_formed(dashboard):
    ids = [panel["id"] for panel in dashboard["panels"]]
    assert len(ids) == len(set(ids)), "panel ids must be unique"
    provisioned = {ds["uid"] for ds in yaml.safe_load(
        (HERE / "grafana" / "provisioning" / "datasources.yml").read_text())["datasources"]}
    assert provisioned == {"prometheus", "cloud-monitoring"}
    for panel in dashboard["panels"]:
        if panel["type"] != "timeseries":
            continue
        assert panel["datasource"]["uid"] in provisioned, panel["title"]
        assert panel["targets"], panel["title"]
        for target in panel["targets"]:
            if panel["datasource"]["uid"] == "prometheus":
                assert target["expr"], panel["title"]
            else:  # Cloud Monitoring, Builder format, on distillate-api
                assert target["queryType"] == "timeSeriesList", panel["title"]
                series = target["timeSeriesList"]
                assert series["projectName"] == "distillate-mlops", panel["title"]
                assert series["filters"][:2] == ["metric.type", "="], panel["title"]
                assert series["filters"][2].startswith("run.googleapis.com/"), panel["title"]
                assert "distillate-api" in series["filters"], panel["title"]


def test_the_service_row_reads_cloud_run_metrics(dashboard):
    """v5 6.1: latency, requests, errors and instances come from Cloud Monitoring."""
    by_title = {p["title"]: p for p in dashboard["panels"]}
    for title in ("Latency p50 / p95", "Requests per second",
                  "Errors (5xx responses per second)", "Instances"):
        assert by_title[title]["datasource"]["uid"] == "cloud-monitoring", title
    reducers = [t["timeSeriesList"]["crossSeriesReducer"]
                for t in by_title["Latency p50 / p95"]["targets"]]
    assert reducers == ["REDUCE_PERCENTILE_50", "REDUCE_PERCENTILE_95"]


def test_dashboard_has_the_v4_panels(dashboard):
    titles = " ".join(panel["title"].lower() for panel in dashboard["panels"])
    for needed in ("latency", "requests per second", "instances", "flagged rate per label",
                   "overall flag rate", "canary mean auc", "drift psi", "gate history"):
        assert needed in titles, needed


def test_thresholds_doc_covers_every_alert(active, planned):
    doc = THRESHOLDS.read_text(encoding="utf-8")
    missing = [rule["alert"] for rule in active + planned if f"`{rule['alert']}`" not in doc]
    assert not missing, f"thresholds.md doesn't document {missing}"


def test_prometheus_loads_only_the_active_rules():
    config = yaml.safe_load((PROMETHEUS / "prometheus.yml").read_text())
    assert config["rule_files"] == ["/etc/prometheus/alert_rules.yml"]
    # DistillateServiceDown watches up{job="distillate"}, so the job name must match.
    assert config["scrape_configs"][0]["job_name"] == "distillate"
    compose = (HERE / "docker-compose.yml").read_text()
    assert "alert_rules_planned.yml" not in compose


# ---------------------------------------------------------------- the Pushgateway and the ops VM

OPS = HERE.parent / "ops"


class _ComposeLoader(yaml.SafeLoader):
    """Reads Compose's !override and !reset tags as the plain values they wrap."""


for _tag in ("!override", "!reset"):
    _ComposeLoader.add_constructor(
        _tag, lambda loader, node: (loader.construct_sequence(node)
                                    if isinstance(node, yaml.SequenceNode)
                                    else loader.construct_mapping(node)
                                    if isinstance(node, yaml.MappingNode)
                                    else loader.construct_scalar(node)))


def _compose(path):
    return yaml.load(path.read_text(encoding="utf-8"), Loader=_ComposeLoader)


def _pushgateway_job(config):
    [job] = [j for j in config["scrape_configs"] if j["job_name"] == "pushgateway"]
    return job


def test_both_prometheus_configs_scrape_the_pushgateway_keeping_pushed_job_names():
    for name in ("prometheus.yml", "prometheus.ops.yml"):
        job = _pushgateway_job(yaml.safe_load((PROMETHEUS / name).read_text()))
        assert job["honor_labels"] is True, name   # keeps job=distillate_canary / _drift
        assert job["static_configs"][0]["targets"] == ["pushgateway:9091"], name


def test_the_ops_config_has_no_mock_and_only_the_active_rules():
    config = yaml.safe_load((PROMETHEUS / "prometheus.ops.yml").read_text())
    assert config["rule_files"] == ["/etc/prometheus/alert_rules.yml"]
    assert [j["job_name"] for j in config["scrape_configs"]] == ["pushgateway"]


def test_the_pushgateway_is_pinned_and_keeps_its_metrics_across_restarts():
    gateway = _compose(HERE / "docker-compose.yml")["services"]["pushgateway"]
    assert re.fullmatch(r"prom/pushgateway:v\d+\.\d+\.\d+", gateway["image"])
    assert "--persistence.file=/pushgateway/metrics.db" in gateway["command"]
    assert "pushgateway-data:/pushgateway" in gateway["volumes"]


def test_the_ops_vm_wiring_agrees():
    """Prometheus loads the ops config, the Pushgateway stays on the VM and joins the network
    Airflow creates, and Airflow's PUSHGATEWAY_URL points at it."""
    monitoring = _compose(OPS / "monitoring.ops.yaml")
    airflow = _compose(OPS / "airflow.ops.yaml")
    services = monitoring["services"]
    prometheus, gateway = services["prometheus"], services["pushgateway"]
    ops_config = "./prometheus/prometheus.ops.yml:/etc/prometheus/prometheus.yml:ro"
    assert ops_config in prometheus["volumes"]
    assert all(p.startswith("127.0.0.1:") for p in prometheus["ports"] + gateway["ports"])

    assert "distillate-ops" in gateway["networks"]
    assert monitoring["networks"]["distillate-ops"]["external"] is True
    assert airflow["networks"]["distillate-ops"]["name"] == "distillate-ops"
    assert "distillate-ops" in airflow["services"]["airflow-scheduler"]["networks"]
    startup = (OPS / "startup.sh").read_text(encoding="utf-8")
    assert "PUSHGATEWAY_URL=http://pushgateway:9091" in startup


# ---------------------------------------------------------------- Grafana alerting (to Slack)

ALERTING = HERE / "grafana" / "alerting"


def test_grafana_rules_are_up_to_date_with_the_prometheus_rules():
    """grafana/alerting/rules.yml is generated; regenerate with `python grafana_rules.py`."""
    import grafana_rules

    committed = (ALERTING / "rules.yml").read_text(encoding="utf-8")
    assert committed == grafana_rules.render(), "rules.yml is stale: run python grafana_rules.py"


def test_every_active_rule_reaches_grafana_unchanged(active):
    grafana = [r for g in yaml.safe_load((ALERTING / "rules.yml").read_text())["groups"]
               for r in g["rules"]]
    by_title = {r["title"]: r for r in grafana}
    assert set(by_title) == {r["alert"] for r in active} | {"DistillateLatencyP95High",
                                                            "DistillateCloudRunErrorRate"}
    uids = [r["uid"] for r in grafana]
    assert len(uids) == len(set(uids)) and all(len(u) <= 40 for u in uids)
    for rule in active:
        g = by_title[rule["alert"]]
        assert g["for"] == rule.get("for", "0m") and g["labels"] == rule["labels"]
        assert " ".join(rule["expr"].split()) == g["data"][0]["model"]["expr"]
        assert g["data"][0]["datasourceUid"] == "prometheus"
        assert g["noDataState"] == "OK" and g["condition"] == "C"
        assert "$value " not in " ".join(g["annotations"].values())  # rewritten for Grafana


def test_the_slack_webhook_is_never_in_the_repository():
    text = (ALERTING / "contact_points.yml").read_text(encoding="utf-8")
    assert "hooks.slack.com" not in text
    [point] = yaml.safe_load(text)["contactPoints"]
    assert point["receivers"][0]["settings"]["url"] == "$SLACK_WEBHOOK_URL"
    [policy] = yaml.safe_load(text)["policies"]
    assert policy["receiver"] == point["name"]  # every alert goes to Slack


def test_slack_alerting_is_loaded_on_the_ops_vm_only():
    mount = "./grafana/alerting:/etc/grafana/provisioning/alerting:ro"
    local = _compose(HERE / "docker-compose.yml")["services"]["grafana"]
    ops = _compose(OPS / "monitoring.ops.yaml")["services"]["grafana"]
    assert mount not in local["volumes"] and mount in ops["volumes"]
    assert "SLACK_WEBHOOK_URL" in ops["environment"]
    assert "SLACK_WEBHOOK_URL=$(secret slack-webhook-url)" in (OPS / "startup.sh").read_text()


def test_an_empty_webhook_costs_slack_only_not_the_monitoring_stack():
    """With an empty slack-webhook-url, a required variable would stop the whole compose project
    (Prometheus and the Pushgateway too). Instead Grafana gets a URL that can't resolve."""
    ops = _compose(OPS / "monitoring.ops.yaml")["services"]["grafana"]
    value = ops["environment"]["SLACK_WEBHOOK_URL"]
    assert value.startswith("${SLACK_WEBHOOK_URL:-https://") and ".invalid/" in value
    assert ":?" not in value
    startup = (OPS / "startup.sh").read_text()
    assert 'if [ -z "$GRAFANA_SLACK_WEBHOOK" ]; then' in startup
    assert 'GRAFANA_SLACK_WEBHOOK="https://slack-webhook-url-is-empty.invalid/"' in startup
    assert "SLACK_WEBHOOK_URL=$GRAFANA_SLACK_WEBHOOK" in startup


def _grafana_rules():
    return {r["title"]: r for g in yaml.safe_load((ALERTING / "rules.yml").read_text())["groups"]
            for r in g["rules"]}


def _by_ref(rule):
    return {step["refId"]: step for step in rule["data"]}


def _cloud_run_series(step, metric):
    """A Builder-format query on one of distillate-api's Cloud Run metrics."""
    assert step["datasourceUid"] == "cloud-monitoring"
    assert step["model"]["queryType"] == "timeSeriesList"  # not promQL
    series = step["model"]["timeSeriesList"]
    assert series["filters"][2] == f"run.googleapis.com/{metric}"
    assert "distillate-api" in series["filters"]
    assert series["alignmentPeriod"] == "+300s"
    return series


def test_the_latency_alert_reads_cloud_runs_own_metric():
    """v5: "move the latency rule to Cloud Run's latency metric", in the Builder format (the
    promQL query type has a reported alerting bug in the Cloud Monitoring plugin)."""
    import grafana_rules

    rule = _grafana_rules()["DistillateLatencyP95High"]
    steps = _by_ref(rule)
    series = _cloud_run_series(steps["A"], "request_latencies")
    assert series["crossSeriesReducer"] == "REDUCE_PERCENTILE_95"
    assert rule["condition"] == "C" and rule["noDataState"] == "OK"  # no traffic is healthy
    assert grafana_rules.LATENCY_THRESHOLD_MS == 300  # int8 (v3): p95 at most 267 ms up to 50/s


def test_one_slow_window_cannot_fire_the_latency_alert():
    """A drift batch (2,013 requests in about a minute) had a 5-minute p95 of 601 ms, with no
    traffic around it. The rule takes the lowest window with traffic over 15 minutes and needs
    at least two of them, so a single slow burst can't fire it."""
    import grafana_rules

    rule = _grafana_rules()["DistillateLatencyP95High"]
    steps = _by_ref(rule)
    assert steps["A"]["relativeTimeRange"] == {"from": 900, "to": 0}  # three 5-minute windows
    assert (steps["B"]["model"]["reducer"], steps["B"]["model"]["expression"]) == ("min", "A")
    assert (steps["N"]["model"]["reducer"], steps["N"]["model"]["expression"]) == ("count", "A")
    assert steps["B"]["model"]["settings"]["mode"] == "dropNN"  # empty windows don't count
    assert steps["C"]["model"]["expression"] == (
        f"$B > {grafana_rules.LATENCY_THRESHOLD_MS} && $N >= {grafana_rules.LATENCY_MIN_WINDOWS}")
    assert grafana_rules.LATENCY_MIN_WINDOWS >= 2


def test_the_live_service_has_an_error_alert():
    """The Prometheus error and down rules read the mock's metrics, so on the ops VM only this
    rule watches the live service's errors (a service that is down answers 5xx too)."""
    import grafana_rules

    rule = _grafana_rules()["DistillateCloudRunErrorRate"]
    steps = _by_ref(rule)
    errors = _cloud_run_series(steps["E"], "request_count")
    total = _cloud_run_series(steps["T"], "request_count")
    assert errors["filters"][-3:] == ["metric.label.response_code_class", "=", "5xx"]
    assert "response_code_class" not in total["filters"]
    assert errors["crossSeriesReducer"] == total["crossSeriesReducer"] == "REDUCE_SUM"
    assert steps["C"]["model"]["expression"] == (
        f"$EL / $TL > {grafana_rules.ERROR_RATE} && $TL >= {grafana_rules.ERROR_MIN_REQUESTS}")
    assert grafana_rules.ERROR_RATE == 0.05  # the same 5% as DistillateErrorRateCritical
    assert rule["labels"]["severity"] == "critical" and rule["noDataState"] == "OK"


def test_thresholds_doc_covers_the_grafana_rules():
    doc = THRESHOLDS.read_text(encoding="utf-8")
    titles = [r["title"] for g in yaml.safe_load((ALERTING / "rules.yml").read_text())["groups"]
              for r in g["rules"]]
    assert not [t for t in titles if f"`{t}`" not in doc]
