"""Tests for scripts/drift_ingest.py, on tiny made-up batches with the mock service."""

import json
from pathlib import Path

import pandas as pd
import pytest
import requests

from scripts import drift
from scripts import drift_ingest as di
from scripts.columns import LABELS
from scripts.errors import DriftBatchError


@pytest.fixture(autouse=True)
def no_slack(monkeypatch):
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("CANARY_URL", raising=False)
    monkeypatch.delenv("PUSHGATEWAY_URL", raising=False)


def write_state(cfg, next_batch, records, last_trigger=None, last_trigger_at=None):
    state = {"next_batch": next_batch, "batches": {str(k): r for k, r in records.items()}}
    if last_trigger is not None:
        state["last_trigger_batch"] = last_trigger
    if last_trigger_at is not None:
        state["last_trigger_at"] = last_trigger_at
    path = Path(cfg["drift_ingest"]["state_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state))


def drifted(psi):
    return {"drift": {"max_psi": psi}}


def make_batch(k, n=4):
    frame = pd.DataFrame({
        "id": [f"b{k}_{i}" for i in range(n)],
        "text": [f"made-up comment {k}-{i}" for i in range(n)],
        "created_date": pd.date_range("2016-01-01", periods=n, tz="UTC"),
        "char_len": [20] * n,
        "has_obfuscation": [False] * n,
    })
    for label in LABELS:
        frame[label] = [i % 2 for i in range(n)]  # both classes in every batch
    return frame


def setup(tmp_path, n_batches=2, n=4):
    train = make_batch(99, n=20)  # a tiny "training set" for the drift baseline
    train.to_parquet(tmp_path / "train.parquet", index=False)
    batches = tmp_path / "drift"
    batches.mkdir()
    manifest_rows = []
    for k in range(n_batches):
        batch = make_batch(k, n)
        batch.to_parquet(batches / f"batch_{k:02d}.parquet", index=False)
        manifest_rows += [{"id": i, "batch": k} for i in batch["id"]]
    pd.DataFrame(manifest_rows).to_csv(tmp_path / "civil_drift_ids.csv", index=False)
    canary_sets = tmp_path / "canary_sets"
    canary_sets.mkdir()
    make_batch(50, n=8).to_parquet(canary_sets / "wikipedia.parquet", index=False)
    make_batch(51, n=8).to_parquet(canary_sets / "civil.parquet", index=False)
    return {
        "paths": {"processed_dir": str(tmp_path), "summaries_dir": str(tmp_path / "summaries")},
        "labels": {"names": list(LABELS)},
        "drift": {
            "baseline_source": str(tmp_path / "train.parquet"),
            "baseline_file": str(tmp_path / "monitoring" / "drift_baseline.json"),
            "psi_bins": 10, "vocab_min_count": 1, "psi_warn": 0.1,
            "psi_alert": 0.25, "psi_epsilon": 0.0001,
        },
        "canary": {
            "service_url": None, "timeout_s": 10, "workers": 2, "max_rows": None,
            "max_error_fraction": 0.01, "output_dir": str(tmp_path / "canary_reports"),
            "sets": {
                "wikipedia": {"path": str(canary_sets / "wikipedia.parquet")},
                "civil": {"path": str(canary_sets / "civil.parquet"),
                          "exclude_labels": ["severe_toxicity"]},
            },
        },
        "drift_ingest": {
            "batches_dir": str(batches), "manifest": str(tmp_path / "civil_drift_ids.csv"),
            "n_batches": n_batches, "batch_size": n,
            "state_file": str(tmp_path / "reports" / "state.json"),
            "reports_dir": str(tmp_path / "reports"), "service_url": None,
            "mock_threshold": 0.5, "low_confidence_margin": 0.1,
            "eval_labels": ["toxicity", "obscene", "threat", "insult", "identity_attack"],
            "reference_flag_rate": None, "build_baseline_if_missing": True,
            "canary_every_run": True, "canary_max_rows": None,
            "thresholds": {"psi_alert": 0.25, "delayed_auc_drop": 0.03, "reference_auc": None,
                           "min_next_batch": 3, "cooldown_batches": 2, "cooldown_hours": 6,
                           "retrain_dag_id": "retrain_dag"},
        },
    }


def test_runs_one_batch_per_run_and_evaluates_the_previous_one(tmp_path):
    cfg = setup(tmp_path)
    first = di.run(cfg)
    assert first["batch"] == 0
    state = json.loads((tmp_path / "reports" / "state.json").read_text())
    assert state["next_batch"] == 1 and state["batches"]["0"]["previous_batch_metrics"] is None

    second = di.run(cfg)
    assert second["batch"] == 1
    record = json.loads((tmp_path / "reports" / "batch_01.json").read_text())
    metrics = record["previous_batch_metrics"]
    assert metrics["n"] == 4 and metrics["toxicity"]["positives"] == 2

    assert di.run(cfg)["skipped"] is True  # all batches released


def test_predictions_never_store_text(tmp_path):
    cfg = setup(tmp_path)
    di.run(cfg)
    predictions = pd.read_parquet(tmp_path / "reports" / "predictions" / "batch_00.parquet")
    assert "text" not in predictions.columns
    assert predictions["text_sha256"].str.len().eq(64).all()


def test_mock_service_follows_the_api_format_and_is_deterministic():
    service = di.MockService(threshold=0.5, margin=0.1)
    response = service.predict("hello")
    assert set(response) == {"scores", "flagged", "flag", "low_confidence", "model_version",
                             "latency_ms"}
    assert set(response["scores"]) == set(LABELS)
    assert response["flag"] == any(response["flagged"].values())
    assert service.predict("hello") == response


def test_build_response_flags_and_low_confidence():
    scores = {label: 0.1 for label in LABELS} | {"threat": 0.55}
    response = di.build_response(scores, threshold=0.5, margin=0.1, model_version="m",
                                 latency_ms=1.0)
    assert response["flagged"]["threat"] and response["flag"]
    assert response["low_confidence"]  # 0.55 is within 0.1 of 0.5


def test_batch_with_wrong_ids_is_rejected(tmp_path):
    cfg = setup(tmp_path)
    manifest = pd.read_csv(tmp_path / "civil_drift_ids.csv")
    manifest.loc[0, "id"] = "someone_else"
    manifest.to_csv(tmp_path / "civil_drift_ids.csv", index=False)
    with pytest.raises(DriftBatchError, match="ids differ"):
        di.run(cfg)


def test_batch_with_missing_columns_is_rejected(tmp_path):
    cfg = setup(tmp_path)
    path = tmp_path / "drift" / "batch_00.parquet"
    pd.read_parquet(path).drop(columns=["created_date"]).to_parquet(path, index=False)
    with pytest.raises(DriftBatchError, match="missing columns"):
        di.run(cfg)


def test_missing_batch_file_names_it(tmp_path):
    cfg = setup(tmp_path)
    (tmp_path / "drift" / "batch_00.parquet").unlink()
    with pytest.raises(DriftBatchError, match="batch_00.parquet"):
        di.run(cfg)


def test_finished_stream_evaluates_the_last_batch_once(tmp_path):
    cfg = setup(tmp_path)
    di.run(cfg)
    di.run(cfg)
    assert di.run(cfg)["skipped"] is True  # the stream is finished...
    state = json.loads((tmp_path / "reports" / "state.json").read_text())
    final = state["final_batch_metrics"]
    assert final["batch"] == 1 and final["toxicity"]["positives"] == 2  # but batch 1 is evaluated
    assert (tmp_path / "reports" / "batch_01_final_metrics.json").exists()
    assert di.run(cfg)["skipped"] is True  # and later runs don't redo it


def test_drift_step_records_input_psi(tmp_path):
    cfg = setup(tmp_path)
    di.run(cfg)
    record = json.loads((tmp_path / "reports" / "batch_00.json").read_text())
    assert set(record["drift"]["features"]) == set(drift.INPUT_FEATURES)
    assert record["drift"]["status"] in {"ok", "warn", "alert"}


def test_flag_rate_drift_is_unknown_without_a_reference(tmp_path):
    cfg = setup(tmp_path)
    di.run(cfg)
    record = json.loads((tmp_path / "reports" / "batch_00.json").read_text())
    assert record["flag_rate_drift"]["status"] == "unknown"


def test_missing_baseline_fails_clearly(tmp_path):
    cfg = setup(tmp_path)
    cfg["drift_ingest"]["build_baseline_if_missing"] = False
    with pytest.raises(FileNotFoundError, match="drift baseline"):
        di.run(cfg)


def test_zero_latency_is_kept():
    predictions = di.score_batch(make_batch(0), di.MockService(threshold=0.5, margin=0.1))
    assert (predictions["latency_ms"] == 0.0).all()  # the mock reports 0.0


def test_no_breach_no_trigger(tmp_path):
    cfg = setup(tmp_path)
    write_state(cfg, 5, {4: drifted(0.18)})
    decision = di.check_thresholds(cfg)
    assert decision["breach"] is False and decision["trigger"] is False


def test_breach_triggers_once_three_batches_are_out(tmp_path):
    cfg = setup(tmp_path)
    write_state(cfg, 3, {2: drifted(0.40)})
    decision = di.check_thresholds(cfg)
    assert decision["breach"] and decision["trigger"]
    state = json.loads(Path(cfg["drift_ingest"]["state_file"]).read_text())
    assert state["last_trigger_batch"] == 2


def test_breach_before_three_batches_is_deferred(tmp_path):
    cfg = setup(tmp_path)
    write_state(cfg, 2, {1: drifted(0.40)})
    decision = di.check_thresholds(cfg)
    assert decision["breach"] and not decision["trigger"]
    assert "next_batch" in decision["deferred"]


def test_cooldown_blocks_the_next_two_batches(tmp_path):
    cfg = setup(tmp_path)
    write_state(cfg, 5, {4: drifted(0.40)}, last_trigger=2)
    assert di.check_thresholds(cfg)["trigger"] is False  # batch 4: within 2 of batch 2
    write_state(cfg, 6, {5: drifted(0.40)}, last_trigger=2)
    assert di.check_thresholds(cfg)["trigger"] is True  # batch 5: cooldown over


def test_delayed_auc_drop_is_a_breach(tmp_path):
    cfg = setup(tmp_path)
    cfg["drift_ingest"]["thresholds"]["reference_auc"] = 0.95
    low = {"previous_batch_metrics": {"n": 2000, "toxicity": {"auc": 0.90}}}
    write_state(cfg, 5, {3: low, 4: low})
    decision = di.check_thresholds(cfg)
    assert decision["breach"] and "delayed-label" in decision["reasons"][0]


def test_breach_posts_to_slack(tmp_path, monkeypatch):
    cfg = setup(tmp_path)
    sent = []
    monkeypatch.setattr(di, "_post_slack", sent.append)
    write_state(cfg, 3, {2: drifted(0.40)})
    di.check_thresholds(cfg)
    assert len(sent) == 1 and "triggering retrain_dag" in sent[0]


def test_time_cooldown_defers_then_allows(tmp_path):
    from datetime import datetime, timedelta, timezone

    cfg = setup(tmp_path)
    now = datetime(2026, 12, 2, 12, tzinfo=timezone.utc)
    recent = (now - timedelta(hours=1)).isoformat()
    write_state(cfg, 6, {5: drifted(0.40)}, last_trigger=1, last_trigger_at=recent)
    decision = di.check_thresholds(cfg, now=now)
    assert not decision["trigger"] and "h ago" in decision["deferred"]
    old = (now - timedelta(hours=7)).isoformat()
    write_state(cfg, 6, {5: drifted(0.40)}, last_trigger=1, last_trigger_at=old)
    assert di.check_thresholds(cfg, now=now)["trigger"] is True


def test_dry_run_records_no_trigger_and_posts_nothing(tmp_path, monkeypatch):
    cfg = setup(tmp_path)
    sent = []
    monkeypatch.setattr(di, "_post_slack", sent.append)
    write_state(cfg, 3, {2: drifted(0.40)})
    assert di.check_thresholds(cfg, dry_run=True)["trigger"] is True  # it would trigger...
    state = json.loads(Path(cfg["drift_ingest"]["state_file"]).read_text())
    assert "last_trigger_batch" not in state and sent == []  # ...but nothing is recorded or sent


def test_rechecking_a_batch_reuses_the_decision(tmp_path, monkeypatch):
    cfg = setup(tmp_path)
    sent = []
    monkeypatch.setattr(di, "_post_slack", sent.append)
    write_state(cfg, 3, {2: drifted(0.40)})
    first = di.check_thresholds(cfg)
    second = di.check_thresholds(cfg)
    assert first == second and len(sent) == 1
    state = json.loads(Path(cfg["drift_ingest"]["state_file"]).read_text())
    assert len(state["threshold_checks"]) == 1


def test_step_check_returns_the_decision_only_when_triggering(tmp_path):
    cfg = setup(tmp_path)
    write_state(cfg, 3, {2: drifted(0.40)})
    decision = di.step_check(cfg)
    assert decision["trigger"] is True and decision["reasons"]
    write_state(cfg, 5, {4: drifted(0.10)})
    assert di.step_check(cfg) is False


# ---------------------------------------------------------------- the live service (no network)


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code), response=self)


def a_response():
    return di.MockService(threshold=0.5, margin=0.1).predict("a comment")


def test_parallel_scoring_keeps_the_order():
    batch = make_batch(0, n=20)
    service = di.MockService(threshold=0.5, margin=0.1)
    one = di.score_batch(batch, service, workers=1).drop(columns="latency_ms")
    many = di.score_batch(batch, service, workers=4).drop(columns="latency_ms")
    pd.testing.assert_frame_equal(one, many)


def test_a_failed_request_is_retried(monkeypatch):
    calls = []

    def flaky_post(self, url, json, timeout):
        calls.append(url)
        if len(calls) == 1:
            raise requests.exceptions.SSLError("handshake dropped")  # a ConnectionError
        return FakeResponse(a_response())

    monkeypatch.setattr(di.requests.Session, "post", flaky_post)
    monkeypatch.setattr(di.time, "sleep", lambda s: None)
    service = di.HttpService("http://example.invalid", timeout_s=1, max_retries=2)
    assert service.predict("a comment")["model_version"] == "mock-0"
    assert len(calls) == 2


def test_a_request_that_keeps_failing_fails_the_batch(monkeypatch):
    def down(self, url, json, timeout):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(di.requests.Session, "post", down)
    monkeypatch.setattr(di.time, "sleep", lambda s: None)
    service = di.HttpService("http://example.invalid", timeout_s=1, max_retries=2)
    with pytest.raises(DriftBatchError, match="after retries"):
        di.score_batch(make_batch(0), service, workers=2)


def test_a_bad_request_is_not_retried(monkeypatch):
    calls = []

    def unprocessable(self, url, json, timeout):
        calls.append(url)
        return FakeResponse({"detail": "bad input"}, status=422)

    monkeypatch.setattr(di.requests.Session, "post", unprocessable)
    service = di.HttpService("http://example.invalid", timeout_s=1, max_retries=2)
    with pytest.raises(requests.HTTPError):
        service.predict("a comment")
    assert len(calls) == 1


def test_a_thread_reuses_its_session(monkeypatch):
    sessions = []

    def post(self, url, json, timeout):
        sessions.append(id(self))
        return FakeResponse(a_response())

    monkeypatch.setattr(di.requests.Session, "post", post)
    service = di.HttpService("http://example.invalid", timeout_s=1)
    for _ in range(5):
        service.predict("a comment")
    assert len(set(sessions)) == 1  # one connection's session for all five requests


def test_health_check_fails_clearly(monkeypatch):
    monkeypatch.setattr(di.requests, "get",
                        lambda url, timeout: FakeResponse({"status": "starting"}))
    service = di.HttpService("http://example.invalid", timeout_s=1)
    with pytest.raises(DriftBatchError, match="health check failed"):
        service.health()


def test_a_failure_stops_the_batch_without_waiting_for_the_rest():
    import threading
    import time as clock

    calls = []
    lock = threading.Lock()

    class FailsFirst:
        def predict(self, text):
            with lock:
                calls.append(text)
            if text.endswith("0-0"):  # the batch's first comment
                raise requests.ConnectionError("down")
            clock.sleep(0.05)  # the others are slow, so most are still queued at the failure
            return a_response()

    with pytest.raises(DriftBatchError, match="after retries"):
        di.score_batch(make_batch(0, n=40), FailsFirst(), workers=2)
    assert len(calls) < 40  # queued requests were cancelled, not all sent


# ---------------------------------------------------------------- the demo scenario


def test_obfuscate_uses_phase_1s_substitution():
    text = "idiot is a test"
    first = di.obfuscate(text, "c1", seed=42)
    assert first == di.obfuscate(text, "c1", seed=42)  # same comment, same changes
    assert first != text and len(first) == len(text)
    changed = {new for old, new in zip(text, first, strict=True) if old != new}
    assert changed <= set("4310157")  # only Phase 1's look-alike digits


def test_no_scenario_by_default(tmp_path):
    cfg = setup(tmp_path)
    di.run(cfg)
    record = json.loads((tmp_path / "reports" / "batch_00.json").read_text())
    assert record["scenario"] is None


def test_scenario_picks_the_same_comments_every_time(tmp_path):
    cfg = setup(tmp_path, n=4)
    cfg["drift_ingest"]["scenario"] = {"kind": "obfuscation", "batches": [0], "fraction": 0.5,
                                       "seed": 42}
    first, _ = di.scenario_batch(cfg["drift_ingest"], 0)
    second, _ = di.scenario_batch(cfg["drift_ingest"], 0)
    pd.testing.assert_frame_equal(first, second)


def test_obfuscation_scenario_raises_input_drift_on_its_batches_only(tmp_path):
    (tmp_path / "clean").mkdir()
    (tmp_path / "attack").mkdir()
    clean = setup(tmp_path / "clean")
    attack = setup(tmp_path / "attack")
    attack["drift_ingest"]["scenario"] = {"kind": "obfuscation", "batches": [0],
                                          "fraction": 1.0, "seed": 42}

    def nonalpha(root, k):
        record = json.loads((root / "reports" / f"batch_{k:02d}.json").read_text())
        return record["drift"]["features"]["nonalpha_share"]["batch_mean"], record["scenario"]

    di.run(clean)
    di.run(attack)
    clean_mean, _ = nonalpha(tmp_path / "clean", 0)
    attack_mean, scenario = nonalpha(tmp_path / "attack", 0)
    assert scenario == {"kind": "obfuscation", "rows": 4, "fraction": 1.0}
    assert attack_mean > clean_mean  # disguised comments have more non-letters

    di.run(attack)  # batch 1 isn't in the scenario
    assert nonalpha(tmp_path / "attack", 1)[1] is None


def test_scenario_keeps_ids_and_gold_labels(tmp_path):
    cfg = setup(tmp_path)
    cfg["drift_ingest"]["scenario"] = {"kind": "obfuscation", "batches": [0], "fraction": 1.0,
                                       "seed": 42}
    original = di.release_batch(cfg["drift_ingest"], 0)
    attacked, _ = di.scenario_batch(cfg["drift_ingest"], 0)
    assert list(attacked["id"]) == list(original["id"])
    assert attacked[LABELS].equals(original[LABELS])
    assert not attacked["text"].equals(original["text"])


# ---------------------------------------------------------------- the canary task


def test_canary_step_adds_its_metrics_to_the_batch_record(tmp_path):
    cfg = setup(tmp_path)
    di.run(cfg)  # batch 0
    result = di.step_canary(cfg)
    assert result["batch"] == 0 and set(result["sets"]) == {"wikipedia", "civil"}
    state = json.loads((tmp_path / "reports" / "state.json").read_text())
    assert set(state["batches"]["0"]["canary"]["sets"]) == {"wikipedia", "civil"}
    record = json.loads((tmp_path / "reports" / "batch_00.json").read_text())
    assert record["canary"]["status"] == "ok"
    assert (tmp_path / "canary_reports" / "canary_report.json").exists()


def test_canary_can_be_switched_off(tmp_path):
    cfg = setup(tmp_path)
    cfg["drift_ingest"]["canary_every_run"] = False
    di.run(cfg)
    assert di.step_canary(cfg)["status"] == "skipped"
    state = json.loads((tmp_path / "reports" / "state.json").read_text())
    assert "canary" not in state["batches"]["0"]
    assert not (tmp_path / "canary_reports").exists()


def test_canary_records_hold_no_comment_text(tmp_path):
    cfg = setup(tmp_path)
    di.run(cfg)
    di.step_canary(cfg)
    record = (tmp_path / "reports" / "batch_00.json").read_text()
    assert "made-up comment" not in record  # metrics only


def test_canary_on_a_live_url_uses_the_drift_client(tmp_path, monkeypatch):
    cfg = setup(tmp_path)
    di.run(cfg)  # batch 0, on the mock
    sessions = []

    def post(self, url, json, timeout):
        sessions.append(id(self))
        return FakeResponse(a_response())

    monkeypatch.setattr(di.requests.Session, "post", post)
    monkeypatch.setattr(di.requests, "get",
                        lambda url, timeout: FakeResponse({"status": "ok", "model_version": "m"}))
    cfg["drift_ingest"]["service_url"] = "http://example.invalid"
    di.step_canary(cfg)
    assert len(sessions) == 16  # every canary comment went through HttpService's sessions
    report = json.loads((tmp_path / "canary_reports" / "canary_report.json").read_text())
    assert report["service_url"] == "http://example.invalid"  # and the URL is still recorded


def test_step_check_waits_while_a_batch_is_in_progress(tmp_path):
    cfg = setup(tmp_path)
    write_state(cfg, 3, {2: drifted(0.40)})
    path = Path(cfg["drift_ingest"]["state_file"])
    state = json.loads(path.read_text())
    state["current"] = 3  # batch 3 released, but an earlier step failed
    path.write_text(json.dumps(state))
    assert di.step_check(cfg) is False
    assert "threshold_checks" not in json.loads(path.read_text())  # nothing new decided


# ---------------------------------------------------------------- Pushgateway pushes


@pytest.fixture
def pushes(monkeypatch):
    """Record every push instead of sending it, with a Pushgateway configured."""
    monkeypatch.setenv("PUSHGATEWAY_URL", "http://pushgateway.invalid:9091")
    sent = []

    def fake_push(url, job, text, timeout_s=10.0):
        sent.append({"url": url, "job": job, "text": text})

    monkeypatch.setattr(di.metrics_push, "push", fake_push)
    return sent


def test_nothing_is_pushed_without_a_pushgateway(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(di.metrics_push, "push", lambda *args, **kwargs: sent.append(args))
    cfg = setup(tmp_path)
    assert di.run(cfg)["pushed"] is False
    di.step_canary(cfg)
    assert sent == []


def test_drift_is_pushed_once_per_batch_with_all_its_metrics(tmp_path, pushes):
    cfg = setup(tmp_path)
    di.run(cfg)  # batch 0: no previous batch, so no delayed-label AUC yet
    di.run(cfg)  # batch 1: batch 0's delayed labels have arrived
    drift_pushes = [p for p in pushes if p["job"] == "distillate_drift"]
    assert len(drift_pushes) == 2  # one per batch: a second push would replace the first
    assert "distillate_drift_psi" in drift_pushes[0]["text"]
    assert "distillate_delayed_label_mean_auc" in drift_pushes[1]["text"]
    assert "made-up comment" not in drift_pushes[1]["text"]  # metrics only


def test_canary_prom_is_pushed_after_the_canary_runs(tmp_path, pushes):
    cfg = setup(tmp_path)
    di.run(cfg)
    assert di.step_canary(cfg)["pushed"] is True
    canary_pushes = [p for p in pushes if p["job"] == "distillate_canary"]
    prom = (tmp_path / "canary_reports" / "canary.prom").read_text()
    assert len(canary_pushes) == 1 and canary_pushes[0]["text"] == prom  # the file, as-is


def test_a_failing_pushgateway_does_not_fail_the_batch(tmp_path, monkeypatch):
    monkeypatch.setenv("PUSHGATEWAY_URL", "http://pushgateway.invalid:9091")

    def down(url, job, text, timeout_s=10.0):
        raise di.metrics_push.PushError("unreachable")

    monkeypatch.setattr(di.metrics_push, "push", down)
    cfg = setup(tmp_path)
    summary = di.run(cfg)  # no exception: the push failure is only logged
    assert summary["batch"] == 0 and summary["pushed"] is False
    state = json.loads((tmp_path / "reports" / "state.json").read_text())
    assert state["next_batch"] == 1  # the stream still moved on
    assert di.step_canary(cfg)["status"] == "ok"
