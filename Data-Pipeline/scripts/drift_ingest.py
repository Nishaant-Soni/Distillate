"""Drift ingestion: release the Civil drift stream one batch per run.

Each run of drift_ingest_dag handles the next batch of data/processed/civil/drift/:

1. release: read batch_k, check its schema, its size, and that its ids are exactly batch k of
   data/splits/civil_drift_ids.csv;
2. drift: PSI of the batch's length, OOV rate and non-alphabetic share against the training
   baseline (scripts/drift.py);
3. score: send every comment through the serving API (CONTRACTS.md section 4), store the responses
   without the text (id, text_sha256, char_len and scores only), and compute flag-rate drift
   (status unknown until a Civil reference rate is configured);
4. evaluate: attach the gold labels to the previous batch's predictions (the "delayed" labels)
   and export its AUC and F1 per label;
5. overrides: merge the moderation queue's overrides (a stub until the GCS feedback log exists);
6. finish: write the batch record, move the stream on, and push the batch's drift metrics to the
   Pushgateway (job distillate_drift); then the canary replay (scripts/canary.py, metrics added
   to the batch record and pushed as job distillate_canary), and check_thresholds, which
   decides whether to start retrain_dag.

Scoring goes to drift_ingest.service_url (the live endpoint, through HttpService: requests in
parallel over reused connections, with retries and a /health check first), or to MockService
(deterministic scores in the serving API's format) when it is unset, as in the tests. The canary
replay uses the same client. Pushes happen only when a Pushgateway is configured
(PUSHGATEWAY_URL); a failed push is logged and never fails the batch.

drift_ingest.scenario (off by default) can disguise part of chosen batches for the closed-loop
demo, in memory only, with Phase 1's substitution trick (see scenario_batch).

Run one batch on its own (drift only; the canary runs in the DAG, or with
python -m scripts.canary): python -m scripts.drift_ingest
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import f1_score, roc_auc_score

from scripts import drift, metrics_push
from scripts.columns import LABELS
from scripts.errors import DriftBatchError
from scripts.obfuscate import substitute
from scripts.utils import PIPELINE_ROOT, atomic_write, get_logger, load_config, timed

logger = get_logger(__name__)

REQUIRED_COLUMNS = ["id", "text", "created_date", *LABELS]


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (PIPELINE_ROOT / p).resolve()


# ---------------------------------------------------------------- state


def load_state(dcfg: dict[str, Any]) -> dict[str, Any]:
    path = resolve(dcfg["state_file"])
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"next_batch": 0, "batches": {}}


def save_state(dcfg: dict[str, Any], state: dict[str, Any]) -> None:
    atomic_write(resolve(dcfg["state_file"]), json.dumps(state, indent=2, default=str))


# ---------------------------------------------------------------- monitoring pushes


def _push(cfg: dict[str, Any], job: str, text: str) -> bool:
    """Push metrics to the Pushgateway when one is configured; whether anything was pushed.

    A failing Pushgateway is logged as a warning and never fails the task, so monitoring can't
    block the loop. Each push replaces the job's previous metrics (a PUT).
    """
    try:
        return metrics_push.push_if_configured(cfg, job, text)
    except metrics_push.PushError as exc:
        logger.warning("Push of %s to the Pushgateway failed (the batch carries on): %s",
                       job, exc)
        return False


# ---------------------------------------------------------------- the service (CONTRACTS.md section 4)


def build_response(
    scores: dict[str, float], threshold: float, margin: float, model_version: str,
    latency_ms: float,
) -> dict[str, Any]:
    """A /predict response in the serving API's format."""
    flagged = {label: scores[label] >= threshold for label in LABELS}
    return {
        "scores": scores,
        "flagged": flagged,
        "flag": any(flagged.values()),
        "low_confidence": any(abs(scores[label] - threshold) < margin for label in LABELS),
        "model_version": model_version,
        "latency_ms": latency_ms,
    }


class MockService:
    """Stands in for the live service: same response format, deterministic scores.

    Scores come from the text's SHA-256, so they carry no signal (AUC near 0.5): the mock
    exercises the plumbing, not the model.
    """

    def __init__(self, threshold: float, margin: float):
        self.threshold, self.margin = threshold, margin

    def predict(self, text: str) -> dict[str, Any]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        scores = {label: round(digest[i] / 255, 4) for i, label in enumerate(LABELS)}
        return build_response(scores, self.threshold, self.margin, "mock-0", 0.0)

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "model_version": "mock-0"}


class HttpService:
    """The live endpoint: POST {url}/predict with {"text": ...} (CONTRACTS.md section 4).

    Each worker thread keeps one requests.Session, so its requests reuse one connection (one
    TLS handshake) instead of opening a new one per comment. A request is retried up to
    max_retries times (after 1 s, then 2 s) when the connection drops (including a dropped TLS
    handshake), times out, or the service answers 5xx or 429; other errors (such as a 422)
    are not.
    """

    def __init__(self, url: str, timeout_s: float, max_retries: int = 2,
                 health_timeout_s: float = 60):
        self.url, self.timeout_s = url.rstrip("/"), timeout_s
        self.max_retries, self.health_timeout_s = max_retries, health_timeout_s
        self._local = threading.local()

    def _session(self) -> requests.Session:
        """This thread's session (created on first use)."""
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            self._local.session = session
        return session

    def _drop_session(self) -> None:
        """Close this thread's session, so a retry starts on a fresh connection."""
        session = getattr(self._local, "session", None)
        if session is not None:
            session.close()
        self._local.session = None

    @staticmethod
    def _retryable(exc: requests.RequestException) -> bool:
        # requests.exceptions.SSLError is a ConnectionError, so a dropped handshake is retried.
        if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
            return True
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return status is not None and (status >= 500 or status == 429)

    def predict(self, text: str) -> dict[str, Any]:
        for attempt in range(self.max_retries + 1):
            try:
                response = self._session().post(f"{self.url}/predict", json={"text": text},
                                                timeout=self.timeout_s)
                response.raise_for_status()
                return response.json()
            except requests.RequestException as exc:
                if attempt == self.max_retries or not self._retryable(exc):
                    raise
                self._drop_session()
                time.sleep(2 ** attempt)
        raise AssertionError("unreachable")

    def health(self) -> dict[str, Any]:
        """GET /health; a clear error when the service is down, before any comment is sent."""
        try:
            response = requests.get(f"{self.url}/health", timeout=self.health_timeout_s)
            response.raise_for_status()
            body = response.json()
        except requests.RequestException as exc:
            raise DriftBatchError(f"Serving API at {self.url} is not reachable: {exc}") from exc
        if body.get("status") != "ok":
            raise DriftBatchError(f"Serving API health check failed at {self.url}: {body}")
        return body


def get_service(dcfg: dict[str, Any]):
    if dcfg.get("service_url"):
        return HttpService(dcfg["service_url"], dcfg.get("request_timeout_s", 10),
                           max_retries=int(dcfg.get("max_retries", 2)),
                           health_timeout_s=dcfg.get("health_timeout_s", 60))
    return MockService(dcfg.get("mock_threshold", 0.5), dcfg.get("low_confidence_margin", 0.1))


# ---------------------------------------------------------------- the five steps


def batch_path(dcfg: dict[str, Any], k: int) -> Path:
    return resolve(dcfg["batches_dir"]) / f"batch_{k:02d}.parquet"


def release_batch(dcfg: dict[str, Any], k: int) -> pd.DataFrame:
    """Batch k, checked against the schema, its size and the drift manifest."""
    path = batch_path(dcfg, k)
    if not path.exists():
        raise DriftBatchError(f"{path} not found: run data_prep_dag (subsets) first")
    batch = pd.read_parquet(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in batch.columns]
    if missing:
        raise DriftBatchError(f"batch {k}: missing columns {missing}")
    if len(batch) != dcfg["batch_size"]:
        raise DriftBatchError(f"batch {k}: {len(batch)} rows, expected {dcfg['batch_size']}")
    manifest = pd.read_csv(resolve(dcfg["manifest"]), dtype={"id": str})
    expected = set(manifest.loc[manifest["batch"] == k, "id"])
    if set(batch["id"].astype(str)) != expected:
        raise DriftBatchError(f"batch {k}: ids differ from {dcfg['manifest']}")
    return batch


# ---------------------------------------------------------------- demo scenario (off by default)


def obfuscate(text: str, record_id: Any, seed: int) -> str:
    """Phase 1's substitution trick (scripts/obfuscate.py): idiot -> 1d10t, same length.

    Each of a e i l o s t becomes a look-alike digit with probability 0.5. The generator is
    seeded from the scenario seed and the comment's id, so a comment always gets the same
    changes, in every step.
    """
    return substitute(text, random.Random(f"{seed}:drift_scenario:{record_id}"))


def _attacked(record_id: Any, seed: int, fraction: float) -> bool:
    """Whether a comment is disguised: from a hash of its id, so every step picks the same ones."""
    digest = hashlib.sha256(f"{seed}:{record_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / 2**32 < fraction


def scenario_batch(dcfg: dict[str, Any], k: int) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    """Batch k as the drift and scoring steps see it: released, then attacked if configured.

    drift_ingest.scenario.kind = obfuscation disguises a share of the comments of the listed
    batches, in memory only: the DVC-versioned files, the ids and the gold labels don't change,
    so a disguised toxic comment is still toxic when its delayed labels arrive.
    """
    batch = release_batch(dcfg, k)
    scfg = dcfg.get("scenario") or {}
    if scfg.get("kind") != "obfuscation" or k not in scfg.get("batches", []):
        return batch, None
    fraction, seed = float(scfg.get("fraction", 0.5)), int(scfg.get("seed", 42))
    mask = batch["id"].map(lambda i: _attacked(i, seed, fraction)).astype(bool)
    batch = batch.copy()
    batch.loc[mask, "text"] = [
        obfuscate(text, record_id, seed)
        for text, record_id in zip(batch.loc[mask, "text"], batch.loc[mask, "id"], strict=True)
    ]
    logger.warning("Scenario: %d of %d comments in batch %d disguised (demo obfuscation attack)",
                   int(mask.sum()), len(batch), k)
    return batch, {"kind": "obfuscation", "rows": int(mask.sum()), "fraction": fraction}


# ---------------------------------------------------------------- scoring


def _score_one(record_id: Any, text: str, service) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        response = service.predict(text)
    except requests.RequestException as exc:
        raise DriftBatchError(
            f"Scoring failed for comment {record_id} after retries: {exc}"
        ) from exc
    row = {
        "id": str(record_id),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "char_len": len(text),
        "model_version": response["model_version"],
        "flag": bool(response["flag"]),
        "low_confidence": bool(response["low_confidence"]),
        "latency_ms": (response["latency_ms"] if response.get("latency_ms") is not None
                       else (time.perf_counter() - started) * 1000),
    }
    for label in LABELS:
        row[f"score_{label}"] = float(response["scores"][label])
        row[f"flagged_{label}"] = bool(response["flagged"][label])
    return row


def score_batch(batch: pd.DataFrame, service, workers: int = 1) -> pd.DataFrame:
    """Every comment through the service. The result holds no text, only its hash.

    With workers > 1, requests run in parallel; the rows keep the batch's order. A comment that
    still fails after its retries fails the whole batch, so a broken service never yields a
    partial batch. The first failure stops the batch at once: requests still queued are
    cancelled, so only the few already in flight finish before the error is raised.
    """
    records = list(batch[["id", "text"]].itertuples(index=False))
    if workers <= 1:
        return pd.DataFrame([_score_one(r.id, r.text, service) for r in records])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_score_one, r.id, r.text, service) for r in records]
        try:
            for future in as_completed(futures):
                future.result()  # raises the first failure as soon as it happens
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        return pd.DataFrame([future.result() for future in futures])


def evaluate(predictions: pd.DataFrame, gold: pd.DataFrame, labels: list[str]) -> dict[str, Any]:
    """The delayed gold labels against the stored predictions: AUC and F1 per label."""
    joined = predictions.merge(gold[["id", *labels]].astype({"id": str}), on="id",
                               validate="one_to_one")
    metrics: dict[str, Any] = {"n": len(joined)}
    for label in labels:
        y = joined[label].to_numpy()
        has_both = 0 < y.sum() < len(y)
        metrics[label] = {
            "positives": int(y.sum()),
            "auc": float(roc_auc_score(y, joined[f"score_{label}"])) if has_both else None,
            "f1": float(f1_score(y, joined[f"flagged_{label}"], zero_division=0)),
        }
    return metrics


def merge_overrides() -> dict[str, Any]:
    """TODO (Phase 3): merge the moderation queue's overrides from the GCS feedback log."""
    return {"status": "stub: feedback log not available yet", "overrides": 0}


# ---------------------------------------------------------------- the DAG's steps
# Each step reads and writes the state file, so drift_ingest_dag can run them as separate
# tasks (and retry or inspect one on its own); run() calls them in order for a local run.


def _reports(dcfg: dict[str, Any]) -> Path:
    return resolve(dcfg["reports_dir"])


def _pred_path(dcfg: dict[str, Any], k: int) -> Path:
    return _reports(dcfg) / "predictions" / f"batch_{k:02d}.parquet"


def _work_path(dcfg: dict[str, Any], k: int) -> Path:
    return _reports(dcfg) / "work" / f"batch_{k:02d}.json"


def _load_work(dcfg: dict[str, Any], k: int) -> dict[str, Any]:
    path = _work_path(dcfg, k)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"batch": k}


def _save_work(dcfg: dict[str, Any], k: int, work: dict[str, Any]) -> None:
    atomic_write(_work_path(dcfg, k), json.dumps(work, indent=2, default=str))


def _current(dcfg: dict[str, Any]) -> tuple[dict[str, Any], int]:
    state = load_state(dcfg)
    if state.get("current") is None:
        raise DriftBatchError("no drift batch in progress: run the release step first")
    return state, int(state["current"])


def _evaluate_last_batch(dcfg: dict[str, Any], state: dict[str, Any]) -> None:
    """The last batch has no next run to evaluate it, so the first finished-stream run does.

    Done once: the result is kept as state["final_batch_metrics"] and in
    batch_<last>_final_metrics.json, and later runs leave it alone.
    """
    last = dcfg["n_batches"] - 1
    if state.get("final_batch_metrics") is not None or not _pred_path(dcfg, last).exists():
        return
    metrics = evaluate(pd.read_parquet(_pred_path(dcfg, last)), release_batch(dcfg, last),
                       list(dcfg["eval_labels"]))
    state["final_batch_metrics"] = {"batch": last, **metrics}
    atomic_write(_reports(dcfg) / f"batch_{last:02d}_final_metrics.json",
                 json.dumps(state["final_batch_metrics"], indent=2, default=str))
    save_state(dcfg, state)
    logger.info("Evaluated the last drift batch (%d) with its delayed gold labels", last)


def step_release(cfg: dict[str, Any]) -> bool:
    """Release the next batch after checking it. False when the stream is finished."""
    dcfg = cfg["drift_ingest"]
    state = load_state(dcfg)
    k = state["next_batch"]
    if k >= dcfg["n_batches"]:
        _evaluate_last_batch(dcfg, state)
        logger.info("All %d drift batches already released; nothing to do", dcfg["n_batches"])
        return False
    batch = release_batch(dcfg, k)
    state["current"] = k
    save_state(dcfg, state)
    _save_work(dcfg, k, {"batch": k, "rows": len(batch)})
    logger.info("Released drift batch %d (%d rows)", k, len(batch))
    return True


def step_drift(cfg: dict[str, Any]) -> dict[str, Any]:
    """Input drift of the batch against the training baseline (scripts/drift.py)."""
    dcfg = cfg["drift_ingest"]
    _, k = _current(dcfg)
    baseline = drift.load_baseline(
        cfg, build_if_missing=bool(dcfg.get("build_baseline_if_missing", False))
    )
    batch, scenario = scenario_batch(dcfg, k)
    work = _load_work(dcfg, k)
    work["scenario"] = scenario
    work["drift"] = drift.input_drift(batch, baseline, cfg)
    _save_work(dcfg, k, work)
    return work["drift"]


def step_score(cfg: dict[str, Any]) -> dict[str, Any]:
    dcfg = cfg["drift_ingest"]
    _, k = _current(dcfg)
    service = get_service(dcfg)
    service.health()  # a down service fails here, before any comment is sent
    predictions = score_batch(scenario_batch(dcfg, k)[0], service,
                              workers=int(dcfg.get("workers", 1)))
    path = _pred_path(dcfg, k)
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(path, index=False)
    # On Civil, the flag for flag-rate drift comes from the five evaluated labels
    # (no severe_toxicity), as scripts/drift.py expects.
    civil_flag = predictions[[f"flagged_{label}" for label in dcfg["eval_labels"]]].any(axis=1)
    work = _load_work(dcfg, k)
    work.update({
        "model_version": predictions["model_version"].iloc[0],
        # The service's flag (all six labels; ~98% on the mock). flag_rate_drift below uses the
        # five evaluated Civil labels instead, so the two rates aren't comparable.
        "flag_rate": float(predictions["flag"].mean()),
        "mean_latency_ms": float(np.mean(predictions["latency_ms"])),
        "flag_rate_drift": drift.flag_rate_drift(
            predictions.assign(flag=civil_flag), dcfg.get("reference_flag_rate"), cfg
        ),
    })
    _save_work(dcfg, k, work)
    return {"batch": k, "flag_rate": work["flag_rate"]}


def step_evaluate(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """The previous batch's predictions against its (now delivered) gold labels."""
    dcfg = cfg["drift_ingest"]
    _, k = _current(dcfg)
    previous = None
    if k > 0 and _pred_path(dcfg, k - 1).exists():
        previous = evaluate(pd.read_parquet(_pred_path(dcfg, k - 1)),
                            release_batch(dcfg, k - 1), list(dcfg["eval_labels"]))
    work = _load_work(dcfg, k)
    work["previous_batch_metrics"] = previous
    _save_work(dcfg, k, work)
    return previous


def step_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    dcfg = cfg["drift_ingest"]
    _, k = _current(dcfg)
    work = _load_work(dcfg, k)
    work["overrides"] = merge_overrides()
    _save_work(dcfg, k, work)
    return work["overrides"]


def step_finish(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write the batch record, move the stream on, and push the batch's drift metrics.

    One push per batch (job distillate_drift), after evaluate, with everything in one call:
    the Pushgateway's PUT replaces the job's metrics, so a second push would drop the first.
    """
    dcfg = cfg["drift_ingest"]
    state, k = _current(dcfg)
    work = _load_work(dcfg, k)
    atomic_write(_reports(dcfg) / f"batch_{k:02d}.json", json.dumps(work, indent=2, default=str))
    state["batches"][str(k)] = work
    state["next_batch"] = k + 1
    state.pop("current", None)
    save_state(dcfg, state)
    pushed = _push(cfg, "distillate_drift", drift.prometheus_text(
        work.get("drift"), work.get("flag_rate_drift"),
        delayed_mean_auc=_mean_auc(work.get("previous_batch_metrics")), batch=k,
    ))
    logger.info("Drift batch %d done: flag rate %.3f", k, work.get("flag_rate", float("nan")))
    return {"batch": k, "flag_rate": work.get("flag_rate"), "pushed": pushed}


# ---------------------------------------------------------------- canary (after each batch)


def step_canary(cfg: dict[str, Any]) -> dict[str, Any]:
    """Replay the labeled canary sets through the service, after the batch just finished.

    Runs scripts/canary.py (its report and Prometheus file go to canary.output_dir) with the
    same client the batch was scored by: HttpService for drift_ingest.service_url (reused
    connections and retries, after a /health check), or the mock when that is unset. The URL is
    still passed, so the canary report records it. The canary's metrics (no comment text) are
    added to the batch record under "canary", and canary.prom is pushed as-is as job
    distillate_canary. drift_ingest.canary_every_run switches it off; drift_ingest.canary_max_rows
    caps each set without changing canary.max_rows (a capped run measures a subset, so it isn't
    comparable with a full-set reference AUC).
    """
    from scripts import canary  # imported here, so a missing canary config can't break drift

    dcfg = cfg["drift_ingest"]
    state = load_state(dcfg)
    k = state["next_batch"] - 1
    if not dcfg.get("canary_every_run", True):
        logger.info("Canary skipped for batch %d (drift_ingest.canary_every_run is false)", k)
        return {"batch": k, "status": "skipped"}

    run_cfg = cfg
    if dcfg.get("canary_max_rows"):
        run_cfg = {**cfg, "canary": {**cfg["canary"], "max_rows": dcfg["canary_max_rows"]}}
    service = get_service(dcfg)
    service.health()  # a down service fails here, before any canary comment is sent
    canary.run(run_cfg, url=dcfg.get("service_url"), predict=service.predict)

    out_dir = resolve(cfg["canary"]["output_dir"])
    report = json.loads((out_dir / "canary_report.json").read_text(encoding="utf-8"))
    result = {"batch": k, "status": "ok", "sets": report.get("sets", {})}

    record = state["batches"].setdefault(str(k), {"batch": k})
    record["canary"] = result
    save_state(dcfg, state)
    atomic_write(_reports(dcfg) / f"batch_{k:02d}.json",
                 json.dumps(record, indent=2, default=str))
    prom = out_dir / "canary.prom"
    pushed = prom.exists() and _push(cfg, "distillate_canary",
                                     prom.read_text(encoding="utf-8"))
    logger.info("Canary after batch %d: %s", k, ", ".join(result["sets"]))
    return {"batch": k, "status": "ok", "sets": list(result["sets"]), "pushed": pushed}


# ---------------------------------------------------------------- retraining trigger


def _post_slack(text: str) -> None:
    """Post to Slack when SLACK_WEBHOOK_URL is set; otherwise only log (local runs, tests)."""
    url = os.environ.get("SLACK_WEBHOOK_URL")
    if not url:
        logger.warning("SLACK_WEBHOOK_URL not set; not sent to Slack: %s", text)
        return
    try:
        requests.post(url, json={"text": text}, timeout=10)
    except requests.RequestException as exc:
        logger.warning("Slack post failed: %s", exc)


def _mean_auc(metrics: dict[str, Any] | None) -> float | None:
    if not metrics:
        return None
    aucs = [v["auc"] for v in metrics.values() if isinstance(v, dict) and v.get("auc") is not None]
    return float(np.mean(aucs)) if aucs else None


def check_thresholds(cfg: dict[str, Any], *, now: datetime | None = None,
                     dry_run: bool = False) -> dict[str, Any]:
    """Compare the latest batch with the retraining thresholds; decide whether to retrain.

    A breach is reported (Slack, and the state file). A retrain is triggered only when enough
    batches are out (next_batch >= min_next_batch, docs/retraining.md), no retrain was triggered
    within the last cooldown_batches batches, and none within the last cooldown_hours hours.
    A batch is decided once: re-running the check for it returns the same decision, with no
    second Slack message. dry_run (the CLI run) reports the decision without recording a
    trigger or posting to Slack.
    """
    dcfg = cfg["drift_ingest"]
    tcfg = dcfg["thresholds"]
    state = load_state(dcfg)
    n = state["next_batch"]
    last = n - 1
    checks = state.setdefault("threshold_checks", [])
    if not dry_run:
        for earlier in checks:
            if earlier["batch"] == last and not earlier.get("dry_run"):
                logger.info("Thresholds for batch %d already checked; reusing that decision", last)
                return earlier
    now = now or datetime.now(timezone.utc)
    record = state["batches"].get(str(last), {})
    reasons = []

    psi = (record.get("drift") or {}).get("max_psi")
    if psi is not None and psi >= tcfg["psi_alert"]:
        reasons.append(f"input drift: PSI {psi:.3f} >= {tcfg['psi_alert']}")

    reference = tcfg.get("reference_auc")
    if reference is not None:
        recent = [_mean_auc(state["batches"].get(str(k), {}).get("previous_batch_metrics"))
                  for k in (last - 1, last)]
        recent = [a for a in recent if a is not None]
        if len(recent) == 2 and reference - float(np.mean(recent)) > tcfg["delayed_auc_drop"]:
            reasons.append(f"delayed-label mean AUC {np.mean(recent):.4f} is more than "
                           f"{tcfg['delayed_auc_drop']} below the reference {reference}")

    decision: dict[str, Any] = {"batch": last, "next_batch": n, "breach": bool(reasons),
                                "reasons": reasons, "trigger": False, "deferred": None,
                                "checked_at": now.isoformat(), "dry_run": dry_run}
    if reasons:
        last_batch = state.get("last_trigger_batch")
        last_at = state.get("last_trigger_at")
        hours = ((now - datetime.fromisoformat(last_at)).total_seconds() / 3600
                 if last_at else None)
        if n < tcfg["min_next_batch"]:
            decision["deferred"] = (
                f"only {n} batches out (next_batch < {tcfg['min_next_batch']}): "
                "too few labeled batches to retrain"
            )
        elif last_batch is not None and last - last_batch <= tcfg["cooldown_batches"]:
            decision["deferred"] = f"cooldown: a retrain was triggered at batch {last_batch}"
        elif hours is not None and hours < tcfg["cooldown_hours"]:
            decision["deferred"] = (
                f"cooldown: a retrain was triggered {hours:.1f} h ago "
                f"(less than {tcfg['cooldown_hours']} h)"
            )
        else:
            decision["trigger"] = True
            if not dry_run:
                # Recorded here, just before the DAG's trigger_retrain task runs. If that task
                # fails, retry it: a re-run of this check returns this same decision.
                state["last_trigger_batch"] = last
                state["last_trigger_at"] = now.isoformat()
        if not dry_run:
            action = ("triggering retrain_dag" if decision["trigger"]
                      else f"retrain deferred ({decision['deferred']})")
            _post_slack(f"Drift batch {last}: threshold breach ({'; '.join(reasons)}); {action}.")

    checks.append(decision)
    save_state(dcfg, state)
    logger.info("Thresholds for batch %d: breach=%s trigger=%s", last, decision["breach"],
                decision["trigger"])
    return decision


def step_check(cfg: dict[str, Any]) -> dict[str, Any] | bool:
    """For the DAG's short-circuit task: the decision when retrain_dag should start, else False.

    ShortCircuitOperator only checks that the value is truthy, and pushes it to XCom, so
    trigger_retrain can pass the reasons and the batch on to retrain_dag. While a batch is still
    in progress (an earlier step such as score_batch or finish_batch failed, so step_finish
    hasn't cleared "current"), nothing new is decided.
    """
    state = load_state(cfg["drift_ingest"])
    if state.get("current") is not None:
        logger.warning("Batch %s is still in progress (an earlier step failed): no threshold "
                       "check this run", state["current"])
        return False
    decision = check_thresholds(cfg)
    return decision if decision["trigger"] else False


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    """Handle the next batch, all steps in order (no canary). Returns the run summary."""
    summary: dict[str, Any] = {"task": "drift_ingest", "dropped": {}}
    with timed(summary):
        if not step_release(cfg):
            summary["skipped"] = True
            return summary
        step_drift(cfg)
        step_score(cfg)
        step_evaluate(cfg)
        step_overrides(cfg)
        summary.update({"skipped": False, **step_finish(cfg)})
        summary["thresholds"] = check_thresholds(cfg, dry_run=True)
    return summary


def main() -> None:
    print(json.dumps(run(load_config()), indent=2, default=str))


if __name__ == "__main__":
    main()
