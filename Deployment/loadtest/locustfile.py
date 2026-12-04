"""Locust load test of POST /predict (work plan v5 §2.4), run by run_loadtest.sh:

    LOADTEST_MODE=scale LOADTEST_OUT=results/scale/requests.csv \\
        locust -f locustfile.py --headless --host https://<service url> --csv results/scale/locust

The stages (offered rate, seconds) come from config.yaml ``modes.<LOADTEST_MODE>``. Each
request is recorded in LOADTEST_OUT: seconds since the start, stage, client latency, the
server's own ``latency_ms``, HTTP status, and whether the body matched the contract. Never the
text. LOADTEST_DRIFT_DIR points at the Civil drift batches for the real H3 load; without it,
neutral filler is sent (texts.py).
"""

from __future__ import annotations

import csv
import itertools
import json
import os
import threading
import time
from pathlib import Path

from locust import HttpUser, LoadTestShape, constant_throughput, events, task

import texts as load_texts
from plan import load_config, mode, stage_at

LABELS = ("toxicity", "severe_toxicity", "obscene", "threat", "insult", "identity_attack")
KEYS = ("scores", "flagged", "flag", "low_confidence", "model_version", "latency_ms")

CFG = load_config(os.environ.get("LOADTEST_CONFIG"))
MODE = os.environ.get("LOADTEST_MODE", "scale")
STAGES = mode(CFG, MODE)["stages"]
TEXTS, TEXTS_INFO = load_texts.load(CFG, os.environ.get("LOADTEST_DRIFT_DIR") or None)
_next_text = itertools.cycle(range(len(TEXTS)))
_lock = threading.Lock()
_state: dict = {"start": None, "writer": None, "file": None}


def valid_body(body) -> bool:
    """The §2.4 /predict response: every key, six scores in [0, 1], six flags."""
    if not isinstance(body, dict) or any(k not in body for k in KEYS):
        return False
    scores, flagged = body["scores"], body["flagged"]
    return (isinstance(scores, dict) and sorted(scores) == sorted(LABELS)
            and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in scores.values())
            and isinstance(flagged, dict) and sorted(flagged) == sorted(LABELS))


@events.test_start.add_listener
def _open(environment, **_):
    out = Path(os.environ.get("LOADTEST_OUT", f"results/{MODE}/requests.csv"))
    out.parent.mkdir(parents=True, exist_ok=True)
    _state["file"] = out.open("w", newline="")
    _state["writer"] = csv.writer(_state["file"])
    _state["writer"].writerow(["t", "stage", "client_ms", "server_ms", "status", "ok"])
    _state["start"] = time.time()
    # What the summary needs to place the stages on Cloud Monitoring's timeline.
    (out.parent / "run.json").write_text(json.dumps({
        "mode": MODE, "start_epoch": _state["start"], "host": environment.host,
        "stages": STAGES, "texts": TEXTS_INFO}, indent=2) + "\n")


@events.test_stop.add_listener
def _close(environment, **_):
    if _state["file"]:
        _state["file"].close()
        _state["file"] = None


def record(t: float, client_ms: float, server_ms, status: int, ok: bool) -> None:
    stage = stage_at(STAGES, t)
    if stage is None or _state["writer"] is None:
        return
    with _lock:
        _state["writer"].writerow([f"{t:.3f}", stage, f"{client_ms:.2f}",
                                   "" if server_ms is None else f"{server_ms:.2f}", status,
                                   int(ok)])


class Commenter(HttpUser):
    """One user sends about one request per second; a stage at rate R runs R users."""

    wait_time = constant_throughput(1)

    def on_start(self):
        # The load-test service is private: run_loadtest.sh passes an identity token.
        token = os.environ.get("LOADTEST_TOKEN")
        if token:
            self.client.headers["Authorization"] = f"Bearer {token}"

    @task
    def predict(self):
        with _lock:
            text = TEXTS[next(_next_text)]
        sent = time.time()
        start = time.perf_counter()
        with self.client.post("/predict", json={"text": text}, name="/predict",
                              catch_response=True) as r:
            client_ms = (time.perf_counter() - start) * 1000
            server_ms, ok = None, False
            if r.status_code == 200:
                try:
                    body = r.json()
                    ok = valid_body(body)
                    server_ms = body.get("latency_ms") if isinstance(body, dict) else None
                except ValueError:
                    ok = False
                if not ok:
                    r.failure("response doesn't match the /predict contract")
            else:
                r.failure(f"HTTP {r.status_code}")
            if _state["start"] is not None:
                record(sent - _state["start"], client_ms, server_ms, r.status_code, ok)


class Stages(LoadTestShape):
    """config.yaml's stages: ``rate`` users for ``seconds``, then the next stage."""

    def tick(self):
        stage = stage_at(STAGES, self.get_run_time())
        if stage is None:
            return None
        rate = int(STAGES[stage][0])
        return rate, max(rate, 1)
