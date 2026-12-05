"""Summarize one load-test run: per-stage rate, latency, errors, instances, and the keeps-up
rule (the same as the teacher's H3 run).

    python summarize.py --results results/sweep [--monitoring] --out reports/loadtest_sweep.json

Reads ``requests.csv`` and ``run.json`` (written by the locustfile). ``--monitoring`` adds the
Cloud Run instance count per stage from Cloud Monitoring
(``run.googleapis.com/container/instance_count``, max per minute), with the caller's gcloud
token. Cloud Monitoring lags by a few minutes, so run it about 5 minutes after the test.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from plan import load_config, stage_windows

INSTANCE_METRIC = "run.googleapis.com/container/instance_count"


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolation percentile (numpy's default), ``q`` in [0, 100]."""
    if not values:
        return None
    xs = sorted(values)
    k = (len(xs) - 1) * q / 100
    lo, hi = math.floor(k), math.ceil(k)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 2)


def read_requests(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(newline="") as f:
        return [{"t": float(r["t"]), "stage": int(r["stage"]),
                 "client_ms": float(r["client_ms"]),
                 "server_ms": float(r["server_ms"]) if r["server_ms"] else None,
                 "status": int(r["status"]), "ok": r["ok"] == "1"}
                for r in csv.DictReader(f)]


def window_stats(rows: Sequence[Mapping[str, Any]], seconds: float) -> dict[str, Any]:
    ok = [r for r in rows if r["ok"]]
    client = [r["client_ms"] for r in ok]
    server = [r["server_ms"] for r in ok if r["server_ms"] is not None]
    errors = len(rows) - len(ok)
    statuses: dict[str, int] = {}
    for r in rows:
        if not r["ok"]:
            statuses[str(r["status"])] = statuses.get(str(r["status"]), 0) + 1
    return {
        "seconds": seconds, "sent": len(rows), "ok": len(ok), "errors": errors,
        "error_rate": round(errors / len(rows), 5) if rows else 0.0,
        "errors_by_status": statuses,
        "achieved_rate": round(len(ok) / seconds, 3) if seconds > 0 else 0.0,
        "client_ms": {"p50": percentile(client, 50), "p95": percentile(client, 95),
                      "p99": percentile(client, 99)},
        "server_ms": {"p50": percentile(server, 50), "p95": percentile(server, 95),
                      "p99": percentile(server, 99)},
    }


def keeps_up(stats: Mapping[str, Any], offered: float, rule: Mapping[str, Any]) -> bool:
    """The teacher's rule: client p95 <= p95_s, error rate <= max, achieved >= share of offered."""
    p95 = stats["client_ms"]["p95"]
    return bool(stats["sent"] and p95 is not None and p95 <= float(rule["p95_s"]) * 1000
                and stats["error_rate"] <= float(rule["max_error_rate"])
                and stats["achieved_rate"] >= float(rule["min_achieved_share"]) * offered)


def summarize_stages(rows: Sequence[Mapping[str, Any]], stages: Sequence[Sequence[float]],
                     warmup_s: float, rule: Mapping[str, Any]) -> list[dict[str, Any]]:
    out = []
    for i, ((rate, seconds), (start, _)) in enumerate(zip(stages, stage_windows(stages),
                                                         strict=True)):
        in_stage = [r for r in rows if r["stage"] == i]
        warm = min(float(warmup_s), seconds / 2)
        steady = window_stats([r for r in in_stage if r["t"] >= start + warm], seconds - warm)
        out.append({"stage": i, "offered_rate": rate, "seconds": seconds,
                    "full": window_stats(in_stage, seconds),
                    "steady": {**steady, "warmup_s": warm},
                    "keeps_up": keeps_up(steady, rate, rule)})
    return out


def sustainable_rate(stages: Sequence[Mapping[str, Any]]) -> float | None:
    """The highest offered rate that kept up (the teacher's definition)."""
    rates = [s["offered_rate"] for s in stages if s["keeps_up"]]
    return max(rates) if rates else None


# ---------------------------------------------------------------------------
# Cloud Monitoring
# ---------------------------------------------------------------------------

def _rfc3339(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def instance_query(project: str, service: str, region: str, start: float, end: float) -> str:
    """The timeSeries.list URL: active and idle instances, max per minute, summed over
    revisions."""
    params = {
        "filter": (f'metric.type="{INSTANCE_METRIC}" AND resource.type="cloud_run_revision" '
                   f'AND resource.labels.service_name="{service}" '
                   f'AND resource.labels.location="{region}"'),
        "interval.startTime": _rfc3339(start), "interval.endTime": _rfc3339(end),
        "aggregation.alignmentPeriod": "60s",
        "aggregation.perSeriesAligner": "ALIGN_MAX",
        "aggregation.crossSeriesReducer": "REDUCE_SUM",
        "aggregation.groupByFields": "metric.label.state",
    }
    return (f"https://monitoring.googleapis.com/v3/projects/{project}/timeSeries?"
            + urllib.parse.urlencode(params))


def parse_instances(body: Mapping[str, Any]) -> list[tuple[float, str, float]]:
    """``(epoch, state, count)`` points from a timeSeries.list response."""
    out = []
    for series in body.get("timeSeries", []):
        state = series.get("metric", {}).get("labels", {}).get("state", "all")
        for point in series.get("points", []):
            end = point["interval"]["endTime"].replace("Z", "+00:00")
            if "." in end:     # fractional seconds: keep whole seconds
                end = end.split(".")[0] + "+00:00"
            value = point["value"]
            count = float(value.get("doubleValue", value.get("int64Value", 0)))
            out.append((datetime.fromisoformat(end).timestamp(), state, count))
    return sorted(out)


def fetch_instances(cfg: Mapping[str, Any], start: float, end: float,
                    runner=subprocess.run, opener=urllib.request.urlopen):
    token = runner(["gcloud", "auth", "print-access-token"], check=True, capture_output=True,
                   text=True).stdout.strip()
    req = urllib.request.Request(
        instance_query(cfg["project"], cfg["service"], cfg["region"], start, end),
        headers={"Authorization": f"Bearer {token}"})
    with opener(req, timeout=30) as resp:
        return parse_instances(json.loads(resp.read()))


def attach_instances(stages: list[dict[str, Any]], points, start_epoch: float) -> None:
    """Max active (and active + idle) instances in each stage. A point is the max over the
    minute (t - 60, t], so it counts for every stage that minute overlaps."""
    windows = stage_windows([(s["offered_rate"], s["seconds"]) for s in stages])
    for stage, (a, b) in zip(stages, windows, strict=True):
        lo, hi = start_epoch + a, start_epoch + b
        overlaps = lambda t, lo=lo, hi=hi: t > lo and t - 60 < hi  # noqa: E731
        active = [n for t, state, n in points if overlaps(t) and state == "active"]
        by_time: dict[float, float] = {}
        for t, _, n in points:
            if overlaps(t):
                by_time[t] = by_time.get(t, 0) + n
        stage["instances"] = {"max_active": max(active) if active else None,
                              "max_total": max(by_time.values()) if by_time else None}


def build(results: str | Path, cfg: Mapping[str, Any], points=None,
          model_version: str | None = None, concurrency: int | None = None,
          image: str | None = None) -> dict[str, Any]:
    """``concurrency``: what the copy actually ran with, when run_loadtest.sh overrode the
    mode's value (--concurrency)."""
    results = Path(results)
    run = json.loads((results / "run.json").read_text())
    rows = read_requests(results / "requests.csv")
    stages = summarize_stages(rows, run["stages"], float(cfg["warmup_s"]), cfg["keeps_up"])
    if points is not None:
        attach_instances(stages, points, float(run["start_epoch"]))
    m = cfg["modes"][run["mode"]]
    return {
        "what": "load test of the serving API on Cloud Run (Locust)",
        "mode": run["mode"], "service": cfg["service"], "region": cfg["region"],
        "started": _rfc3339(float(run["start_epoch"])),
        "cloud_run": {"cpu": cfg["cpu"], "memory": cfg["memory"],
                      "concurrency": concurrency or m["concurrency"],
                      "max_instances": m["max_instances"]},
        "model_version": model_version, "image": image,
        "texts": run["texts"], "keeps_up_rule": cfg["keeps_up"],
        "sustainable_rate": sustainable_rate(stages),
        "stages": stages,
        "notes": [
            "client_ms is measured by Locust from the load generator, network included; "
            "server_ms is the service's own latency_ms (tokenize + ONNX Runtime).",
            "Each user paces itself at one request per second (constant_throughput), so the "
            "load is closed-loop with pacing rather than Poisson arrivals as in the teacher's run.",
            f"Steady-state numbers leave out each stage's first {cfg['warmup_s']} s.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, help="folder with requests.csv, run.json")
    parser.add_argument("--config", default=None)
    parser.add_argument("--monitoring", action="store_true",
                        help="add instance counts from Cloud Monitoring")
    parser.add_argument("--model-version", help="the served model_version, for the record")
    parser.add_argument("--concurrency", type=int, help="the concurrency the copy ran with")
    parser.add_argument("--image", help="the image the copy ran, for the record")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    points = None
    if args.monitoring:
        run = json.loads((Path(args.results) / "run.json").read_text())
        total = sum(s[1] for s in run["stages"])
        points = fetch_instances(cfg, run["start_epoch"] - 60, run["start_epoch"] + total + 120)
    summary = build(args.results, cfg, points, args.model_version, args.concurrency, args.image)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
    for s in summary["stages"]:
        st = s["steady"]
        inst = s.get("instances", {}).get("max_active")
        print(f"stage {s['stage']}: offered {s['offered_rate']}/s achieved "
              f"{st['achieved_rate']}/s, p50/p95 {st['client_ms']['p50']}/"
              f"{st['client_ms']['p95']} ms (server p95 {st['server_ms']['p95']} ms), "
              f"errors {st['errors']}, instances {inst}, keeps up {s['keeps_up']}")
    print(f"sustainable rate: {summary['sustainable_rate']}")


if __name__ == "__main__":
    main()
