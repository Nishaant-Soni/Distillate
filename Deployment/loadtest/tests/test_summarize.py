"""Per-stage summary, the keeps-up rule, and Cloud Monitoring instance counts."""

import csv
import io
import json

import pytest

import summarize
from plan import load_config

RULE = {"p95_s": 2.0, "max_error_rate": 0.0, "min_achieved_share": 0.95}


def write_run(folder, stages, rows, start=1_700_000_000.0, mode="sweep"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").write_text(json.dumps(
        {"mode": mode, "start_epoch": start, "host": "https://x", "stages": stages,
         "texts": {"source": "synthetic", "comments": 3, "chars": {}}}))
    with (folder / "requests.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "stage", "client_ms", "server_ms", "status", "ok"])
        w.writerows(rows)


def steady_rows(stage, start, seconds, rate, client_ms, status=200):
    n = int(seconds * rate)
    return [[start + k / rate, stage, client_ms, client_ms / 2, status, int(status == 200)]
            for k in range(n)]


def test_percentile_matches_numpy_linear():
    assert summarize.percentile([1, 2, 3, 4], 50) == 2.5
    assert summarize.percentile([10], 95) == 10
    assert summarize.percentile([], 95) is None


def test_stage_that_keeps_up_and_one_too_slow(tmp_path):
    stages = [[5, 100], [10, 100]]
    rows = (steady_rows(0, 0, 100, 5, 40) +
            steady_rows(1, 100, 100, 10, 2500))          # p95 2.5 s: over the rule's 2 s
    write_run(tmp_path, stages, rows)
    out = summarize.build(tmp_path, {**load_config(), "warmup_s": 10, "keeps_up": RULE})
    s0, s1 = out["stages"]
    assert s0["keeps_up"] and not s1["keeps_up"]
    assert s0["steady"]["seconds"] == 90 and s0["steady"]["achieved_rate"] == pytest.approx(5)
    assert s0["steady"]["server_ms"]["p95"] == 20
    assert out["sustainable_rate"] == 5


def test_errors_and_shortfall_fail_the_rule(tmp_path):
    stages = [[10, 100], [10, 100]]
    rows = steady_rows(0, 0, 100, 10, 30)
    rows[50][4], rows[50][5] = 500, 0                      # one error
    rows += steady_rows(1, 100, 100, 8, 30)                # 8/s achieved of 10 offered
    write_run(tmp_path, stages, rows)
    out = summarize.build(tmp_path, {**load_config(), "warmup_s": 0, "keeps_up": RULE})
    assert out["stages"][0]["steady"]["errors_by_status"] == {"500": 1}
    assert [s["keeps_up"] for s in out["stages"]] == [False, False]
    assert out["sustainable_rate"] is None


def test_instance_query_and_parse():
    url = summarize.instance_query("p", "svc", "us-east1", 0, 120)
    assert "projects/p/timeSeries" in url and "svc" in url and "ALIGN_MAX" in url
    body = {"timeSeries": [
        {"metric": {"labels": {"state": "active"}},
         "points": [{"interval": {"endTime": "2023-11-14T22:15:00Z"}, "value": {"doubleValue": 3}},
                    {"interval": {"endTime": "2023-11-14T22:14:00.5Z"},
                     "value": {"int64Value": "1"}}]},
        {"metric": {"labels": {"state": "idle"}},
         "points": [{"interval": {"endTime": "2023-11-14T22:15:00Z"},
                     "value": {"doubleValue": 1}}]},
    ]}
    points = summarize.parse_instances(body)
    assert [(state, n) for _, state, n in points] == [("active", 1.0), ("active", 3.0),
                                                      ("idle", 1.0)]


def test_attach_instances_per_stage(tmp_path):
    start = 1_700_000_000.0
    stages = [{"offered_rate": 2, "seconds": 120}, {"offered_rate": 50, "seconds": 120}]
    points = [(start + 60, "active", 1), (start + 120, "active", 1),
              (start + 180, "active", 4), (start + 240, "active", 5), (start + 240, "idle", 1)]
    summarize.attach_instances(stages, points, start)
    assert stages[0]["instances"]["max_active"] == 1
    assert stages[1]["instances"] == {"max_active": 5, "max_total": 6}


def test_fetch_instances_uses_the_gcloud_token():
    seen = {}

    class Done:
        stdout = "tok\n"

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout):
        seen["auth"] = req.headers["Authorization"]
        return Resp(b'{"timeSeries": []}')

    out = summarize.fetch_instances(load_config(), 0, 60, runner=lambda *a, **k: Done(),
                                    opener=opener)
    assert out == [] and seen["auth"] == "Bearer tok"


def test_cli_writes_the_summary(tmp_path, capsys):
    write_run(tmp_path / "r", [[5, 60]], steady_rows(0, 0, 60, 5, 40))
    summarize.main(["--results", str(tmp_path / "r"), "--out", str(tmp_path / "s.json"),
                    "--model-version", "student-x"])
    out = json.loads((tmp_path / "s.json").read_text())
    assert out["model_version"] == "student-x" and out["mode"] == "sweep"
    assert "sustainable rate: 5" in capsys.readouterr().out
