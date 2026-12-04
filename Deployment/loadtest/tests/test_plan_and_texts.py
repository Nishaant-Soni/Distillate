"""config.yaml, the stage schedule, and the load's texts."""

import math

import pytest

import texts
from plan import load_config, mode, stage_at, stage_windows


def test_config_modes_and_never_production(tmp_path):
    cfg = load_config()
    assert {"scale", "sweep", "latency"} <= set(cfg["modes"])
    assert cfg["service"] != "distillate-api"
    assert mode(cfg, "sweep")["max_instances"] == 1      # the per-instance ceiling
    bad = tmp_path / "c.yaml"
    bad.write_text((load_config.__globals__["CONFIG"]).read_text()
                   .replace("service: distillate-api-loadtest", "service: distillate-api"))
    with pytest.raises(ValueError, match="production"):
        load_config(bad)
    with pytest.raises(ValueError, match="unknown mode"):
        mode(cfg, "soak")


def test_stage_schedule():
    stages = [[2, 10], [5, 20]]
    assert stage_windows(stages) == [(0.0, 10.0), (10.0, 30.0)]
    assert [stage_at(stages, t) for t in (0, 9.99, 10, 29.9, 30)] == [0, 0, 1, 1, None]


def test_synthetic_texts_follow_the_length_distribution():
    out = texts.synthetic_texts(2000, 42, 197, 957)
    assert out == texts.synthetic_texts(2000, 42, 197, 957)      # seeded
    chars = sorted(len(t) for t in out)
    assert 160 < chars[1000] < 240 and 750 < chars[1900] < 1200
    assert set(" ".join(out).split()) <= set(texts.WORDS)        # neutral words only


def test_synthetic_needs_ordered_percentiles():
    with pytest.raises(ValueError):
        texts.synthetic_texts(10, 42, 900, 200)


def test_load_without_drift_dir_describes_but_never_returns_text_in_the_info():
    out, info = texts.load(load_config())
    assert len(out) == info["comments"] == 2000 and "synthetic" in info["source"]
    assert set(info) == {"source", "comments", "chars"}
    assert math.isclose(info["chars"]["mean"], sum(map(len, out)) / len(out), abs_tol=0.1)


def test_ids_in_request_order_and_drift_texts(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    (tmp_path / "ids.csv").write_text("order,id,batch\n1,22,0\n0,11,1\n2,33,0\n")
    assert texts.load_ids(tmp_path / "ids.csv") == ["11", "22", "33"]
    drift = tmp_path / "drift"
    drift.mkdir()
    pq.write_table(pa.table({"id": ["22", "33", "99"], "text": ["b", "c", "z"]}),
                   drift / "batch_00.parquet")
    pq.write_table(pa.table({"id": ["11"], "text": ["a"]}), drift / "batch_01.parquet")
    assert texts.drift_texts(drift, ["11", "22", "33"]) == ["a", "b", "c"]
    with pytest.raises(ValueError, match="aren't in"):
        texts.drift_texts(drift, ["11", "44"])


def test_real_load_ids_file_is_the_teachers():
    ids = texts.load_ids(texts.HERE / load_config()["texts"]["ids_file"])
    assert len(ids) == 2000 and len(set(ids)) == 2000
