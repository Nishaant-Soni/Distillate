"""H3 report: sizing and pricing both sides at the same rate, against the real teacher file."""

import json

import pytest

import h3_report
from plan import load_config


def sweep(sustainable=40, max_instances=1, mode="sweep"):
    stages = []
    for rate in (5, 10, 20, 40, 60):
        ok = sustainable is not None and rate <= sustainable
        stages.append({"offered_rate": rate, "keeps_up": ok, "steady": {
            "achieved_rate": rate if ok else 45.0,
            "client_ms": {"p50": 30, "p95": 80, "p99": 120},
            "server_ms": {"p50": 15, "p95": 40, "p99": 60}}})
    return {"mode": mode, "model_version": "student-x", "sustainable_rate": sustainable,
            "cloud_run": {"concurrency": 4, "max_instances": max_instances},
            "texts": {"source": "synthetic"}, "stages": stages}


def real(path):
    return json.loads(path.read_text())


def test_student_hourly_price():
    cfg = load_config()
    hourly = h3_report.student_hourly(cfg)
    # 2 vCPU * 0.000018 + 2 GiB * 0.000002, per second, * 3600
    assert hourly["instance_based"] == pytest.approx(0.144)
    assert hourly["request_based"] == pytest.approx(0.1908)


def test_report_against_the_teacher_file():
    cfg = load_config()
    r = h3_report.build(sweep(), real(h3_report.TEACHER), real(h3_report.STUDENT_RESULTS),
                        cfg, "distilbert-mixed-5ep")
    s = r["student"]
    assert s["at_target_rate"]["instances"] == 1            # ceil(10 / 40)
    assert s["at_target_rate"]["cost_per_million_comments"] == pytest.approx(
        0.144 / (10 * 3600) * 1e6, abs=1e-3)                 # $4.00
    assert r["teacher"]["at_target_rate"]["cost_per_million_comments"] == 30.0
    assert r["cost_ratio_teacher_over_student"] == pytest.approx(7.5)
    assert s["per_instance"]["max_throughput"] == 45.0
    acc = r["accuracy"]
    assert acc["student"]["mean_auc"] == pytest.approx(0.9845, abs=1e-4)
    assert acc["student_minus_stack_mean_auc"] == pytest.approx(0.9845 - 0.9822, abs=2e-4)
    md = h3_report.markdown(r)
    assert "7.5×" in md and "$4.00" in md and "$30.00" in md


def test_student_needs_a_one_instance_sweep():
    cfg = load_config()
    teacher, results = real(h3_report.TEACHER), real(h3_report.STUDENT_RESULTS)
    with pytest.raises(ValueError, match="one instance"):
        h3_report.build(sweep(max_instances=5), teacher, results, cfg, "distilbert-mixed-5ep")
    with pytest.raises(ValueError, match="kept up"):
        h3_report.build(sweep(sustainable=None), teacher, results, cfg, "distilbert-mixed-5ep")


def test_rates_must_match():
    cfg = {**load_config(), "target_rate": 20}
    with pytest.raises(ValueError, match="priced at 10"):
        h3_report.build(sweep(), real(h3_report.TEACHER), real(h3_report.STUDENT_RESULTS),
                        cfg, "distilbert-mixed-5ep")


def test_int8_note_and_cli(tmp_path):
    (tmp_path / "sweep.json").write_text(json.dumps(sweep(sustainable=5)))
    (tmp_path / "meta.json").write_text(json.dumps({
        "model_version": "student-x-int8",
        "quantization": {"validation": {"mean_auc_drop": 0.0004}}}))
    h3_report.main(["--sweep", str(tmp_path / "sweep.json"), "--student-arm", "minilm-mixed",
                    "--int8-meta", str(tmp_path / "meta.json"), "--out", str(tmp_path / "h3")])
    r = json.loads((tmp_path / "h3.json").read_text())
    assert r["student"]["at_target_rate"]["instances"] == 2   # ceil(10 / 5)
    assert r["accuracy"]["student"]["int8"]["validation_mean_auc_drop"] == 0.0004
    assert "int8" in (tmp_path / "h3.md").read_text()


def test_int8_accuracy_from_cloud_run(tmp_path):
    cfg = load_config()
    meta = {"model_version": "student-x-int8",
            "quantization": {"validation": {"mean_auc_drop": 0.0001}}}
    ev = {"mean_auc": {"gate": {"fp32": 0.98445, "int8_cloud_run": 0.98411},
                       "h2_eval": {"fp32": 0.93991, "int8_cloud_run": 0.93766}}}
    r = h3_report.build(sweep(), real(h3_report.TEACHER), real(h3_report.STUDENT_RESULTS), cfg,
                        "distilbert-mixed-5ep", meta, ev)
    acc = r["accuracy"]["student"]
    assert acc["mean_auc"] == 0.9841 and acc["h2_mean_auc"] == 0.9377
    assert acc["fp32"]["mean_auc"] == pytest.approx(0.9845, abs=1e-4)
    assert r["accuracy"]["student_minus_stack_mean_auc"] == pytest.approx(0.0019, abs=1e-4)
    assert "int8's, scored on Cloud Run" in h3_report.markdown(r)
    with pytest.raises(ValueError, match="needs --int8-meta"):
        h3_report.build(sweep(), real(h3_report.TEACHER), real(h3_report.STUDENT_RESULTS), cfg,
                        "distilbert-mixed-5ep", None, ev)


def test_margin_note_when_the_sustainable_rate_only_just_kept_up():
    sw = sweep()
    sw["stages"][3]["steady"]["achieved_rate"] = 38.1       # 40 offered, 95.25% achieved
    r = h3_report.build(sw, real(h3_report.TEACHER), real(h3_report.STUDENT_RESULTS),
                        load_config(), "distilbert-mixed-5ep")
    note = r["caveats"][-1]
    assert "achieved 38.1/s" in note and "With margin: 20/s" in note
    assert not any("offered rate:" in c for c in h3_report.build(
        sweep(), real(h3_report.TEACHER), real(h3_report.STUDENT_RESULTS), load_config(),
        "distilbert-mixed-5ep")["caveats"])
