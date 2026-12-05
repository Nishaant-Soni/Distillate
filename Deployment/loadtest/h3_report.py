"""H3: what serving the student costs against serving the teacher, at the same request rate,
next to the accuracy difference (work plan v5 §6, Shivam).

    python h3_report.py --sweep reports/loadtest_sweep.json --student-arm distilbert-mixed-5ep \\
        [--int8-meta <int8 package>/meta.json \
         --int8-eval ../../Model-Pipeline/reports/student/int8/cross_platform.json] \
        --out reports/h3_report

With an int8 package, --int8-eval gives the accuracy of what is served: int8 scored on Cloud
Run (remote_scores.py), with fp32's numbers next to it.

Both sides are sized the same way (Model-Pipeline/src/teacher/h3_cost.py): one instance keeps
up to its sustainable rate S (the highest offered rate that kept up under the shared rule), so at
a target rate R the instances needed are ceil(R / S), and

    cost per million comments = instances * hourly price / (R * 3600) * 1e6

The teacher's side (one T4 on an n1-standard-4, vLLM) is read from
Model-Pipeline/reports/h3_teacher_cost.json; the student's (one Cloud Run instance, 2 vCPU and
2 GiB) from the sweep load test. Cloud Run is priced at the instance-based rate (an instance
kept up, as the T4 VM is) and, as an upper bound, at the request-based rate with the instances
busy the whole time plus the per-request fee. Free tiers and discounts are left out.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from plan import HERE, load_config

REPO = HERE.parent.parent
TEACHER = REPO / "Model-Pipeline" / "reports" / "h3_teacher_cost.json"
STUDENT_RESULTS = REPO / "Model-Pipeline" / "reports" / "student" / "phase2" / "results.json"
# The teacher's held-out quality: docs/model_card.md section 3, the 20,000-row gate subset,
# weighted by its inclusion weights (an estimate for the full gate set), six labels.
TEACHER_ACCURACY = {
    "set": "gate subset (20,000 rows, weighted)",
    "source": "docs/model_card.md section 3 (src/eval/metrics.py)",
    "stack": {"mean_auc": 0.9822, "mean_pr_auc": 0.659},
    "raw_qwen": {"mean_auc": 0.9588, "mean_pr_auc": 0.475},
}


def gib(memory: str) -> float:
    if memory.endswith("Gi"):
        return float(memory[:-2])
    if memory.endswith("Mi"):
        return float(memory[:-2]) / 1024
    raise ValueError(f"memory {memory!r}: expected <n>Gi or <n>Mi")


def per_million(per_hour: float, rate: float) -> float:
    return per_hour / (rate * 3600) * 1e6


def student_hourly(cfg: Mapping[str, Any]) -> dict[str, float]:
    """One instance-hour of the service's CPU and memory at both Cloud Run rates."""
    cpu, mem, price = float(cfg["cpu"]), gib(cfg["memory"]), cfg["price"]
    hour = lambda p: (cpu * p["vcpu_second"] + mem * p["gib_second"]) * 3600  # noqa: E731
    return {"instance_based": round(hour(price["instance_based"]), 6),
            "request_based": round(hour(price["request_based"]), 6)}


def student_side(sweep: Mapping[str, Any], cfg: Mapping[str, Any], rate: float) -> dict[str, Any]:
    if sweep.get("mode") != "sweep" or sweep["cloud_run"]["max_instances"] != 1:
        raise ValueError("the student side needs a sweep run on one instance (max_instances 1)")
    sustainable = sweep["sustainable_rate"]
    if not sustainable:
        raise ValueError("the sweep has no rate that kept up")
    hourly = student_hourly(cfg)
    per_request = float(cfg["price"]["request_based"]["per_million_requests"])
    instances = math.ceil(rate / sustainable)
    at = next(s for s in sweep["stages"] if s["offered_rate"] == sustainable)
    ceiling = max(s["steady"]["achieved_rate"] for s in sweep["stages"])
    return {
        "model_version": sweep.get("model_version"),
        "machine": f"Cloud Run, {cfg['cpu']} vCPU, {cfg['memory']}, "
                   f"concurrency {sweep['cloud_run']['concurrency']}",
        "per_instance": {
            "sustainable_rate": sustainable,
            "latency_at_sustainable_ms": at["steady"]["client_ms"],
            "server_latency_at_sustainable_ms": at["steady"]["server_ms"],
            "max_throughput": ceiling,
            "achieved_at_sustainable": at["steady"]["achieved_rate"],
            "price_per_hour": hourly,
            "cost_per_million_comments": round(per_million(hourly["instance_based"],
                                                           sustainable), 4),
        },
        "at_target_rate": {
            "target_rate": rate, "instances": instances,
            "utilization": round(rate / (instances * sustainable), 4),
            "cost_per_hour": round(instances * hourly["instance_based"], 4),
            "cost_per_million_comments": round(per_million(instances * hourly["instance_based"],
                                                           rate), 4),
            "cost_per_million_request_based_upper_bound": round(
                per_million(instances * hourly["request_based"], rate) + per_request, 4),
        },
        "texts": sweep["texts"],
    }


def teacher_side(teacher: Mapping[str, Any], rate: float) -> dict[str, Any]:
    t = teacher["at_target_rate"]
    if t["target_rate"] != rate:
        raise ValueError(f"the teacher was priced at {t['target_rate']}/s, not {rate}/s: rerun "
                         f"python -m src.teacher.h3_cost --rate {rate}")
    p = teacher["per_instance"]
    return {
        "model_version": teacher["teacher"]["model_version"],
        "machine": f"{teacher['teacher']['gpu']} on {teacher['price']['machine']} (vLLM "
                   f"{teacher['teacher']['vllm_version']})",
        "per_instance": {"sustainable_rate": p["sustainable_rate"],
                         "latency_at_sustainable_s": p["latency_at_sustainable_s"],
                         "max_throughput": p["max_throughput"],
                         "price_per_hour": teacher["price"]["per_hour"]["total"],
                         "cost_per_million_comments": p["cost_per_million_comments"]},
        "at_target_rate": {k: t[k] for k in ("target_rate", "instances", "utilization",
                                             "cost_per_hour", "cost_per_million_comments")},
        "texts": teacher["load"]["source"],
    }


def student_accuracy(results: Mapping[str, Any], arm: str,
                     int8_meta: Mapping[str, Any] | None,
                     int8_eval: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if arm not in results["arms"]:
        raise ValueError(f"unknown arm {arm!r}; one of {sorted(results['arms'])}")
    m = results["arms"][arm]["metrics"]
    out = {"arm": arm, "model_version": results["arms"][arm]["model_version"],
           "set": "gate set (63,978 rows, unweighted)",
           "source": "Model-Pipeline/reports/student/phase2/results.json",
           "mean_auc": round(m["gate"]["mean_auc"], 4),
           "mean_pr_auc": round(m["gate"]["mean_pr_auc"], 3),
           "h2_mean_auc": round(m["h2_eval"]["mean_auc"], 4)}
    if int8_meta:
        q = int8_meta["quantization"]["validation"]
        out["int8"] = {"model_version": int8_meta["model_version"],
                       "validation_mean_auc_drop": round(q["mean_auc_drop"], 5),
                       "note": "the fp32 gate numbers above; int8's own are in its gate report"}
    if int8_eval:
        if not int8_meta:
            raise ValueError("--int8-eval needs --int8-meta (the served int8 package)")
        auc = int8_eval["mean_auc"]
        out["fp32"] = {k: out[k] for k in ("model_version", "mean_auc", "h2_mean_auc")}
        out.update({"model_version": int8_meta["model_version"],
                    "mean_auc": round(auc["gate"]["int8_cloud_run"], 4),
                    "h2_mean_auc": round(auc["h2_eval"]["int8_cloud_run"], 4),
                    "source": "Model-Pipeline/reports/student/int8/cross_platform.json "
                              "(int8 scored on Cloud Run)"})
        out.pop("mean_pr_auc", None)
        out["int8"]["note"] = "the accuracy above is int8's, scored on Cloud Run"
    return out


def build(sweep, teacher, results, cfg, arm: str, int8_meta=None,
          int8_eval=None) -> dict[str, Any]:
    rate = float(cfg["target_rate"])
    student = student_side(sweep, cfg, rate)
    teach = teacher_side(teacher, rate)
    acc = student_accuracy(results, arm, int8_meta, int8_eval)
    s_cost = student["at_target_rate"]["cost_per_million_comments"]
    t_cost = teach["at_target_rate"]["cost_per_million_comments"]
    return {
        "what": "H3: cost per million comments, student against teacher, at the same rate",
        "target_rate": rate,
        "student": student, "teacher": teach,
        "cost_ratio_teacher_over_student": round(t_cost / s_cost, 1),
        "throughput_ratio_student_over_teacher": round(
            student["per_instance"]["max_throughput"]
            / teach["per_instance"]["max_throughput"], 1),
        "accuracy": {
            "student": acc, "teacher": TEACHER_ACCURACY,
            "student_minus_stack_mean_auc": round(acc["mean_auc"]
                                                  - TEACHER_ACCURACY["stack"]["mean_auc"], 4),
            "student_minus_raw_qwen_mean_auc": round(
                acc["mean_auc"] - TEACHER_ACCURACY["raw_qwen"]["mean_auc"], 4),
        },
        "price": {"cloud_run": cfg["price"], "teacher": teacher["price"]},
        "caveats": [
            "The teacher was measured on a Kaggle T4 with the load generator on localhost (no "
            "network time); the student on Cloud Run over HTTPS from the load generator "
            "(network included), which favours the teacher.",
            "The teacher's cost is raw Qwen's: the stack's TF-IDF part is negligible on a CPU. "
            "Its accuracy is quoted for the stack (what the student learned from) and raw Qwen.",
            "Accuracy sets differ: the teacher on the weighted 20,000-row gate subset (an "
            "estimate for the full gate set), the student on the full gate set.",
            "Both sides are priced as instances kept up at list price; free tiers, sustained-use "
            "and committed-use discounts are left out.",
            f"Cloud Run prices as checked on {cfg['price']['checked']} ({cfg['price']['source']}).",
            *margin_note(sweep, student),
        ],
    }


def margin_note(sweep: Mapping[str, Any], student: Mapping[str, Any]) -> list[str]:
    """When the sustainable rate only just met the rule, say so, with the rate below it."""
    p = student["per_instance"]
    if p["achieved_at_sustainable"] >= p["sustainable_rate"]:
        return []
    below = [s for s in sweep["stages"]
             if s["keeps_up"] and s["offered_rate"] < p["sustainable_rate"]]
    note = (f"The student's sustainable rate is an offered rate: at {p['sustainable_rate']:g}/s "
            f"one instance achieved {p['achieved_at_sustainable']:g}/s (the rule asks for 95%), "
            f"so max throughput ({p['max_throughput']:g}/s) is a little below it.")
    if below:
        b = max(below, key=lambda s: s["offered_rate"])
        note += (f" With margin: {b['offered_rate']:g}/s at p95 {b['steady']['client_ms']['p95']}"
                 f" ms. Either way one instance serves the target rate.")
    return [note]


def markdown(r: Mapping[str, Any]) -> str:
    s, t, a = r["student"], r["teacher"], r["accuracy"]
    sp, tp = s["per_instance"], t["per_instance"]
    sa, ta = s["at_target_rate"], t["at_target_rate"]
    lines = [
        "# H3: serving cost, student against teacher",
        "",
        f"At **{r['target_rate']:g} comments/s**, serving the student costs "
        f"**${sa['cost_per_million_comments']:.2f}** per million comments against the teacher's "
        f"**${ta['cost_per_million_comments']:.2f}**: the teacher costs "
        f"**{r['cost_ratio_teacher_over_student']}×** as much. The student's gate-set mean AUC "
        f"is {a['student']['mean_auc']} against the stack teacher's "
        f"{a['teacher']['stack']['mean_auc']} ({a['student_minus_stack_mean_auc']:+.4f}) and raw "
        f"Qwen's {a['teacher']['raw_qwen']['mean_auc']} "
        f"({a['student_minus_raw_qwen_mean_auc']:+.4f}).",
        "",
        "| | Student | Teacher |",
        "|---|---|---|",
        f"| Model | `{s['model_version'] or a['student']['model_version']}` | "
        f"`{t['model_version']}` |",
        f"| Instance | {s['machine']} | {t['machine']} |",
        f"| Price per instance-hour | ${sp['price_per_hour']['instance_based']:.4f} | "
        f"${tp['price_per_hour']:.2f} |",
        f"| Sustainable rate, one instance | {sp['sustainable_rate']:g}/s | "
        f"{tp['sustainable_rate']:g}/s |",
        f"| Max throughput, one instance | {sp['max_throughput']:g}/s | "
        f"{tp['max_throughput']:g}/s |",
        f"| p95 at the sustainable rate | {sp['latency_at_sustainable_ms']['p95']} ms | "
        f"{tp['latency_at_sustainable_s']['p95'] * 1000:.0f} ms |",
        f"| Instances at {r['target_rate']:g}/s | {sa['instances']} | {ta['instances']} |",
        f"| Cost per hour at {r['target_rate']:g}/s | ${sa['cost_per_hour']:.4f} | "
        f"${ta['cost_per_hour']:.2f} |",
        f"| **Cost per million comments** | **${sa['cost_per_million_comments']:.2f}** | "
        f"**${ta['cost_per_million_comments']:.2f}** |",
        f"| Gate mean AUC | {a['student']['mean_auc']} | {a['teacher']['stack']['mean_auc']} "
        f"(stack), {a['teacher']['raw_qwen']['mean_auc']} (raw Qwen) |",
        "",
        f"Request-based Cloud Run billing, as an upper bound (instances busy the whole time, "
        f"plus the per-request fee): ${sa['cost_per_million_request_based_upper_bound']:.2f} "
        f"per million.",
        "",
        "## Caveats",
        "",
        *[f"- {c}" for c in r["caveats"]],
        "",
    ]
    if "int8" in a["student"]:
        q = a["student"]["int8"]
        if "fp32" in a["student"]:
            f = a["student"]["fp32"]
            note = (f"the accuracy row is int8's, scored on Cloud Run (fp32: gate "
                    f"{f['mean_auc']}, H2 {f['h2_mean_auc']}; int8 H2 "
                    f"{a['student']['h2_mean_auc']})")
        else:
            note = "the accuracy row is fp32's"
        lines[-1:-1] = [f"- Served as int8 (`{q['model_version']}`): validation mean AUC drop "
                        f"{q['validation_mean_auc_drop']} from fp32; {note}."]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", required=True, help="summarize.py output of a sweep run")
    parser.add_argument("--student-arm", required=True,
                        help="the served recipe's arm in results.json, e.g. distilbert-mixed-5ep")
    parser.add_argument("--int8-meta", help="meta.json of the served int8 package, if int8")
    parser.add_argument("--int8-eval", help="cross_platform.json: int8's accuracy on Cloud Run")
    parser.add_argument("--teacher", default=str(TEACHER))
    parser.add_argument("--results", default=str(STUDENT_RESULTS))
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", required=True, help="path prefix: writes <out>.json, <out>.md")
    args = parser.parse_args(argv)
    read = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    report = build(read(args.sweep), read(args.teacher), read(args.results),
                   load_config(args.config), args.student_arm,
                   read(args.int8_meta) if args.int8_meta else None,
                   read(args.int8_eval) if args.int8_eval else None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    out.with_suffix(".md").write_text(markdown(report))
    print(f"wrote {out.with_suffix('.json')} and {out.with_suffix('.md')}")
    print(markdown(report).split("\n\n")[1])


if __name__ == "__main__":
    main()
