"""int8 model package from an fp32 one (work plan v5 §6, serving model decision).

ONNX Runtime dynamic quantization: weights stored as int8, activations quantized per batch at
run time, so no calibration set is needed. The output is a complete §2.5 package (same
tokenizer, same interface) that serving loads unchanged.

Accepted only if it keeps the fp32 model's quality on validation: the mean AUC over the six
labels may drop by at most ``max_auc_drop`` (0.002, v5 §6). The per-label thresholds are
re-chosen on validation from the int8 scores (``thresholds.choose``, as in training), because
quantization shifts probabilities slightly and the fp32 thresholds were tuned on fp32 scores.

The result is a new candidate (``model_version`` gets ``-int8``): it goes through the gate and
registration like any trained package, on prediction files written from it:

    python -m src.student.quantize --package <fp32 package> --out <int8 package> \\
        --val <validation parquet: id, text, six labels> [--pred-out <dir>]
    python -m src.student.predict --model-dir <int8 package> --input <split> --output <file>
    python -m src.eval.gate ...  then  python -m src.pipeline.register_model --package <int8>
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.student.package import PARITY_TEXTS, sha256_file, verify_package
from src.teacher.config import LABELS, get_logger

logger = get_logger(__name__)

# smoke_tolerance: written to meta.json for deploy.sh's smoke test (deploy_tools.py tolerance).
# ONNX Runtime's int8 kernels differ by CPU (ARM vs x86, and AVX2 vs AVX-512 VNNI on x86), so
# an int8 model's scores aren't bit-identical across machines, nor across Cloud Run instances.
# Measured for v1-int8 (2026-12-03) on deploy_tools' 50 neutral reference texts: Cloud Run
# instances gave up to 2 distinct answers per text, 0.004 apart at most, and a Mac-computed
# reference was within 0.004 of every instance; fp32's 1e-4 fails. 0.01 is 2.5x that. On
# real comments the per-score difference is larger (p99 0.03, max 0.13 on the gate set) but
# AUC isn't affected (gate set 0.98417 Mac vs 0.98411 Cloud Run), so the gate should be run on
# predictions scored where the model is served (Deployment/loadtest/remote_scores.py).
DEFAULTS = {"weight_type": "QInt8", "per_channel": False, "max_auc_drop": 0.002,
            "version_suffix": "-int8", "batch_size": 64, "retune_thresholds": True,
            "smoke_tolerance": 0.01}


def quantize_onnx(src: str | Path, dst: str | Path, weight_type: str = "QInt8",
                  per_channel: bool = False) -> None:
    """Dynamic int8 quantization of ``src`` into ``dst``.

    torch's dynamo exporter leaves ``value_info`` shape annotations that disagree with ONNX
    shape inference (seen on DistilBERT: "Inferred shape and existing shape differ"), which the
    quantizer runs first. They are hints only, so they are dropped from a copy before
    quantizing; the graph and the weights are unchanged.
    """
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    with tempfile.TemporaryDirectory(prefix="quantize-") as tmp:
        clean = Path(tmp) / "clean.onnx"
        model = onnx.load(str(src))
        del model.graph.value_info[:]
        onnx.save(model, str(clean))
        quantize_dynamic(str(clean), str(dst), weight_type=getattr(QuantType, weight_type),
                         per_channel=per_channel)


def session(path: str | Path):
    import onnxruntime

    return onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def neutral_parity(fp32, int8, tokenizer, max_length: int) -> dict[str, float]:
    """Largest probability difference on the neutral PARITY_TEXTS (reported, not a limit:
    the validation AUC is the acceptance test)."""
    import numpy as np

    from src.student.predict import predict_onnx_logits

    a = predict_onnx_logits(fp32, tokenizer, PARITY_TEXTS, max_length, 1)
    b = predict_onnx_logits(int8, tokenizer, PARITY_TEXTS, max_length, 1)
    sig = lambda z: 1 / (1 + np.exp(-z.astype("float64")))  # noqa: E731
    return {"max_abs_logit_diff": float(np.abs(a - b).max()),
            "max_abs_prob_diff": float(np.abs(sig(a) - sig(b)).max())}


def auc_parity(fp32_pred, int8_pred, gold, max_drop: float) -> dict[str, Any]:
    """Mean and per-label validation AUC of both models; passes when the int8 mean AUC is at
    most ``max_drop`` below fp32's."""
    from src.eval.metrics import evaluate

    a, b = evaluate(fp32_pred, gold, LABELS), evaluate(int8_pred, gold, LABELS)
    drop = a["mean_auc"] - b["mean_auc"]
    return {
        "split": "validation", "rows": a["n"],
        "fp32_mean_auc": a["mean_auc"], "int8_mean_auc": b["mean_auc"],
        "mean_auc_drop": drop,
        "fp32_mean_pr_auc": a["mean_pr_auc"], "int8_mean_pr_auc": b["mean_pr_auc"],
        "per_label_auc_drop": {k: a["per_label"][k]["auc"] - b["per_label"][k]["auc"]
                               for k in a["per_label"]},
        "max_auc_drop": max_drop, "passed": bool(drop <= max_drop),
    }


def quantize_package(package: str | Path, out: str | Path, val,
                     settings: Mapping[str, Any] | None = None,
                     pred_out: str | Path | None = None) -> dict[str, Any]:
    """Write the int8 package for ``package`` into ``out`` and return its meta.json.

    ``val`` is the validation table (``id``, ``text``, the six labels). Raises, writing
    nothing to ``out``, if the fp32 package is invalid or the AUC drop is over the limit.
    """
    import onnxruntime
    from transformers import AutoTokenizer

    from src.student.predict import predict_onnx_logits, prediction_frame
    from src.student.thresholds import choose

    s = {**DEFAULTS, **(settings or {})}
    package, out = Path(package), Path(out)
    problems = verify_package(package)
    if problems:
        raise ValueError(f"{package} is not a valid package: {'; '.join(problems)}")
    src_meta = json.loads((package / "meta.json").read_text())
    if src_meta.get("quantization"):
        raise ValueError(f"{package} is already quantized ({src_meta['model_version']})")
    max_length = int(src_meta["max_length"])
    version = f"{src_meta['model_version']}{s['version_suffix']}"
    missing = [c for c in ("id", "text", *LABELS) if c not in val.columns]
    if missing:
        raise ValueError(f"validation table has no {missing}")

    with tempfile.TemporaryDirectory(prefix="int8-") as tmp:
        stage = Path(tmp) / "package"
        stage.mkdir()
        quantize_onnx(package / "model.onnx", stage / "model.onnx", s["weight_type"],
                      bool(s["per_channel"]))
        shutil.copytree(package / "tokenizer", stage / "tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(stage / "tokenizer")
        fp32, int8 = session(package / "model.onnx"), session(stage / "model.onnx")

        neutral = neutral_parity(fp32, int8, tokenizer, max_length)
        texts, ids = val["text"].tolist(), val["id"].astype(str).tolist()
        batch = int(s["batch_size"])
        fp32_pred = prediction_frame(ids, predict_onnx_logits(fp32, tokenizer, texts,
                                                              max_length, batch),
                                     src_meta["model_version"])
        int8_pred = prediction_frame(ids, predict_onnx_logits(int8, tokenizer, texts,
                                                              max_length, batch), version)
        parity = auc_parity(fp32_pred, int8_pred, val, float(s["max_auc_drop"]))
        logger.info("int8 %s: validation mean AUC %.5f vs fp32 %.5f (drop %.5f, limit %.4f)",
                    version, parity["int8_mean_auc"], parity["fp32_mean_auc"],
                    parity["mean_auc_drop"], parity["max_auc_drop"])
        if pred_out:
            pred_dir = Path(pred_out)
            pred_dir.mkdir(parents=True, exist_ok=True)
            fp32_pred.to_parquet(pred_dir / "val_fp32.parquet", index=False)
            int8_pred.to_parquet(pred_dir / "val_int8.parquet", index=False)
        if not parity["passed"]:
            raise ValueError(f"int8 mean AUC drop {parity['mean_auc_drop']:.5f} is over "
                             f"{parity['max_auc_drop']}: keep the fp32 package")

        if s["retune_thresholds"]:
            thresholds, report = choose(int8_pred, val)
            (stage / "thresholds_report.json").write_text(json.dumps(report, indent=2) + "\n")
        else:
            thresholds = json.loads((package / "thresholds.json").read_text())
            if (package / "thresholds_report.json").exists():
                shutil.copyfile(package / "thresholds_report.json",
                                stage / "thresholds_report.json")
        (stage / "thresholds.json").write_text(json.dumps(thresholds, indent=2) + "\n")

        files = {p.relative_to(stage).as_posix(): sha256_file(p)
                 for p in sorted(stage.rglob("*")) if p.is_file()}
        meta = {
            **src_meta, "model_version": version, "thresholds": thresholds, "files": files,
            "smoke_tolerance": float(s["smoke_tolerance"]),
            "quantization": {
                "method": "onnxruntime dynamic", "weight_type": s["weight_type"],
                "per_channel": bool(s["per_channel"]),
                "onnxruntime": onnxruntime.__version__,
                "source_model_version": src_meta["model_version"],
                "source_model_sha256": src_meta["files"]["model.onnx"],
                "thresholds": "re-chosen on validation (int8 scores)"
                              if s["retune_thresholds"] else "copied from the fp32 package",
                "source_thresholds": src_meta.get("thresholds"),
                "neutral_parity": neutral, "validation": parity,
            },
        }
        (stage / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(stage, out)

    mb = lambda p: round(p.stat().st_size / 2**20, 1)  # noqa: E731
    logger.info("int8 package %s: model.onnx %.1f MB (fp32 %.1f MB)", out,
                mb(out / "model.onnx"), mb(package / "model.onnx"))
    return meta


def summary(meta: Mapping[str, Any]) -> dict[str, Any]:
    q = meta["quantization"]
    v = q["validation"]
    return {"model_version": meta["model_version"], "source": q["source_model_version"],
            "fp32_mean_auc": round(v["fp32_mean_auc"], 5),
            "int8_mean_auc": round(v["int8_mean_auc"], 5),
            "mean_auc_drop": round(v["mean_auc_drop"], 5), "passed": v["passed"],
            "neutral_max_abs_prob_diff": round(q["neutral_parity"]["max_abs_prob_diff"], 5)}


def main(argv: Sequence[str] | None = None) -> None:
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", required=True, help="the fp32 §2.5 package")
    parser.add_argument("--out", required=True, help="folder for the int8 package")
    parser.add_argument("--val", required=True,
                        help="validation parquet with id, text and the six labels")
    parser.add_argument("--pred-out", help="also write both validation prediction files here")
    parser.add_argument("--per-channel", action="store_true")
    parser.add_argument("--keep-thresholds", action="store_true",
                        help="copy the fp32 thresholds instead of re-choosing them")
    parser.add_argument("--max-auc-drop", type=float, default=DEFAULTS["max_auc_drop"])
    args = parser.parse_args(argv)
    if not math.isfinite(args.max_auc_drop) or args.max_auc_drop < 0:
        parser.error("--max-auc-drop must be a non-negative number")
    meta = quantize_package(args.package, args.out, pd.read_parquet(args.val),
                            {"per_channel": args.per_channel,
                             "retune_thresholds": not args.keep_thresholds,
                             "max_auc_drop": args.max_auc_drop},
                            args.pred_out)
    print(json.dumps(summary(meta), indent=2))


if __name__ == "__main__":
    main()
