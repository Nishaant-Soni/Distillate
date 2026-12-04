"""int8 package from a trained tiny model's fp32 package: parity, thresholds, meta, serving."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.student.package import verify_package
from src.student.quantize import DEFAULTS, main, quantize_package
from src.student.train import run
from src.teacher.config import LABELS
from tests.student.conftest import smoke_cfg

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

FAST = ("mlflow.enabled=false", "train.max_steps=8", "train.epochs=1")


@pytest.fixture(scope="module")
def fp32(tmp_path_factory):
    from src.student.synthetic import build

    root = tmp_path_factory.mktemp("quantize")
    build(root, n=300)
    summary = run(smoke_cfg(root, *FAST, "package.enabled=true"))
    val = pd.read_parquet(root / "wiki_train_raw.parquet")[["id", "text", *LABELS]]
    return Path(summary["package"]["dir"]), val


def test_int8_package_is_valid_and_new_version(fp32, tmp_path):
    package, val = fp32
    meta = quantize_package(package, tmp_path / "int8", val, {"max_auc_drop": 1.0},
                            pred_out=tmp_path / "pred")
    out = tmp_path / "int8"
    assert verify_package(out) == []
    src_meta = json.loads((package / "meta.json").read_text())
    assert meta["model_version"] == src_meta["model_version"] + "-int8"
    assert meta["smoke_tolerance"] == DEFAULTS["smoke_tolerance"]   # for deploy.sh
    q = meta["quantization"]
    assert q["source_model_version"] == src_meta["model_version"]
    assert q["source_model_sha256"] == src_meta["files"]["model.onnx"]
    assert q["validation"]["rows"] == len(val) and q["validation"]["passed"]
    assert set(q["validation"]["per_label_auc_drop"]) <= set(LABELS)
    # The thresholds were re-chosen on the int8 scores and are what serving reads.
    thresholds = json.loads((out / "thresholds.json").read_text())
    assert sorted(thresholds) == sorted(LABELS) and thresholds == meta["thresholds"]
    assert (out / "thresholds_report.json").exists()
    # Both validation prediction files, ids and scores only.
    for name in ("val_fp32.parquet", "val_int8.parquet"):
        pred = pd.read_parquet(tmp_path / "pred" / name)
        assert "text" not in pred.columns and len(pred) == len(val)


def test_int8_is_smaller_and_serves_like_any_package(fp32, tmp_path):
    import onnxruntime
    from transformers import AutoTokenizer

    from src.student.predict import predict_onnx_logits

    package, val = fp32
    quantize_package(package, tmp_path / "int8", val, {"max_auc_drop": 1.0})
    out = tmp_path / "int8"
    assert (out / "model.onnx").stat().st_size < (package / "model.onnx").stat().st_size
    sess = onnxruntime.InferenceSession(str(out / "model.onnx"),
                                        providers=["CPUExecutionProvider"])
    tok = AutoTokenizer.from_pretrained(out / "tokenizer")
    for batch in (1, 4):      # dynamic batch and sequence survive quantization
        logits = predict_onnx_logits(sess, tok, val["text"].tolist()[:8], 32, batch)
        assert logits.shape == (8, len(LABELS))


def test_auc_drop_over_the_limit_writes_nothing(fp32, tmp_path):
    package, val = fp32
    with pytest.raises(ValueError, match="AUC drop"):
        quantize_package(package, tmp_path / "int8", val, {"max_auc_drop": -1.0})
    assert not (tmp_path / "int8").exists()


def test_refuses_an_already_quantized_package(fp32, tmp_path):
    package, val = fp32
    quantize_package(package, tmp_path / "int8", val, {"max_auc_drop": 1.0})
    with pytest.raises(ValueError, match="already quantized"):
        quantize_package(tmp_path / "int8", tmp_path / "again", val, {"max_auc_drop": 1.0})


def test_keep_thresholds_and_cli(fp32, tmp_path, capsys):
    package, val = fp32
    val.to_parquet(tmp_path / "val.parquet", index=False)
    main(["--package", str(package), "--out", str(tmp_path / "int8"),
          "--val", str(tmp_path / "val.parquet"), "--keep-thresholds", "--max-auc-drop", "1"])
    printed = json.loads(capsys.readouterr().out)
    assert printed["passed"] and printed["model_version"].endswith("-int8")
    assert (json.loads((tmp_path / "int8" / "thresholds.json").read_text())
            == json.loads((package / "thresholds.json").read_text()))


def test_validation_table_needs_text_and_labels(fp32, tmp_path):
    package, val = fp32
    with pytest.raises(ValueError, match="validation table"):
        quantize_package(package, tmp_path / "int8", val.drop(columns=["text"]))
