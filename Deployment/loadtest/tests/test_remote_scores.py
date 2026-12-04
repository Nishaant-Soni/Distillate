"""Remote scoring: prediction frames in src.student.predict's format, never the text."""

import pytest

import remote_scores

pd = pytest.importorskip("pandas")


class FakeClient:
    def __init__(self, versions=("m",)):
        self.versions = versions

    def predict(self, text):
        v = self.versions[len(text) % len(self.versions)]
        return {"scores": {lab: len(text) / 100 for lab in remote_scores.LABELS},
                "model_version": v}


def test_frame_keeps_order_and_has_no_text():
    frame = remote_scores.score_frame(FakeClient(), [7, 8, 9], ["a", "bbb", "cc"], threads=3)
    assert frame["id"].tolist() == [7, 8, 9]
    assert frame["p_toxicity"].tolist() == pytest.approx([0.01, 0.03, 0.02])
    assert str(frame["p_insult"].dtype) == "float32"
    assert list(frame.columns) == ["id"] + [f"p_{lab}" for lab in remote_scores.LABELS] + [
        "model_version"]


def test_mixed_model_versions_fail():
    with pytest.raises(RuntimeError, match="more than one model"):
        remote_scores.score_frame(FakeClient(("a", "b")), [1, 2], ["x", "yy"], threads=2)
