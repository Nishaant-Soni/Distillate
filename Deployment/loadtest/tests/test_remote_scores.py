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


def test_instance_variation_summary():
    np = pytest.importorskip("numpy")
    import instance_variation as iv

    def ans(score, flagged, low):
        scores = {lab: 0.0 for lab in remote_scores.LABELS}
        scores["toxicity"] = score
        flags = {lab: False for lab in remote_scores.LABELS}
        flags["toxicity"] = flagged
        return {"scores": scores, "flagged": flags, "flag": flagged, "low_confidence": low}

    s = iv.summarize({0: [ans(0.1, False, False)] * 3,
                      1: [ans(0.50, True, True), ans(0.48, False, True)]})
    assert s["comments_with_more_than_one_answer"] == 1
    assert s["score_spread_per_comment"]["max"] == pytest.approx(0.02)
    assert s["comments_with_a_label_flag_flip"] == 1
    assert s["of_which_low_confidence_on_every_answer"] == 1
    assert s["comments_with_overall_flag_flip"] == 1
    assert np is not None
