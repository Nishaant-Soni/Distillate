"""The load test's comments: the teacher's H3 load (real drift text, in memory only) or neutral
filler with the same length distribution.

Comment text is never written anywhere: not to the request log, the summary, or Locust's CSVs
(they hold the endpoint name, never bodies).
"""

from __future__ import annotations

import csv
import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
# Neutral words only, as in serving's REFERENCE_TEXTS: no comment text in the repository.
WORDS = ("thanks", "for", "the", "edit", "to", "article", "please", "see", "talk", "page",
         "section", "source", "link", "in", "image", "note", "was", "changed", "back", "user",
         "fact", "check", "revert", "citation", "needed", "added", "reference", "and", "a")


def load_ids(path: str | Path) -> list[str]:
    """The load's comment ids, in request order (``order``, ``id``, ``batch`` columns)."""
    with Path(path).open(newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["order"]))
    if not rows:
        raise ValueError(f"{path} has no ids")
    return [str(r["id"]) for r in rows]


def drift_texts(drift_dir: str | Path, ids: Sequence[str]) -> list[str]:
    """Texts for ``ids`` (in that order) from the Civil drift batches ``batch_*.parquet``."""
    import pyarrow.parquet as pq

    files = sorted(Path(drift_dir).glob("batch_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no batch_*.parquet in {drift_dir}")
    wanted, found = set(ids), {}
    for f in files:
        table = pq.read_table(f, columns=["id", "text"]).to_pydict()
        for i, text in zip(table["id"], table["text"], strict=True):
            if str(i) in wanted:
                found[str(i)] = text
    missing = [i for i in ids if i not in found]
    if missing:
        raise ValueError(f"{len(missing)} of {len(ids)} load ids aren't in {drift_dir} "
                         f"(first: {missing[0]})")
    return [found[i] for i in ids]


def synthetic_texts(n: int, seed: int, chars_p50: float, chars_p95: float) -> list[str]:
    """``n`` neutral texts whose character lengths are lognormal through the given p50 and p95
    (the H3 load's: 197 and 957, mean about 300)."""
    if not 0 < chars_p50 < chars_p95:
        raise ValueError("need 0 < chars_p50 < chars_p95")
    rng = random.Random(seed)
    mu, sigma = math.log(chars_p50), (math.log(chars_p95) - math.log(chars_p50)) / 1.6449
    out = []
    for _ in range(n):
        target = max(1, round(math.exp(rng.gauss(mu, sigma))))
        words: list[str] = []
        length = -1
        while length < target:
            word = rng.choice(WORDS)
            words.append(word)
            length += len(word) + 1
        out.append(" ".join(words))
    return out


def load(cfg: Mapping[str, Any], drift_dir: str | Path | None = None) -> tuple[list[str], dict]:
    """``(texts, description)``; the description (source, count, length percentiles) goes into
    the summary, the texts never do."""
    t = cfg["texts"]
    if drift_dir:
        ids_file = (HERE / t["ids_file"]).resolve()
        texts = drift_texts(drift_dir, load_ids(ids_file))
        source = f"H3 load: Civil drift comments, ids from {Path(t['ids_file']).name}"
    else:
        s = t["synthetic"]
        texts = synthetic_texts(int(s["n"]), int(s["seed"]), float(s["chars_p50"]),
                                float(s["chars_p95"]))
        source = "synthetic neutral filler with the H3 load's length distribution"
    chars = sorted(len(x) for x in texts)
    pick = lambda q: chars[min(len(chars) - 1, int(q * len(chars)))]  # noqa: E731
    return texts, {"source": source, "comments": len(texts),
                   "chars": {"mean": round(sum(chars) / len(chars), 1),
                             "p50": pick(0.5), "p95": pick(0.95)}}
