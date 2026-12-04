"""Instance-to-instance variation of the int8 service on real comments (metrics only, no text/ids).

Send the same comments several times, in shuffled order, to a private copy kept at several
instances (``gcloud run deploy distillate-api-loadtest ... --min-instances 5``), and compare
each comment's answers: how many distinct answers, the score spread, and flag flips.

    python instance_variation.py <copy URL> <gate parquet> <out.json> [N] [REPEATS]

Result for v3 (2026-12-04): Model-Pipeline/reports/student/int8/instance_variation.json.
"""

from __future__ import annotations

import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import remote_scores as rs


def summarize(answers: dict[int, list[dict]]) -> dict:
    """Per-comment comparison of the answers; no text or ids."""
    import numpy as np

    spreads, distinct, flips, flips_low_conf, flag_flips = [], [], 0, 0, 0
    for rs_ in answers.values():
        spreads.append(max(max(r["scores"][lab] for r in rs_) - min(r["scores"][lab] for r in rs_)
                           for lab in rs.LABELS))
        distinct.append(len({json.dumps(r["scores"], sort_keys=True) for r in rs_}))
        if any(len({r["flagged"][lab] for r in rs_}) > 1 for lab in rs.LABELS):
            flips += 1
            flips_low_conf += all(r["low_confidence"] for r in rs_)
        flag_flips += len({r["flag"] for r in rs_}) > 1
    spreads = np.array(spreads)
    return {
        "comments_with_more_than_one_answer": int(sum(d > 1 for d in distinct)),
        "max_distinct_answers_per_comment": int(max(distinct)),
        "score_spread_per_comment": {
            "median": float(np.median(spreads)), "p99": float(np.quantile(spreads, 0.99)),
            "max": float(spreads.max()), "share_over_0.01": float((spreads > 0.01).mean()),
        },
        "comments_with_a_label_flag_flip": flips,
        "of_which_low_confidence_on_every_answer": int(flips_low_conf),
        "comments_with_overall_flag_flip": int(flag_flips),
    }


def main(argv: list[str]) -> int:
    import pandas as pd

    url, gate, out = argv[0], argv[1], argv[2]
    n = int(argv[3]) if len(argv) > 3 else 2000
    repeats = int(argv[4]) if len(argv) > 4 else 6
    texts = pd.read_parquet(gate, columns=["text"]).sample(n=n, random_state=42)["text"].tolist()
    client = rs.Client(url, rs.token_from_env())
    jobs = [i for _ in range(repeats) for i in range(n)]
    random.Random(42).shuffle(jobs)
    with ThreadPoolExecutor(40) as pool:
        results = list(pool.map(lambda i: (i, client.predict(texts[i])), jobs))
    answers: dict[int, list[dict]] = {}
    for i, r in results:
        answers.setdefault(i, []).append(r)
    summary = {
        "what": "int8 v3 on Cloud Run: the same comment sent several times, answered by "
                "different instances (min 5 instances); scores and flags compared per comment",
        "comments": n, "repeats": repeats, "responses": len(results),
        "source": "random sample of the Wikipedia gate set (seed 42); no text or ids recorded",
        **summarize(answers),
    }
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
