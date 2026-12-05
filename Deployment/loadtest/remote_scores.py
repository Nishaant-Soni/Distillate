"""Score evaluation sets through a deployed copy of the API (the serving platform's own CPUs).

Why: an int8 model's scores depend on the CPU's integer kernels. ARM (a development Mac) and
x86 (Cloud Run) differ by up to a few thousandths in probability, so the gate's prediction
files should come from the platform that serves the model. This sends each comment of the
given parquet files to ``POST /predict`` on a private load-test copy (see run_loadtest.sh
``--keep``) and writes prediction files in ``src.student.predict``'s format: ``id``,
``p_<label>`` (float32) and ``model_version``. No text is written anywhere.

    python remote_scores.py --url <copy URL> --out <dir> \
        --input val=<val.parquet> --input gate=<gate.parquet> --input bias_eval=<bias.parquet>

The identity token comes from ``LOADTEST_TOKEN`` or ``gcloud auth print-identity-token``.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LABELS = ["toxicity", "severe_toxicity", "obscene", "threat", "insult", "identity_attack"]
RETRY_STATUS = {429, 500, 502, 503, 504}


class Client:
    """One keep-alive HTTPS connection per thread to ``url``'s host."""

    def __init__(self, url: str, token: str, timeout: float = 60.0, attempts: int = 6):
        parts = urllib.parse.urlsplit(url)
        self.host, self.base = parts.netloc, parts.path.rstrip("/")
        self.headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
        self.timeout, self.attempts = timeout, attempts
        self.local = threading.local()

    def _conn(self, fresh: bool = False) -> http.client.HTTPSConnection:
        if fresh or getattr(self.local, "conn", None) is None:
            self.local.conn = http.client.HTTPSConnection(self.host, timeout=self.timeout)
        return self.local.conn

    def predict(self, text: str) -> dict:
        body = json.dumps({"text": text})
        last = "no attempt"
        for attempt in range(self.attempts):
            try:
                conn = self._conn(fresh=attempt > 0)
                conn.request("POST", self.base + "/predict", body=body, headers=self.headers)
                resp = conn.getresponse()
                data = resp.read()
                if resp.status == 200:
                    return json.loads(data)
                last = f"HTTP {resp.status}"
                if resp.status not in RETRY_STATUS:
                    break
            except (OSError, http.client.HTTPException) as e:
                last = type(e).__name__
            time.sleep(min(2 ** attempt, 20))
        raise RuntimeError(f"predict failed after retries: {last}")


def score_frame(client: Client, ids, texts, threads: int, progress=None):
    """Scores for each text, in order, as a predictions frame (no text)."""
    import pandas as pd

    def one(i):
        return client.predict(texts[i])

    out = []
    with ThreadPoolExecutor(threads) as pool:
        for r in pool.map(one, range(len(texts))):          # results come back in input order
            out.append(r)
            if progress and len(out) % 5000 == 0:
                progress(len(out))
    versions = {r["model_version"] for r in out}
    if len(versions) != 1:
        raise RuntimeError(f"responses came from more than one model: {sorted(versions)}")
    frame = pd.DataFrame({"id": list(ids)})
    for label in LABELS:
        frame[f"p_{label}"] = pd.Series([r["scores"][label] for r in out], dtype="float32")
    frame["model_version"] = versions.pop()
    return frame


def token_from_env() -> str:
    if os.environ.get("LOADTEST_TOKEN"):
        return os.environ["LOADTEST_TOKEN"]
    return subprocess.run(["gcloud", "auth", "print-identity-token"], check=True,
                          capture_output=True, text=True).stdout.strip()


def main(argv=None) -> int:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--input", action="append", required=True, metavar="STEM=PARQUET",
                    help="a split to score; written to <out>/<STEM>.parquet")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--threads", type=int, default=48)
    args = ap.parse_args(argv)

    client = Client(args.url, token_from_env())
    args.out.mkdir(parents=True, exist_ok=True)
    for spec in args.input:
        stem, _, path = spec.partition("=")
        data = pd.read_parquet(path, columns=["id", "text"])
        t0 = time.time()
        frame = score_frame(client, data["id"].tolist(), data["text"].tolist(), args.threads,
                            progress=lambda n, s=stem: print(f"  {s}: {n}", flush=True))
        del data
        frame.to_parquet(args.out / f"{stem}.parquet", index=False)
        rate = len(frame) / max(time.time() - t0, 1e-9)
        print(f"{stem}: {len(frame)} scored at {rate:.0f}/s ({frame['model_version'].iloc[0]})",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
