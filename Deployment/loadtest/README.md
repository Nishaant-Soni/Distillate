# Load test and H3 (`Deployment/loadtest/`)

Work plan v5 §6, Shivam's lane:

- **Serving model decision:** int8 DistilBERT (v1 quantized) vs v2 MiniLM, at batch size 1 on the
  Cloud Run CPU size (2 vCPU, 2 GiB). Promote whichever passes the gate and meets the 50 ms p95
  budget. If neither does, pick the faster one that passes and report the measured p95.
- **Load test** (Locust) on Cloud Run: instances rise with load and latency holds. The results
  set the final `containerConcurrency` and `maxScale` in
  [../deploy/service.yaml](../deploy/service.yaml).
- **H3 report:** cost per million comments for the student and the teacher at the same request
  rate, each one's single-instance ceiling, and the cost ratio next to the accuracy difference.

| File | What it does |
|---|---|
| [config.yaml](config.yaml) | The stages per mode, the keeps-up rule, the target rate (10/s), and Cloud Run prices |
| [locustfile.py](locustfile.py) | `POST /predict` users. Records each request (time, stage, client and server latency, status), never the text |
| [texts.py](texts.py) | The teacher's 2,000 H3 load comments, by id, from the private drift batches (`--drift-dir`, kept in memory). Otherwise neutral filler with the same length distribution |
| [run_loadtest.sh](run_loadtest.sh) | Deploys a private copy of the service, runs Locust, deletes the copy, then summarizes |
| [summarize.py](summarize.py) | Per-stage rate, p50/p95/p99, errors, instances (Cloud Monitoring), and the keeps-up rule; writes `reports/loadtest_<mode>.json` |
| [h3_report.py](h3_report.py) | `reports/h3_report.{json,md}` from the sweep and `Model-Pipeline/reports/h3_teacher_cost.json` |
| [remote_scores.py](remote_scores.py) | Prediction files for the gate, scored through a deployed copy (the serving CPU); no text written |
| [instance_variation.py](instance_variation.py) | The same comments sent repeatedly to several instances: how much int8's answers differ, and flag flips (metrics only) |

## The load never touches production

`run_loadtest.sh` deploys `distillate-api-loadtest` from the image you give it (default: the
image `distillate-api` runs now). It uses the same CPU, memory and service account, plus the
mode's concurrency and max instances. The copy is **private** (Locust sends an identity token)
and has the app's rate limit off. It is deleted when the run ends. Production's traffic, its
request logs, and the drift stream never see synthetic requests. `plan.py` refuses a config
that names `distillate-api`.

## Modes

| Mode | Instances | Stages (requests/s × seconds) | For |
|---|---|---|---|
| `latency` | 1, concurrency 1 | 2 × 300 | batch-1 latency on the Cloud Run CPU: the serving model decision |
| `sweep` | 1 | 5, 10, 20, 30, 40, 60, 80 × 120 | one instance's ceiling: H3's sustainable rate |
| `scale` | up to 5 | 2, 10, 25, 50, 10 × 120–240 | instances rising with load while latency holds |

**Keeps up** uses the same rule as the teacher's H3 run: p95 at most 2 s, no errors, and at
least 95% of the offered rate achieved. Each stage's first 30 s are left out of its steady-state
numbers. Each Locust user sends one request per second, so a stage at rate R runs R users.

## Run

```bash
cd Deployment/loadtest
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
PYTHON=.venv/bin/python ./run_loadtest.sh --mode sweep --drift-dir <civil drift batches>
PYTHON=.venv/bin/python ./run_loadtest.sh --mode scale --drift-dir <civil drift batches>
.venv/bin/python h3_report.py --sweep reports/loadtest_sweep.json \
    --student-arm distilbert-mixed-5ep [--int8-meta <int8 package>/meta.json \
    --int8-eval ../../Model-Pipeline/reports/student/int8/cross_platform.json] --out reports/h3_report
```

Run under `caffeinate` with the lid open: a sleeping load generator spoils the run.
`--image` picks the image (default: the revision serving traffic), `--name` a report suffix,
`--concurrency` overrides the mode's.

The caller needs Cloud Run Admin, Service Account User on `distillate-api`'s service account,
and Monitoring Viewer in `distillate-mlops`. The drift batches are
`data/processed/civil/drift/batch_*.parquet` from the pipeline's DVC remote. Without
`--drift-dir`, neutral filler is sent and the summary says so.

Raw results (`results/<mode>-<time>/`: Locust's CSVs and HTML report, `requests.csv`,
`run.json`) are gitignored. They hold timings and status codes, no text. The summaries in
`reports/` are committed.

## Serving model decision: int8 DistilBERT vs MiniLM

1. **int8 package**, from v1 (`distilbert-mixed-5ep`), with the AUC parity check on validation
   (mean AUC drop at most 0.002). The thresholds are re-chosen on the int8 scores:

   ```bash
   cd Model-Pipeline
   python -m src.student.quantize --package <v1 package> --out <v1-int8> \
       --val <validation parquet> --pred-out <dir>
   ```

2. **Images** for both candidates without moving traffic or `@production`:
   `Deployment/deploy/deploy.sh --package-dir <v1-int8> --label int8`, and the same for v2's
   package. Each one prints the image it built.
3. **Latency** on the Cloud Run CPU: `run_loadtest.sh --mode latency --image <image>` for each
   candidate. Compare the server p95 (`server_ms`, tokenize plus ONNX Runtime) with the 50 ms
   budget.
4. **Gate:** v2 has already passed. The int8 package is a new candidate (`model_version`
   `…-int8`). It goes through the same gate on prediction files scored from it
   (`python -m src.student.predict --model-dir <v1-int8> …`, then `src.eval.gate`), then
   `src.pipeline.register_model`.

5. **int8 on x86:** ONNX Runtime's int8 kernels differ by CPU, so an int8 model's scores on a
   Mac (ARM) aren't Cloud Run's (x86), and Cloud Run's own instances can differ from each
   other. Score the gate's prediction files on Cloud Run with
   [remote_scores.py](remote_scores.py) (a private copy: `run_loadtest.sh --keep`, or
   `gcloud run deploy distillate-api-loadtest …`). `deploy.sh`'s smoke test takes the
   package's `smoke_tolerance` (0.01 for int8, from `quantize.py`) instead of fp32's 1e-4.
   Across instances, on 2,000 gate comments sent 6 times each: 75% got two answers (spread
   p99 0.047, max 0.08) and a label's flag flipped for 0.7%, all of them `low_confidence`
   ([instance_variation.json](../../Model-Pipeline/reports/student/int8/instance_variation.json)).

## Results (2026-12-03/04)

All on Cloud Run in us-east1 (2 vCPU, 2 GiB), with the teacher's 2,000 H3 load comments (Civil
drift, by id). Locust ran on a Mac over the internet, so client times include about 70 ms of
network; server times are the service's own `latency_ms`.

**Serving model: int8 DistilBERT** (`student-distilbert-mixed-5ep-20261112T210931Z-int8`).
Batch-1 latency at 2/s on one instance, concurrency 1 (`reports/loadtest_latency_*.json`):

| Model | Server p50 | Server p95 | Server p99 | Gate |
|---|---|---|---|---|
| **int8 DistilBERT (v1 quantized)** | 17 ms | **81 ms** | 110 ms | passed (on Cloud Run's scores) |
| v2 MiniLM (fp32) | 25 ms | 128 ms | 183 ms | passed (Phase 2) |
| v1 DistilBERT (fp32, serving now) | 38 ms | 137 ms | 160 ms | production |

Neither candidate meets the 50 ms p95 budget, so the plan's fallback applies: the faster one
that passes, int8, with its measured p95 of 81 ms (41% below the fp32 model serving now). The
tail comes from long comments (p95 957 characters, truncated at 256 tokens); the median is
17 ms. int8's gate, on predictions scored by the serving image on Cloud Run:
[gate_report_cloud_run.md](../../Model-Pipeline/reports/student/int8/gate_report_cloud_run.md)
(gate-set mean AUC 0.9841 against fp32's 0.9845, floor 0.9795; no bias slice over a limit).
Registered on 2026-12-04 as `distillate-student` **v3**, `@staging`, with those prediction
files; not promoted: `@production` and all traffic stay on v1 until the team deploys it
(`Deployment/deploy/deploy.sh --version 3`).
Mac-vs-Cloud Run score differences and AUCs:
[cross_platform.json](../../Model-Pipeline/reports/student/int8/cross_platform.json).

**One instance** (`reports/loadtest_sweep.json`, concurrency 4): keeps up to 40 comments/s
(38.1 achieved, p95 1.4 s; 30/s at p95 330 ms), tops out near 39/s. At concurrency 2
(`reports/loadtest_sweep_c2.json`) it tops out near 27/s with higher latency, so concurrency
stays 4.

**Scaling** (`reports/loadtest_scale.json`, up to 5 instances): 2 → 10 → 25 → 50 → 10/s took
it from 1 to 2 to 5 instances, with no errors and client p95 at most 267 ms; 19,603 requests.
[../deploy/service.yaml](../deploy/service.yaml) keeps concurrency 4 and max instances 5.

**H3** ([reports/h3_report.md](reports/h3_report.md)): at 10 comments/s the student costs
$4.00 per million comments against the teacher's $30.00 (7.5×), with a gate-set mean AUC of
0.9841 against the stack teacher's 0.9822 and raw Qwen's 0.9588.

Not measured cleanly, so left out: a first scale run (the Mac slept mid-run), and a first
concurrency-4 sweep while the Mac was busy with other work. The concurrency-2 sweep ran with
that work too; its server-side numbers are unaffected.

## Tests

```bash
.venv/bin/python -m pytest tests -q && .venv/bin/ruff check .
```

The tests need no network, GCP or running service.
