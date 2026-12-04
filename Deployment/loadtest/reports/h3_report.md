# H3: serving cost, student against teacher

At **10 comments/s**, serving the student costs **$4.00** per million comments against the teacher's **$30.00**: the teacher costs **7.5×** as much. The student's gate-set mean AUC is 0.9841 against the stack teacher's 0.9822 (+0.0019) and raw Qwen's 0.9588 (+0.0253).

| | Student | Teacher |
|---|---|---|
| Model | `student-distilbert-mixed-5ep-20261112T210931Z-int8` | `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554` |
| Instance | Cloud Run, 2 vCPU, 2Gi, concurrency 4 | Tesla T4 on n1-standard-4 (vLLM 0.31.0) |
| Price per instance-hour | $0.1440 | $0.54 |
| Sustainable rate, one instance | 40/s | 6/s |
| Max throughput, one instance | 38.856/s | 7.469/s |
| p95 at the sustainable rate | 1435.4 ms | 1876 ms |
| Instances at 10/s | 1 | 2 |
| Cost per hour at 10/s | $0.1440 | $1.08 |
| **Cost per million comments** | **$4.00** | **$30.00** |
| Gate mean AUC | 0.9841 | 0.9822 (stack), 0.9588 (raw Qwen) |

Request-based Cloud Run billing, as an upper bound (instances busy the whole time, plus the per-request fee): $5.70 per million.

## Caveats

- The teacher was measured on a Kaggle T4 with the load generator on localhost (no network time); the student on Cloud Run over HTTPS from the load generator (network included), which favours the teacher.
- The teacher's cost is raw Qwen's: the stack's TF-IDF part is negligible on a CPU. Its accuracy is quoted for the stack (what the student learned from) and raw Qwen.
- Accuracy sets differ: the teacher on the weighted 20,000-row gate subset (an estimate for the full gate set), the student on the full gate set.
- Both sides are priced as instances kept up at list price; free tiers, sustained-use and committed-use discounts are left out.
- Cloud Run prices as checked on 2026-12-03 (https://cloud.google.com/run/pricing).
- The student's sustainable rate is an offered rate: at 40/s one instance achieved 38.067/s (the rule asks for 95%), so max throughput (38.856/s) is a little below it. With margin: 30/s at p95 327.19 ms. Either way one instance serves the target rate.
- Served as int8 (`student-distilbert-mixed-5ep-20261112T210931Z-int8`): validation mean AUC drop 0.00011 from fp32; the accuracy row is int8's, scored on Cloud Run (fp32: gate 0.9845, H2 0.9399; int8 H2 0.9377).

