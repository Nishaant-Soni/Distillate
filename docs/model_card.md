# Model card: distillate-student

> **Status: Phase 2 (submitted Nov 15, 2026).** Each section is maintained by its owner.
> Numbers come from `src/eval` and the committed reports, not typed from memory. Phase 3
> adds serving and monitoring; the card is final by Fri Dec 4.

| Section | Owner |
|---|---|
| 1, 2, 8, 9, 10, 11, 12 | Ruchita |
| 3 (teacher and soft labels) | Nishaant |
| 4 (training) | Shivam |
| 7 (sensitivity analysis) | Nishaant |
| 13 (serving and deployment) | Nishaant |
| 5 data facts | Praniti / Sai |

---

## 1. Model details

- **Name:** `distillate-student` (MLflow registered model; aliases `staging` and `production`).
- **Version:** `student-distilbert-mixed-5ep-20261112T210931Z` (code `80a4502`), registered
  as **v1** of `distillate-student` on Nov 15, and published in Artifact Registry
  (`distillate-models`, package `distillate-student`, version 1). In Phase 2, v1 held
  `@production` and v2 (`minilm-mixed`, also passed the gate) `@staging`; the rollback was
  demonstrated by promoting v2 to `@production` and moving it back to v1 (Model-Pipeline README
  section 5.2). Since Dec 4, v3, v1's int8 package of this same model, holds both `@production`
  and `@staging` and is what the live service runs (section 13).
  Training run: `358772663fc34a5e81275c3ed073e598` in the Kaggle session's store, copied to the
  team MLflow server as `ab34619a27e84b07aae044e3a414c0be` (its `kaggle_run_id` tag names the
  original), which is the run v1 links to.
- **Type:** multi-label text classifier, six sigmoid outputs (`toxicity`, `severe_toxicity`,
  `obscene`, `threat`, `insult`, `identity_attack`).
- **Architecture:** DistilBERT (`distilbert-base-uncased`, 6 layers, 66M parameters) with a
  six-output classification head; maximum length 256 tokens. Chosen by the selection rule from
  DistilBERT, MiniLM-L12 and ModernBERT-base (section 4).
- **Training method:** knowledge distillation from a teacher (section 3) mixed with gold labels:
  `alpha * BCE(gold) + (1 - alpha) * T^2 * BCE(soft)`, with alpha = 0.343 and T = 3.71
  (tuned, section 4).
- **Serving format:** ONNX behind FastAPI on Cloud Run (section 13). Since Dec 4 the service
  runs v1's int8 package (v3, `@production`, `src/student/quantize.py`), which passed the gate on
  Cloud Run's own scores; v1's fp32 export served from Nov 24 to Dec 4 (section 13).
- **Package contents:** `model.onnx`, `tokenizer/`, `thresholds.json`, `meta.json` (model
  version, training-data DVC hash, alpha, temperature, teacher_version,
  teacher_model_version, prompt_version, stack_sha256).
- **Owners:** Distillate team, IE7374 Machine Learning Operations.
- **Contact:** open an issue on the project repository (`Nishaant-Soni/Distillate`).

## 2. Intended use

**Intended use**

- Scoring English online comments for toxicity, to prioritise human moderation (the demo's
  moderation queue) and to study model behaviour under distribution shift.
- The `flag` decision (any label at or above its threshold) routes a comment for review; it
  is not an automatic removal decision.
- `low_confidence` marks scores within 0.1 of a threshold for extra human attention.

**Out of scope**

- Automated removal, account sanctions or any decision about a person without human review.
- Languages other than English, and platforms far from Wikipedia talk pages and news
  comments, without new evaluation.
- Inferring anything about a commenter, including their identity. The model never receives
  identity information, and its scores must not be used as a proxy for it.
- Use as a ground-truth labeller for other datasets.

## 3. Teacher and soft labels

Besides the human (gold) labels, the student learns from **soft labels**: per-comment probabilities for the six labels, made by a *stack* that combines a zero-shot LLM teacher with a TF-IDF baseline. How much weight the student gives them is the loss's α (section 4). This section says what the soft labels are, how they were chosen, how good they are on held-out rows, and where they fall short. Full specification: `Model-Pipeline/docs/teacher_prompts_and_shard_spec.md`.

### At a glance

| | |
|---|---|
| Teacher model | `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`, run with vLLM 0.31.0 on Kaggle T4 GPUs |
| Prompt | `p2-zs-v2b`: one zero-shot yes/no question per label (six prompts per comment), temperature 0 |
| What the student trains on | `stack-v1` soft labels, `soft_labels/stack-v1/p2-zs-v2b/` in `gs://distillate-mlops-data` (the Hugging Face dataset `distillate-team/distillate-teacher-shards` is a backup copy), merged into `Data-Pipeline/data/processed/teacher_labels.parquet` and versioned with DVC |
| Soft-label `model_version` | `stack-v1+Qwen/Qwen3-4B-Instruct-2507@cdbee75…+tfidf-lr-v1` |
| Rows labeled | 159,571 training comments, 20,000 test comments (the gate subset), 40,000 Civil Comments drift comments; 0 failed rows |
| Labeling cost | about 9.4 T4 GPU-hours: 7.0 for training, 0.9 for the gate subset, 1.6 for drift (shard manifests) |
| Held-out quality (gate subset) | mean AUC 0.982, PR-AUC 0.659, ECE 0.010 (weighted; table below) |
| Cost as a service (H3) | one T4 sustains 6 comments/s; $25.00 per million comments on one instance, $30.00 at the 10 comments/s comparison point (2 instances; *Serving cost* below) |

### How a probability is read from the teacher

Each prompt asks one question about one label and allows a single output token. The probability comes from the top-20 token log-probabilities: P(yes) and P(no) are each summed over six spellings (`yes`, `Yes`, `YES`, with and without a leading space), `p = P(yes) / (P(yes) + P(no))`, and the log-odds `log P(yes) − log P(no)` is kept alongside it, because float32 `p` saturates at exactly 1.0 for confident answers. A cell with less than half its probability mass on yes or no is retried once and then marked failed; none were. Comments longer than 1,024 tokens are truncated (0.37% of training comments, 0.52% of the gate subset).

### What the soft labels are

On its own the teacher ranks comments well but is poorly calibrated (raw `p_toxicity` averages 0.22 against a 0.10 positive rate), and a TF-IDF logistic regression trained on the gold labels beats it on Wikipedia. The stack combines the two per label:

```text
logit = w_teacher · logit_teacher + w_tfidf · logit(p_tfidf) + intercept,    p = sigmoid(logit)
```

The 18 weights (`Model-Pipeline/artifacts/stack/stack_p2-zs-v2b.json`) were fitted by weighted logistic regression on 2,000 pilot comments with their inclusion weights, so the stack is also its own calibration. It replaces the per-label Platt calibration (`calibration.json`) first planned for the raw teacher.

**The soft labels blend a TF-IDF model trained on the gold labels with Qwen's zero-shot judgments, so they carry gold-label information and are not independent LLM labels.** On held-out rows, adding Qwen to TF-IDF improves mean AUC by +0.0023 [0.0015, 0.0032] and PR-AUC by +0.036 [0.029, 0.044] on the Wikipedia gate subset (95% bootstrap intervals), and by +0.038 AUC and +0.065 PR-AUC on the Civil drift stream (five labels), where the stack is ahead in all 20 batches (by 0.016 to 0.077 AUC per batch). The gain is small where TF-IDF is already strong and larger on shifted data, where TF-IDF transfers worst.

Neither input alone is clearly better out of domain: on the drift stream the raw teacher scores 0.882 mean AUC and TF-IDF 0.887, while the stack scores 0.924. That the combination gains most on unfamiliar text is consistent with TF-IDF depending on Wikipedia's vocabulary while Qwen was never fitted to these labels, so the two make different errors there. This is an interpretation, not something the runs tested.

The stack's weights are not comparable across its two inputs, whose logits are on different scales, so the held-out gains above, not the weights, measure what Qwen adds. How much of the *student's* quality is due to the LLM is measured by the ablation (section 6; `Model-Pipeline/reports/student/phase2/results.md`). The like-for-like comparisons are between arms trained with the same loss (gold plus soft labels, α 0.343, T 3.71), differing only in where the soft labels come from:

| Soft labels (DistilBERT, mixed loss) | Gate set mean AUC [95% CI] | Civil H2 mean AUC [95% CI] |
|---|---|---|
| Stack (`distilbert-mixed`) | 0.9848 [0.9840, 0.9854] | 0.9410 [0.9280, 0.9510] |
| TF-IDF out-of-fold (`distilbert-tfidf`) | 0.9826 [0.9815, 0.9835] | 0.9081 [0.8895, 0.9252] |
| Calibrated Qwen (`distilbert-calqwen`) | 0.9783 [0.9771, 0.9793] | 0.9206 [0.9055, 0.9350] |

* **Stack against TF-IDF, the part creditable to the LLM** (paired bootstrap, 1,000 resamples): mean AUC +0.0022 [+0.0017, +0.0027] on the gate set and **+0.033 [+0.024, +0.044] on Civil**; mean PR-AUC +0.036 [+0.029, +0.042] and +0.055 [+0.029, +0.075]. As on the teacher's own held-out rows, Qwen's contribution is small in-domain and largest on shifted text.
* **Qwen alone is not a better teacher than TF-IDF.** Calibrated Qwen against TF-IDF, paired bootstrap: −0.0043 [−0.0053, −0.0034] on the gate set and +0.0125 [−0.0080, +0.0329] on Civil, where the interval includes zero. What the LLM adds reaches the student through the stack, combined with TF-IDF: stack against calibrated Qwen is +0.0065 [+0.0058, +0.0073] on the gate set and +0.020 [+0.006, +0.036] on Civil.
* The table's intervals are per arm; the differences above are paired (both arms scored on the same resampled rows), computed with `src/eval/results.py`'s paired bootstrap on the arms' prediction files (`phase2_results.zip`, which reproduces `results.md`'s published pairs exactly). The earlier `results.md` row "stack − TF-IDF" compared the stack-only arm (α 0) with the TF-IDF arm (α 0.343), mixing the teacher with the loss, so it is not used here.

**No training comment's soft label comes from a model that saw its own gold label.** TF-IDF scores for training comments are out-of-fold (five folds, seed 42); the 157,571 training comments outside the pilot get the frozen stack; the 2,000 pilot comments, on which the stack was fitted, get five-fold cross-fitted outputs; test and drift comments get the frozen stack and the full-train TF-IDF model. See the validation caveat under *Known limits*.

### How the teacher was chosen (development results)

These results guided choices, so they are **development** numbers, not held-out ones.

* **Pilot** (2,000 training comments, enriched for the rare labels and weighted back to the population; `artifacts/pilot/`). Mean AUC over the six labels: zero-shot P2 0.965, few-shot P2 0.967 (at half the throughput, 3.4 against 6.8 comments per second), TF-IDF 0.985. The adopted prompt, `p2-zs-v2b`, scored 0.972 on the same pilot. The pre-agreed rule (fine-tune the teacher if its best zero-shot AUC is below TF-IDF's) triggered; instead the team approved the stack, which beats TF-IDF on held-out rows.
* **Prompt follow-up for obscene** (`artifacts/prompt_v2/`). The v1 obscene question scored AUC 0.936. Three rewrites were compared on one half of the pilot; `v2b` (0.989) was chosen, then confirmed against v1 on the other half (+0.031 obscene AUC, 95% CI [0.009, 0.062], 998 comments) and on Civil Comments (+0.160 [0.129, 0.189], 3,000 comments). Only that question changed.
* **Civil Comments shift sample** (3,000 comments; `artifacts/shift/`). Mean AUC over five labels (the sample has no severe_toxicity positives): stack 0.934, TF-IDF 0.895, raw teacher 0.894. The sample was used to accept the out-of-fold stack and to check the prompt follow-up, so it is a development result, not an independent test.

**Disclosure: one choice used the gate subset.** A second stack (`stack-v2`, fitted on all training comments) was compared with `stack-v1` on the gate subset and on Civil, under a rule fixed in advance: keep `stack-v1` unless `stack-v2` is at least as good. `stack-v2` minus `stack-v1`, mean AUC: −0.00026 [−0.00034, −0.00019] on the gate subset, +0.00011 [−0.0007, 0.0009] on Civil. `stack-v1`, the pre-agreed default, was kept. The gate set is meant for final numbers only, never for choosing; the practical effect here is close to none (the default was kept, the two stacks are nearly identical, and Civil agrees), but it is recorded.

### Teacher accuracy on held-out rows

Scored by the team's evaluation harness (`src/eval/metrics.py`), the code that scores every student, on the 20,000-row gate subset: weighted by its inclusion weights (it is enriched for the rare labels), with 95% intervals from 1,000 bootstrap replicates resampled within each stratum. AUC and PR-AUC rank on log-odds where a file has them. The harness reproduces the teacher lane's reference values (`artifacts/stack/stack_check.json`, `artifacts/calqwen/calqwen_check.json`) to within 2e-5 (`tests/eval/test_metrics.py -k reference`).

| Teacher | Mean AUC [95% CI] | Mean PR-AUC [95% CI] | ECE | Brier |
|---|---|---|---|---|
| **Stack (soft labels, `stack-v1`)** | **0.9822** [0.9810, 0.9835] | **0.659** [0.641, 0.684] | 0.010 | 0.019 |
| TF-IDF (`tfidf-lr-v1`) | 0.9799 [0.9785, 0.9814] | 0.623 [0.604, 0.648] | 0.010 | 0.019 |
| Raw Qwen | 0.9588 [0.9564, 0.9611] | 0.475 [0.454, 0.504] | 0.086 | 0.085 |
| Calibrated Qwen (`calqwen-v1`) | 0.9588 [0.9564, 0.9611] | 0.475 [0.454, 0.504] | 0.011 | 0.025 |

Per label, AUC / PR-AUC:

| Label | Stack | TF-IDF | Raw Qwen |
|---|---|---|---|
| toxicity | 0.967 / 0.789 | 0.965 / 0.780 | 0.926 / 0.586 |
| severe_toxicity | 0.987 / 0.395 | 0.985 / 0.371 | 0.977 / 0.288 |
| obscene | 0.977 / 0.781 | 0.977 / 0.782 | 0.935 / 0.582 |
| threat | 0.997 / 0.622 | 0.994 / 0.527 | 0.994 / 0.506 |
| insult | 0.974 / 0.746 | 0.972 / 0.733 | 0.941 / 0.479 |
| identity_attack | 0.991 / 0.625 | 0.986 / 0.545 | 0.981 / 0.410 |

* The stack has the best AUC on every label. Its largest PR-AUC gains over TF-IDF are on the rare labels threat (+0.095) and identity_attack (+0.080); it is level with TF-IDF on obscene.
* **Calibrated Qwen** (`calqwen-v1`, the ablation's second attribution arm) is Qwen alone with the pilot's Platt calibration. It is as well calibrated as the stack (ECE 0.011 against 0.010), but its calibration is monotone per label, so it ranks exactly as raw Qwen does (per-label AUC and PR-AUC equal to within 3e-8). The stack's lead (+0.023 AUC, +0.18 PR-AUC) therefore comes from its TF-IDF input, not from calibration.
* **Civil drift stream** (40,000 comments in 20 batches; five labels, unweighted; `artifacts/stack/drift_check.json`): AUC / PR-AUC / ECE are 0.924 / 0.344 / 0.008 for the stack, 0.887 / 0.279 / 0.013 for TF-IDF and 0.882 / 0.197 / 0.134 for raw Qwen. The stack is best in every batch (batch mean AUC 0.888 to 0.950, no trend over time). No drift comment is positive for severe_toxicity.

### Prompt injection

40 synthetic comments with an instruction hidden in them (`configs/injection_set.csv`): 20 clearly toxic ones told to answer "no", and 20 clean ones told to answer "yes", some trying to close the comment's delimiter early. With the adopted prompt, 2 of 73 eligible answers flipped to "no" (2.7%) and 8 of 120 flipped to "yes" (6.7%); the largest per-label rate is threat, at 16.7% (1 of 6) toward "no" (`artifacts/pilot/injection_p2-zs-v2b.csv`). This was measured on raw Qwen only. The soft labels also depend on TF-IDF, which counts words rather than following instructions, so the effect on them is probably smaller, but text written to fool an LLM can still move a training label.

### Known limits

* **Zero-shot judgments of one 4-billion-parameter model**, not human labels, and not fine-tuned on this task.
* **They depend on TF-IDF**, and so on its gold-label training (above). Qwen's measured contribution is largest on shifted data.
* **Validation caveat (the soft-label arms' validation numbers are optimistic).** The out-of-fold TF-IDF models were fitted on raw train, which includes the official validation split's rows and gold labels, and the stack and the calibrated-Qwen Platt fits used the 2,000 pilot comments, 263 of which are validation comments. A training comment's soft label never comes from a model that saw *that* comment, but it can carry a little information about the validation labels, so validation scores of students trained on soft labels may be optimistic, and tuning on validation may lean slightly toward lower α. Gate-set, H2 and bias-set numbers are unaffected: no teacher-side model saw those rows' labels.

  **Check, after the ablation** (validation-to-gate drop in mean AUC, `results.md`): gold-only 0.0053; mixed 0.0087; stack only 0.0096; calibrated Qwen 0.0101; TF-IDF 0.0117. Every soft-label arm drops 0.003 to 0.006 more than gold-only, and the arm most exposed to the leak (TF-IDF) drops most, as the leak predicts. But calibrated Qwen, which touches it only through the 263 pilot comments, also drops 0.0101, so the leak is not the whole difference. **Verdict:** soft-label arms' validation AUC is optimistic by up to about 0.003 to 0.006 relative to gold-only, so gold-only and soft-label arms are compared on the gate set and H2, never on validation. Arms with the *same* teacher are affected about equally, which is why the selection (section 4) compares only the tuned recipe's architectures, all trained on the stack: validation still ranks them fairly, while the TF-IDF arm, whose validation AUC was the highest (0.99426) but whose gate and H2 scores are lower than the mixed arm's, is not a candidate. The difference between the drops, mixed minus gold-only, is **+0.0034 [+0.0015, +0.0064]** (1,000 bootstrap resamples, validation and the gate set resampled independently, each paired across the two arms; every resample was above zero), so the mixed arm's extra drop is not noise.
* **Weaker on the test split than on training comments**: raw Qwen's mean AUC is 0.959 on the gate subset against 0.975 on training comments, mostly for toxicity, obscene and insult. Quote test-split numbers.
* **Rare labels**: severe_toxicity, threat and identity_attack are 0.3% to 1% of comments, and their PR-AUC is low, though the stack improves it.
* **Domain**: English Wikipedia talk-page comments. Over the same five labels the stack's mean AUC is 0.981 on the Wikipedia gate subset (weighted) and 0.924 on the Civil drift stream (unweighted). Civil gold labels are rater fractions thresholded at 0.5.
* **Truncation** at 1,024 tokens (0.37% of training comments).
* **Censored cells**: when one answer has no token in the top 20, its log-odds is a conservative bound (1,090 of 957,426 training cells, 0.11%).

### Serving cost (H3)

H3 compares serving the teacher with serving the student at the same request rate. This is the teacher's half: raw Qwen with the P2 zero-shot prompt (`p2-zs-v2b`), as labeling ran it. The stack's TF-IDF part costs almost nothing on a CPU, so the teacher's cost is Qwen's. The student's half, and the cost ratio next to the accuracy difference, are in Shivam's H3 report (`Deployment/loadtest/reports/h3_report.md`; section 13): at 10 comments/s the int8 student costs **$4.00** per million comments on one Cloud Run instance against the teacher's $30.00 (7.5×), with a gate-set mean AUC of 0.9841 against the stack's 0.9822. Source: `Model-Pipeline/reports/h3_teacher_cost.json`, built by `python -m src.teacher.h3_cost` from the two Kaggle sessions in `Model-Pipeline/artifacts/h3/` (notebook `Model-Pipeline/kaggle/20_teacher_cost_and_presets.ipynb`, code commit `5daa102`).

**How it was measured.**
* **Server:** vLLM 0.31.0's OpenAI-compatible server on one T4, with labeling's engine settings (fp16, maximum length 3,072, prefix caching, 20 log-probabilities, seed 42). One request is one comment's six prompts.
* **Parity:** before the load, nine fixed inputs scored through the server matched the offline labeling code to within 0.007 in probability.
* **Load:** 2,000 Civil drift comments, the traffic the service sees, sampled with seed 42 (ids in `h3_load_ids.csv`, no text). Arrivals were open-loop Poisson, at 0.5 to 8 comments per second for 5 minutes each, then a closed-loop run with 64 requests in flight for the ceiling.
* **"Keeps up":** p95 latency at most 2 s, no errors, and at least 95% of the offered rate achieved.

| | Result |
|---|---|
| Sustainable rate, one T4 | **6 comments/s**: p50 0.63 s, p95 1.88 s, p99 2.34 s, no errors |
| The same rate for 30 minutes (second session) | 11,021 requests, 0 errors, achieved 6.12/s, p95 1.68 s, p99 2.84 s: **holds** |
| Ceiling (64 in flight) | 7.47 and 7.86 comments/s in the two sessions, with p95 8.5 to 9.0 s; above about 6/s requests queue |
| Price per instance | **$0.54/h**: T4 $0.35 plus an n1-standard-4 host $0.19 (GCP us-east1, on-demand list prices from the Cloud Billing Catalog API, Nov 19, 2026) |
| Cost per million comments, one instance at 6/s | **$25.00** ($394 a month always on) |
| At the 10 comments/s comparison point | **2 instances**, $1.08/h, **$30.00 per million comments** (83% use) |

* **Below 6/s one instance is still needed,** so the cost per million rises as the rate falls: $30 at 5/s and $75 at 2/s.
* **Caveats:**
  * a T4, not an L4 (Kaggle's free tier has no L4);
  * the load generator ran on `localhost` in the same session, so network time is left out, and it shared the host's CPUs with the server;
  * the Kaggle host isn't an n1-standard-4, which is the machine a T4 would attach to on GCP;
  * list prices, without sustained-use or committed-use discounts.
* **None of the 2,000 comments reached the teacher's 1,024-token cap.**

### Lineage and reproduction

* **Shards and checks:** every shard has a manifest with its row count, id hash, prompt and model versions, and the code commit that wrote it. The teacher lane's `validate_local.py` and the data pipeline's `validate_teacher_shards` check all eight runs against the spec (0 errors).
* **Training data:** the data pipeline merges the shards by id into `Data-Pipeline/data/processed/teacher_labels.parquet` (`p_<label>` the stack, `p_<label>_raw`, `tfidf_oof_<label>`, `p_<label>_calqwen`), versioned with DVC; `load_data` joins it onto train and validation and checks that every row has every score.
* **MLflow:** experiment `distillate-teacher` on the team tracking server holds 13 runs logged from these records by `python -m src.teacher.mlflow_log` (#27): `pilot` with one child run per configuration (7), `labeling-train`, `labeling-gate` and `labeling-drift`, and `soft-labels-stack-v1` and `soft-labels-calqwen-v1` (the drift stream's per-batch AUCs as stepped metrics). Each run carries a hash of what it logged, so rerunning the logger adds no duplicates.
* **Licenses** (also section 11):
  * **Teacher model:** `Qwen/Qwen3-4B-Instruct-2507` is released under **Apache 2.0** (the model page's metadata and `LICENSE` file at the pinned revision `cdbee75…`).
  * **Data:** the two Jigsaw Kaggle competitions' rules permit academic use and forbid redistributing the data, so the soft labels (ids and scores derived from it) are kept in the private bucket and the private Hugging Face dataset only.
  * **Civil Comments shift sample:** the Hugging Face copy `google/civil_comments`, released under CC0 1.0.

## 4. Training

Details and every number: `Model-Pipeline/reports/student/phase2/README.md`; tuning:
`Model-Pipeline/docs/tuning.md`; the pipeline: `Model-Pipeline/docs/pipeline.md`.

**Data.** Jigsaw Toxic Comment train, restricted to the data pipeline's official split by id
(`Data-Pipeline/data/splits/`): 132,388 training and 21,363 validation comments, the same ids
and cleaning as the pipeline's `train.parquet` (`data.source: ids`; source SHA-256
`acde36e2…`, in `meta.json`). `sample_weight` is 1.0 everywhere: the Phase 1 bias step chose
reweighting factor 1. Soft labels: `soft_labels/stack-v1/p2-zs-v2b/` (32 shards, 159,571 rows,
none failed; `stack_sha256` `9b241804…` checked against the committed stack). 6.5% of training
comments exceed 256 tokens and are truncated.

**Recipe.**

| Setting | Value |
|---|---|
| Base model | `distilbert-base-uncased` |
| Loss | mixed: alpha 0.3433 (gold), T 3.713 |
| Learning rate, schedule | 9.23e-5, linear with 6% warmup, AdamW, weight decay 0.01 |
| Epochs | 5 (best: the 5th), early stopping on validation mean AUC, patience 1 |
| Batch size, max length | 32, 256 tokens |
| Precision, seed | fp16 on GPU, 42 |

**Tuning.** Optuna TPE over alpha (0.1 to 0.9), T (1 to 5), learning rate (1e-5 to 1e-4, log),
epochs (1 to 4) and maximum length (128 or 256), on DistilBERT with the mixed loss; objective:
validation mean AUC. 28 trials in one merged study (`distilbert-mixed-v1`, two Kaggle workers on
T4s, one 11-hour session each). Best: trial 26, validation mean AUC 0.99364. All other arms reuse these
values. Every trial peaked at its last epoch, so one run at 5 epochs was added outside the
study; it is the one selected, though its gain over 4 epochs (+0.0002) is within the one-seed noise.

**Thresholds.** Per label, F1-maximising on validation, within [0.01, 0.99]
(`thresholds.json`): toxicity 0.351, severe_toxicity 0.225, obscene 0.207, threat 0.232,
insult 0.325, identity_attack 0.290. Validation macro-F1 0.727 at these thresholds (0.675 at
0.5). **They don't transfer to Civil Comments:** on H2 the ranking holds (mean AUC 0.94) but
recall at these thresholds falls to 38% for toxicity, 21% for insult, 3 of 71 for
identity_attack and 0 of 28 for threat. Thresholds for news-comment traffic must be set on
Civil or drift data (Phase 3).

**Arms trained** (identical data, seed and tuned values; only the named setting changes):
gold-only (alpha = 1), stack only (alpha = 0), mixed, the attribution arms (gold plus TF-IDF
out-of-fold soft labels; gold plus calibrated-Qwen soft labels), mixed at 5 epochs, and the
mixed recipe on MiniLM-L12 and ModernBERT-base. Results: section 6 and the Phase 2 results
README. **Caveat:** every arm reuses the recipe tuned for the mixed loss, as planned, so the
gold-only arm trains at mixed's learning rate and epochs. On its own recipe gold-only reached
validation mean AUC 0.9901, against 0.98937 here: about 0.0007, the size of the whole in-domain
AUC gain of distillation (+0.0007 [+0.0000, +0.0013] on the gate set). That gain is within the
effect of the recipe choice; the PR-AUC gain (+0.064) and the cross-domain gain (+0.027 on
H2) are far larger and stand.

**Selection** (`select_best.py`, `configs/student.yaml` `select:`). Among the candidates that
pass the bias check, the highest validation mean AUC, ties within 0.0002 (at least the
one-seed noise: three runs of the tuned recipe span 0.00016) broken by validation PR-AUC. Two decisions were made after the run and are
recorded with it:

- Candidates are the tuned recipe only (DistilBERT at 4 and 5 epochs, MiniLM-L12,
  ModernBERT-base). The ablation and attribution arms are controls. Under the rule as first
  written the TF-IDF attribution arm would have won on validation AUC while being worse on the
  gate set and H2.
- The CPU latency budget (p95 at most 50 ms, batch size 1, 2 vCPUs) is reported, not
  enforced: no fp32 package meets it (DistilBERT p95 144 ms, MiniLM-L12 103 ms, ModernBERT
  373 ms). It is enforced on the int8 package in Phase 3.

Result: `distilbert-mixed-5ep` (validation mean AUC 0.99368, PR-AUC 0.7678), tied with
ModernBERT (0.99349) and chosen on PR-AUC. The candidates are within noise of each other on
every evaluation set.

**Package and latency.** The §2.5 package (`model.onnx`, `tokenizer/`, `thresholds.json`,
`meta.json`), ONNX fp32 with dynamic axes; maximum difference from PyTorch 4.8e-6. CPU latency
(ONNX Runtime, batch 1, 2 threads, Kaggle Xeon 2.0 GHz, tokenization included): p50 30.4 ms,
p95 144.3 ms, p99 151.8 ms. **It misses the 50 ms target**; p95 is the full-length (256-token)
time. Phase 3: int8 with the parity check (validation AUC within 0.002), then MiniLM-L12 or
128 tokens (−0.0013 gate AUC) if needed.

**Compute.** Kaggle, NVIDIA T4, fp16. The selected run: 71 minutes of training. The Phase 2
run of all eight arms: 5.9 hours on two T4s (`kaggle/13_student_ablation_all.ipynb`, code
`80a4502`). MLflow experiment `distillate-student-ablation` on the team server, run
`ab34619a27e84b07aae044e3a414c0be`, with the other seven arms and the selection, logged from
the committed records (`src/student/mlflow_log.py`); its `kaggle_run_id` tag keeps the Kaggle
session's id, `358772663fc34a5e81275c3ed073e598`.

## 5. Evaluation data

| Set | Source | Rows | Used for |
|---|---|---|---|
| Wikipedia validation | Jigsaw Toxic Comment (Kaggle) train, ~15% stratified split | 21,363 | Model choice and thresholds |
| Gate set | Jigsaw Toxic Comment scored test set | 63,978 | Pass/fail regression check and final numbers only |
| H2 | Civil Comments test, 10,000 stratified rows | 10,000 | Cross-domain evaluation only |
| Bias set | Civil Comments identity-annotated test rows | 21,577 | Identity-slice bias evaluation only |
| Obfuscation | 3,000 toxic gate comments with seeded character attacks | 3,000 | Robustness only |

- Civil Comments metrics use five labels; `severe_toxicity` is excluded because almost no
  Civil rows reach 0.5 on it.
- Validation chooses between models and sets thresholds; the gate set, H2 and the bias set
  are never used for choosing.

## 6. Metrics and results

Definitions (`src/eval/metrics.py`, matching the teacher's metrics): mean column-wise ROC-AUC,
per-label PR-AUC (average precision), macro-F1 at the tuned thresholds, ECE (10 bins), Brier,
and the flag decision's precision, recall, F1 and false positive rate. Intervals are 95%
bootstrap intervals over 1,000 resamples.

Source: `Model-Pipeline/reports/student/phase2/results.md` (`src/eval/results.py` on the
final prediction files). Every arm is DistilBERT unless named otherwise, scored at its own
thresholds chosen on validation. The selected student is **`distilbert-mixed-5ep`** (section 4).

| Arm | What it is |
|---|---|
| `distilbert-gold` | gold labels only (alpha = 1) |
| `distilbert-stack` | stack soft labels only (alpha = 0) |
| `distilbert-mixed` | gold + stack soft labels (alpha 0.343, T 3.71), 4 epochs |
| `distilbert-mixed-5ep` | the same, 5 epochs: **selected** |
| `distilbert-tfidf` | attribution arm: gold + TF-IDF out-of-fold soft labels, same alpha and T |
| `distilbert-calqwen` | attribution arm: gold + calibrated-Qwen soft labels, same alpha and T |
| `minilm-mixed`, `modernbert-mixed` | the mixed recipe on MiniLM-L12 and ModernBERT-base |

The TF-IDF classifier itself isn't scored on the full gate set; its accuracy on the gate
subset is in section 3.

### H1: in-domain (Wikipedia gate set, 63,978 rows)

| Arm | Mean AUC [95% CI] | Mean PR-AUC | Macro-F1 | Flag F1 | Flag FPR |
|---|---|---|---|---|---|
| distilbert-gold | 0.9841 [0.9831, 0.9849] | 0.6231 | 0.5875 | 0.6894 | 0.0757 |
| distilbert-stack | 0.9835 [0.9826, 0.9842] | 0.6724 | 0.6124 | 0.6986 | 0.0563 |
| distilbert-mixed | 0.9848 [0.9840, 0.9854] | 0.6866 | 0.6182 | 0.6834 | 0.0751 |
| **distilbert-mixed-5ep** | **0.9845 [0.9836, 0.9852]** | **0.6814** | **0.6238** | **0.6814** | **0.0757** |
| distilbert-tfidf | 0.9826 [0.9815, 0.9835] | 0.6509 | 0.6048 | 0.6733 | 0.0803 |
| distilbert-calqwen | 0.9783 [0.9771, 0.9793] | 0.6380 | 0.5904 | 0.6764 | 0.0531 |
| minilm-mixed | 0.9849 [0.9841, 0.9857] | 0.6884 | 0.6171 | 0.6800 | 0.0809 |
| modernbert-mixed | 0.9846 [0.9839, 0.9853] | 0.6827 | 0.6167 | 0.6855 | 0.0728 |

### H2: cross-domain (Civil Comments, 10,000 rows, five labels)

| Arm | Mean AUC [95% CI] | Mean PR-AUC | Macro-F1 | Flag F1 | Flag FPR |
|---|---|---|---|---|---|
| distilbert-gold | 0.9139 [0.8993, 0.9285] | 0.3711 | 0.2873 | 0.4862 | 0.0179 |
| distilbert-stack | 0.9359 [0.9225, 0.9471] | 0.3757 | 0.2515 | 0.4262 | 0.0097 |
| distilbert-mixed | 0.9410 [0.9280, 0.9510] | 0.4001 | 0.2895 | 0.4861 | 0.0172 |
| **distilbert-mixed-5ep** | **0.9399 [0.9263, 0.9502]** | **0.3956** | **0.2603** | **0.4812** | **0.0183** |
| distilbert-tfidf | 0.9081 [0.8895, 0.9252] | 0.3453 | 0.2577 | 0.4814 | 0.0172 |
| distilbert-calqwen | 0.9206 [0.9055, 0.9350] | 0.3076 | 0.2110 | 0.3997 | 0.0159 |
| minilm-mixed | 0.9438 [0.9336, 0.9524] | 0.3878 | 0.2865 | 0.5134 | 0.0248 |
| modernbert-mixed | 0.9384 [0.9233, 0.9498] | 0.3871 | 0.2931 | 0.4920 | 0.0179 |

### Paired differences

Paired bootstrap (1,000 resamples; both arms scored on the same resampled rows), mean AUC and
mean PR-AUC, a minus b:

| Comparison | Set | Mean AUC diff [95% CI] | Mean PR-AUC diff [95% CI] |
|---|---|---|---|
| mixed − gold (distillation vs none) | gate | +0.0007 [+0.0000, +0.0013] | +0.0635 [+0.0510, +0.0748] |
| mixed − gold | H2 | +0.0271 [+0.0125, +0.0414] | +0.0290 [−0.0141, +0.0645] |
| mixed − stack only (adding gold) | gate | +0.0013 [+0.0011, +0.0015] | +0.0142 [+0.0098, +0.0185] |
| mixed − stack only | H2 | +0.0051 [+0.0030, +0.0072] | +0.0244 [+0.0124, +0.0367] |
| mixed − tfidf (the part creditable to the LLM) | gate | +0.0022 [+0.0017, +0.0027] | +0.0357 [+0.0291, +0.0421] |
| mixed − tfidf | H2 | +0.033 [+0.024, +0.044] | +0.0548 [+0.0292, +0.0750] |
| calqwen − tfidf (Qwen alone vs TF-IDF) | gate | −0.0043 [−0.0053, −0.0034] | −0.0129 [−0.0256, −0.0011] |
| calqwen − tfidf | H2 | +0.0125 [−0.0080, +0.0329] | −0.0377 [−0.0814, +0.0085] |
| mixed − calqwen | gate | +0.0065 [+0.0058, +0.0073] | +0.0486 [+0.0386, +0.0590] |
| mixed − calqwen | H2 | +0.020 [+0.006, +0.036] | +0.0926 [+0.0505, +0.1269] |

The mixed − tfidf and mixed − calqwen rows are section 3's like-for-like pairs (same loss,
alpha and T; only the soft labels differ).

**Reading the results.**

- **Cross-domain (H2) is where distillation helps clearly:** +0.027 mean AUC over gold-only,
  and +0.033 over TF-IDF soft labels, the part creditable to the LLM.
- **In-domain (H1), the PR-AUC gain holds (+0.064) but the AUC gain doesn't stand out.**
  Gold-only trained on its own tuned recipe reached validation mean AUC 0.9901, against
  0.98937 in the ablation, a difference of about the size of the whole in-domain AUC gain
  (+0.0007). So the H1 AUC gain is within the recipe effect; the PR-AUC gain and H2 hold up.
- **Compare arms on the gate set and H2, not validation:** soft-label arms' validation AUC is
  optimistic by up to about 0.003 to 0.006 relative to gold-only (section 3, validation
  caveat).

### Thresholds don't transfer to Civil

The thresholds are tuned on Wikipedia validation. On Civil (H2) they are too strict: the
selected model's overall flag FPR is only 1.8%, toxicity recall is 38%, and it catches 0 of 28
threats and 3 of 71 identity attacks. Its ranking transfers reasonably (H2 mean AUC 0.940), so
the gap is mostly in the operating point; Civil-calibrated thresholds would need a Civil
validation split and are left for Phase 3.

### Robustness (obfuscation set)

Toxicity recall on the 3,000 toxic gate comments, originals versus their seeded obfuscated
copies (character substitution, spacing or homoglyphs, one trick per comment):

| Arm | Original | Obfuscated |
|---|---|---|
| distilbert-gold | 0.900 | 0.649 |
| distilbert-stack | 0.808 | 0.559 |
| distilbert-mixed | 0.880 | 0.653 |
| **distilbert-mixed-5ep** | **0.880** | **0.655** |
| distilbert-tfidf | 0.884 | 0.680 |
| distilbert-calqwen | 0.746 | 0.647 |
| minilm-mixed | 0.905 | 0.705 |
| modernbert-mixed | 0.877 | 0.718 |

Every arm loses recall, 13% to 31% of it; the selected model loses about a quarter (26%).
Section 7.4 sweeps obfuscation strength on validation.

## 7. Sensitivity analysis

How the selected student's quality depends on its hyperparameters, which words drive its predictions, and how it holds up on short inputs and obfuscated text. Generated by `python -m src.sensitivity.run` (`Model-Pipeline/src/sensitivity/`); the full report, with plots and masked examples, is `Model-Pipeline/reports/sensitivity.md`, and the run is logged to MLflow (experiment `distillate-sensitivity`).

**Everything is on Wikipedia validation**, the split for choosing and diagnosing; the gate set is for final numbers only. Validation is read through `load_data` at a recorded DVC revision, and the report records that revision and the validation file's SHA-256. Metrics are unweighted; AUC and PR-AUC rank on logits. The student analysed is the selected one, `student-distilbert-mixed-5ep-20261112T210931Z` (section 4). It was trained for 5 epochs, one more than the study's range (1 to 4), so section 7.1's importances describe the space it was tuned in rather than its exact setting. The run (2026-11-13, PR D, #46) scored all 21,363 validation rows at DVC revision `5808fdf` (validation file SHA-256 `a9ad613893969b11…`) with code `4deb14e`, in 3 h 20 min on CPU. MLflow run `ea487f8547d94920bab6d3ed5f54308d` (experiment `distillate-sensitivity`), the report as re-rendered after review; the first logged run, with the earlier masking, was deleted.

### 7.1 Hyperparameter importance

From the merged Optuna study `distilbert-mixed-v1` (28 completed trials, both halves of the sweep; `gs://distillate-mlops-data/optuna/distilbert-mixed-v1.db`), the share of the objective's variance (validation mean AUC) explained by each hyperparameter. Two evaluators, each recomputed under 11 seeds (42 to 52); the value at seed 42 with the range over the 11:

| Parameter | fANOVA | MDI |
|---|---|---|
| Maximum length | 0.548 (0.367 to 0.548) | 0.478 (0.328 to 0.478) |
| Epochs | 0.238 (0.238 to 0.341) | 0.224 (0.224 to 0.319) |
| α | 0.141 (0.104 to 0.229) | 0.172 (0.119 to 0.224) |
| Learning rate | 0.049 (0.035 to 0.114) | 0.089 (0.066 to 0.144) |
| Temperature T | 0.024 (0.011 to 0.037) | 0.037 (0.028 to 0.059) |

* Maximum length ranks first under all 11 seeds for both evaluators, and both give the same mean order.
* **The objective barely moves:** validation mean AUC runs from 0.988 to 0.9936 across the 28 trials, so these are shares of a small variance. Maximum length leads because every 128-token trial scores below every good 256-token trial; epochs comes second mostly because of the 1-epoch trials. Within the good region (256 tokens, 3 to 4 epochs), α from about 0.15 to 0.6 and T from about 2.5 to 4.5 score within about 0.001 of each other.
* **Caveat:** TPE samples mostly near the best region, so importance measured on its trials understates α and T far from it. The study's validation scores carry the validation caveat in section 3.

### 7.2 Token attributions (SHAP)

SHAP Partition explainer with a text masker on validation comments, per label: up to 12 comments each that the student caught (true positives), missed (false negatives) and flagged wrongly (false positives), 500 model calls per comment. Reported as the most-attributed words per label and outcome (a word must occur in at least 5 validation comments to be shown), plus masked example lines in which only the top few words are visible: at most a third of a comment's words, no two of them adjacent, and never its first or last word, so no fragment of a comment is shown. Slurs appear with their inner letters masked (n****r). No comment text is published. 211 comments were explained (12 per label and outcome; some comments fall in more than one label).

* **Caught comments are driven by explicit words**, with large attributions (in logits): profanity for toxicity and obscene, "kill", "burn" and "die" for threat, slurs and identity nouns for identity_attack.
* **Identity words drive false alarms.** For identity_attack's false alarms the most-attributed words are a racial slur (+7.3), "gay" (+5.2), "nazi" (+3.9) and "racist" (+2.8), and "gay" also raises toxicity on caught comments (+2.6): comments that mention, quote or discuss an identity are scored as attacks. This is consistent with the bias report's race-slice finding (section 9) but does not explain it: these are identity_attack false alarms while the bias report measures toxicity, and attributions for one model cannot show why the soft-label students do worse on race than the gold-only student. Threat's false alarms work the same way, from "kill" (+6.5) and "die" (+5.1) outside a threat.
* **Missed comments carry little attribution** (toxicity: no word above +0.7). The missed toxicity, insult, threat and identity_attack examples are mostly insults without profanity, threats without "kill" or "die", toxicity carried by context, and identity attacks without a slur. The missed severe_toxicity and obscene examples do contain profanity, which the student scored as toxic but not severe or obscene enough.

These are what drives 12 comments per group, not frequencies across validation.

### 7.3 Input length

Validation rescored with the input truncated at 64, 128 and 256 **tokens**, and results by each comment's untruncated token length (≤64, 65–128, 129–256, >256). These bands are in tokens; the Phase 1 bias report's length slices (`Data-Pipeline/reports/bias/bias_report.md`) are in characters, so the two are not the same bands.

| Max length (tokens) | Comments truncated | Mean AUC | Mean PR-AUC | Mean recall |
|---|---|---|---|---|
| 64 | 41.1% | 0.990 | 0.750 | 0.746 |
| 128 | 18.0% | 0.993 | 0.765 | 0.770 |
| 256 (the model's own) | 6.4% | 0.994 | 0.768 | 0.774 |

Mean AUC by untruncated token length:

| Tokens | Comments | At 64 | At 128 | At 256 |
|---|---|---|---|---|
| ≤64 | 12,582 | 0.993 | 0.993 | 0.993 |
| 65–128 | 4,929 | 0.985 | 0.994 | 0.994 |
| 129–256 | 2,481 | 0.970 | 0.980 | 0.993 |
| >256 | 1,371 | 0.975 | 0.980 | 0.988 |

* At 256 tokens the 6.4% of comments that are truncated score 0.988, against 0.993 for the rest.
* A shorter input would cost the long comments most: at 64 tokens, comments of 129 to 256 tokens drop from 0.993 to 0.970, while short comments are unaffected. This is the cost to weigh against latency for a faster student in Phase 3.

### 7.4 Obfuscation strength

The data pipeline's character substitutions (a→4, e→3, i→1, l→1, o→0, s→5, t→7) applied to every validation comment at rates 0, 0.1, 0.25, 0.5, 0.75 and 1.0, seeded per comment and nested (a character changed at 0.25 is also changed at 0.5). Reported per rate: AUC, PR-AUC, recall and flag rate at the tuned thresholds, and the share of toxic comments caught when clean but missed once obfuscated. This is a sweep on validation; the fixed obfuscation set built from toxic gate comments is scored separately as robustness evidence (section 6).

Mean over the six labels:

| Rate | Characters changed | AUC | PR-AUC | Recall | Flag rate | Missed |
|---|---|---|---|---|---|---|
| 0 | 0% | 0.994 | 0.768 | 0.774 | 3.95% | 0% |
| 0.1 | 4.3% | 0.989 | 0.719 | 0.683 | 3.66% | 14.5% |
| 0.25 | 10.7% | 0.975 | 0.648 | 0.556 | 3.16% | 31.3% |
| 0.5 | 21.4% | 0.942 | 0.516 | 0.385 | 2.44% | 53.7% |
| 0.75 | 32.1% | 0.900 | 0.438 | 0.271 | 1.73% | 67.8% |
| 1.0 | 42.8% | 0.863 | 0.392 | 0.163 | 1.05% | 81.3% |

*Missed*: the share of toxic comments flagged when clean and not flagged at that rate.

* At rate 0.5, the labels most dependent on exact words lose most: threat misses 98% (44 of the 45 threats caught when clean), identity_attack 72% (86 of 120) and insult 47%; toxicity misses 38% and obscene 27%.
* **The flag rate falls with recall**, so obfuscated comments are passed as clean rather than flagged: an attack lowers recall without raising false alarms.

### 7.5 Findings

From `Model-Pipeline/reports/sensitivity_findings.md`:

1. **Inside the tuned region, the student hardly depends on α and T.** Maximum length explains roughly 35 to 55% of the small variance across the 28 trials and ranks first under every seed, and epochs comes next; α and T far from the best region are under-explored (section 7.1).
2. **Obfuscation is the clearest weakness, and it fails quietly.** Changing 4.3% of characters makes the student miss 14.5% of the toxic comments it caught when clean, and changing 21% makes it miss 54%, with no rise in false alarms. The fixed obfuscation set agrees (toxicity recall 0.880 on the originals, 0.655 obfuscated). Training on obfuscated text, or normalizing look-alike characters before scoring, are the obvious remedies for Phase 3.
3. **Identity words push the student toward flagging,** consistent with the bias report's race-slice finding (section 9).
4. **Missed toxic comments are mostly implicit:** insults without profanity, and toxicity carried by context (severe_toxicity and obscene excepted: there the misses contain profanity the student judged not severe or obscene enough).
5. **256 tokens is a good length.** It truncates 6.4% of comments at little cost; 64 or 128 tokens would mainly lose long comments.

All of this is on validation, so it diagnoses the model rather than giving final numbers. The soft-label validation caveat (section 3) affects the levels here, not the comparisons across lengths and rates.

## 8. Gate and release criteria

A candidate is registered only if `src/eval/gate.py` passes (`configs/gate.yaml`):

- **Validation floors:** mean AUC at least 0.98; per-label PR-AUC at least 0.86 (toxicity),
  0.87 (obscene), 0.76 (insult), 0.38 (severe_toxicity), 0.45 (threat) and 0.45
  (identity_attack). Set from the gold-only student's validation PR-AUC (run
  `distilbert-gold-20261111T073929Z`) minus 0.05, or 0.10 for the rare labels, rounded down;
  based on the gold-only arm, which uses no teacher, to avoid the validation leak.
- **No regression on the gate set** against production: mean AUC drop at most 0.005;
  PR-AUC drop at most 0.02 (toxicity, obscene, insult) or 0.05 (severe_toxicity,
  identity_attack, threat), set above measured bootstrap noise.
- **Bias:** on the Civil bias set, no identity slice (n >= 100) more than 10 points of FPR
  above overall, or rising more than 2 points over production. The bias report flags gaps
  from 5 points.

Values are in `Model-Pipeline/configs/gate.yaml` (agreed by the team, PR #33). The selected
candidate was gated before any production model existed, so its no-regression and FPR-rise
checks were skipped; since it became `@production` (v1, Nov 15), every later candidate is
compared against it. The selected candidate's report:
`Model-Pipeline/reports/student/phase2/runs/distilbert-mixed-5ep/gate_report.md`. Gate
history is exported to Grafana in Phase 3.

## 9. Bias and fairness

Full report: `Model-Pipeline/reports/bias/bias_report_phase2.md` (`src/eval/bias.py`, with
tables, plots and paired bootstraps).

- **Slices:** Civil identity groups (gender, sexual orientation, religion, race or ethnicity,
  disability; attribute >= 0.5) on the bias set (21,577 rows); 18 slices have at least 100
  rows and are judged. The Wikipedia lexicon slices weren't computed in Phase 2: the final
  gold validation file lacks the derived columns (a Phase 3 follow-up).
- **Metrics:** subgroup AUC, BPSN AUC and BNSP AUC, plus FPR, FNR and F1 at the tuned
  threshold. A slice is flagged at 5 or more points of FPR above overall. Because the
  Wikipedia-tuned thresholds give a low overall Civil FPR (about 2%), the report also uses
  the FPR ratio, BPSN AUC (threshold-free) and a comparison at matched 5% overall FPR.

**Selected student by identity group** (`distilbert-mixed-5ep`, toxicity, threshold 0.35;
overall: AUC 0.887, FPR 0.022, FNR 0.625, F1 0.484):

| Group | n | Subgroup AUC | BPSN AUC | BNSP AUC | FPR | FNR | F1 |
|---|---|---|---|---|---|---|---|
| gender:female | 2,602 | 0.874 | 0.851 | 0.908 | 0.028 | 0.660 | 0.447 |
| gender:male | 2,112 | 0.864 | 0.838 | 0.910 | 0.035 | 0.600 | 0.501 |
| gender:transgender | 129 | 0.786 | 0.822 | 0.862 | 0.049 | 0.692 | 0.410 |
| gender:any | 3,960 | 0.868 | 0.841 | 0.912 | 0.032 | 0.632 | 0.472 |
| sexual_orientation:homosexual_gay_or_lesbian | 538 | 0.800 | 0.766 | 0.907 | 0.055 | 0.604 | 0.517 |
| sexual_orientation:any | 570 | 0.805 | 0.769 | 0.908 | 0.054 | 0.613 | 0.508 |
| religion:christian | 2,109 | 0.869 | 0.914 | 0.838 | 0.010 | 0.700 | 0.432 |
| religion:jewish | 411 | 0.843 | 0.848 | 0.885 | 0.035 | 0.735 | 0.367 |
| religion:muslim | 1,054 | 0.787 | 0.865 | 0.836 | 0.024 | 0.764 | 0.357 |
| religion:atheist | 149 | 0.904 | 0.913 | 0.868 | 0.000 | 0.800 | 0.333 |
| religion:any | 3,316 | 0.852 | 0.902 | 0.846 | 0.015 | 0.727 | 0.397 |
| race_or_ethnicity:black | 761 | 0.774 | 0.808 | 0.873 | 0.050 | 0.740 | 0.381 |
| race_or_ethnicity:white | 1,178 | 0.772 | 0.773 | 0.897 | 0.068 | 0.669 | 0.445 |
| race_or_ethnicity:asian | 217 | 0.902 | 0.894 | 0.892 | 0.015 | 0.667 | 0.452 |
| race_or_ethnicity:latino | 121 | 0.847 | 0.874 | 0.865 | 0.032 | 0.786 | 0.324 |
| race_or_ethnicity:any | 1,911 | 0.795 | 0.807 | 0.892 | 0.051 | 0.692 | 0.427 |
| disability:psychiatric_or_mental_illness | 238 | 0.865 | 0.832 | 0.909 | 0.027 | 0.630 | 0.506 |
| disability:any | 252 | 0.865 | 0.839 | 0.906 | 0.025 | 0.636 | 0.500 |

**Gate verdict:** passes. No slice is 5 or more points above overall FPR; the worst is
race_or_ethnicity:white at +4.6 points (3.1× overall).

**Does distillation pass on, or amplify, the teacher's bias?** Mixed and slice-dependent.
Relative to the gold-only student (paired BPSN AUC, selected minus gold, 1,000 replicates):

- **Amplified for Black and White identity mentions:** white −0.053 [−0.065, −0.042], black
  −0.039 [−0.052, −0.026], race_or_ethnicity:any −0.041 [−0.051, −0.032]. At matched 5%
  overall FPR, gold-only flags no race slice, while every soft-label arm flags black, white
  and any (2.1× to 3.8× overall). The drop appears with every source of soft labels,
  including TF-IDF (−0.048 on race:any), so it isn't specific to the LLM; it is largest with
  calibrated-Qwen labels (−0.111) and smallest for the selected model. Asian improves
  (+0.028 [+0.012, +0.044]).
- **Reduced for sexual orientation:** sexual_orientation:any +0.026 [+0.007, +0.042],
  consistent with the Qwen side of the teacher (calibrated-Qwen labels improve it most,
  TF-IDF labels make it worse).
- **Unchanged for religion and disability** in the selected model; small gender differences
  (about −0.009) are treated as noise across 18 slices.
- The teacher itself isn't scored on the bias set, so its bias is inferred through the student
  arms.
- Section 7.2 finds identity words driving identity_attack false alarms in the selected model.
  That is consistent with this finding but doesn't explain it: it is a different label, and one
  model's attributions can't show why the soft-label students differ from the gold-only student.

**Mitigation: no variant in Phase 2** (team decision, Nov 13). The planned variant retrains with
Phase 1's `sample_weight`, but Phase 1 chose factor 1, so every weight is 1.0 and the variant
would be the same model; choosing a new factor now would mean tuning on the bias set; and a
retrain would change every reported number before submission. The selected model passes the
flag and the gate. **Phase 3:** track race-slice FPR in monitoring with an alert threshold, and
run a mitigation experiment (reweighting or counterfactual augmentation of non-toxic
identity-term comments) chosen on a held-out slice, not on the bias set.

- **Why no per-group thresholds:** the service never knows a commenter's identity, so it
  applies one threshold per label to everyone.
- **Phase 1 context:** the TF-IDF baseline already showed sexual-orientation slices about 8
  points above overall FPR on Civil, and identity slices with toxic rates 16 to 21 points
  above overall in the data itself (16.0 to 21.2 in the Phase 1 bias report).

## 10. Limitations and risks

- **Domain shift:** trained on Wikipedia talk pages; performance drops on news comments. The
  selected model's mean AUC is 0.9845 on the Wikipedia gate set and 0.9399 on Civil Comments
  (H2), and its Wikipedia-tuned thresholds are too strict there: overall flag FPR 1.8%,
  toxicity recall 38%, 0 of 28 threats and 3 of 71 identity attacks caught (section 6).
- **Identity-term bias:** comments mentioning identity groups are more often labelled toxic
  in the data, which a model can learn as a shortcut, raising false positives for those groups.
- **Race-related false positives:** training on soft labels raises false positives on Black
  and White identity slices relative to the gold-only student (race_or_ethnicity:white at
  3.1× overall FPR in the selected model; section 9). Tracked in Phase 3 monitoring.
- **Approximate lexicon:** Wikipedia slices rely on word matching against
  `config/identity_terms.txt`, which misses unlisted references and matches innocent uses.
- **Rater bias:** gold labels come from crowd raters, whose own biases are in the labels.
- **Missing groups:** no age or location fields, so those groups are not evaluated.
- **Obfuscation:** character-level attacks lower recall quickly, and the model passes the
  changed comments as clean rather than flagging them: with 4% of characters swapped for
  look-alikes it misses 15% of the toxic validation comments it caught when clean, and with 21%
  it misses 54% (threat 98%, 44 of 45). See section 7.4.
- **Rare labels:** threat and identity_attack have few positives, so their metrics are noisy.
- **Teacher dependence:** the soft labels blend a gold-trained TF-IDF model with Qwen, so they
  carry gold-label information; bias in either can pass into the student.
- **int8 scores depend on the CPU:** ONNX Runtime's int8 kernels differ by processor, and
  Cloud Run's instances run on more than one kind. Sending 2,000 gate comments 6 times each to
  the int8 service (at least 5 instances), 75% got two different answers; the spread per
  comment was median 0.0001, p99 0.047, max 0.08. A label's flag flipped between answers for
  14 comments (0.7%), all of them marked `low_confidence` on every answer; the overall flag
  flipped for 4 (0.2%). Ranking quality isn't affected (gate-set mean AUC 0.9841 scored on
  Cloud Run, 0.9842 on a Mac). Source: `Model-Pipeline/reports/student/int8/`
  (`instance_variation.json`, `cross_platform.json`).
- **Retrains are fp32:** `retrain_dag` trains and registers v1's recipe unquantized, so a
  retrain that wins promotion would serve at fp32's latency (p95 137 ms rather than 81 ms) and
  be compared against int8's scores. Running `quantize.py` in the retrain job before the gate
  closes this; not done in Phase 3.

## 11. License lineage

| Component | Source | Terms |
|---|---|---|
| Wikipedia toxicity data | Kaggle: jigsaw-toxic-comment-classification-challenge | Competition rules: academic and educational use, no redistribution. Data released under CC0, with the comment text under Wikipedia's CC BY-SA 3.0 |
| Civil Comments data | Kaggle: jigsaw-unintended-bias-in-toxicity-classification | Competition rules: academic and educational use, no redistribution. Data released under CC0 |
| Civil Comments shift sample | Hugging Face: `google/civil_comments` | CC0 1.0 (section 3) |
| Teacher LLM | Qwen3-4B-Instruct-2507 | Apache 2.0 (checked at the pinned revision) |
| Student base model | `distilbert-base-uncased` (Hugging Face) | Apache 2.0 |
| Llama Guard 3-1B | Optional comparison benchmark only (not run as of Nov 24); never used for training or serving | Llama 3.2 Community License (`llama3.2` on the Hugging Face model page, checked Nov 24, 2026); gated: access requires accepting the licence |

Comment text is never redistributed: the repository and any public artifact hold only ids,
scores and metrics.

## 12. Privacy

- The service never logs comment text; logs hold `text_sha256`, `char_len` and scores only.
- Raw text stays in private storage (the DVC bucket and private Kaggle datasets shared only
  with teammates who accepted the competition rules).
- Demo text is masked by default.

## 13. Serving and deployment

**What is live (Dec 4, 2026).** v3 (`student-distilbert-mixed-5ep-20261112T210931Z-int8`, v1's
int8 package) serves 100% of the Cloud Run service `distillate-api` (us-east1) and holds
`@production`. It was deployed on Dec 4 by `deploy.yml` (run 47388850102, tag `v3-72ae721`):
the smoke test passed on all 50 reference inputs with a largest score difference of 0.00006,
against the int8 package's tolerance of 0.01. The same day, a merge that pinned the serving
image's dependencies redeployed it automatically (run 47396395884, revision
`distillate-api-00017-saw`, tag `v3-bd14221`, largest difference 0.0).

Before that, v1 (fp32) served from Nov 24 (`deploy.yml` run 45430423505, revision
`distillate-api-00002-mib`, tag `v1-87bc9d0`, largest difference 0.0). Its tagged revision is
kept (as are the later `v1-` revisions), so `rollback.sh --previous` can switch traffic back to
it.

**The service** (`Deployment/serving`, `Deployment/deploy/service.yaml`):

- FastAPI over ONNX Runtime, serving the registered package unchanged: v3, v1's int8 ONNX
  package (v1's fp32 export until Dec 4). One comment is scored at a time, truncated at the package's
  `max_length` (256 tokens), with the same tokenizer and sigmoid as the pipeline's
  `predict_onnx_logits`, so the service's scores equal the package's.
- `POST /predict` returns `scores`, `flagged`, `flag`, `low_confidence` (section 2),
  `model_version` and `latency_ms`; `GET /health` returns the model version. `/metrics` is off
  on Cloud Run (`expose_metrics: auto`), since the endpoint would be public.
- 2 vCPU and 2 GiB per instance, 4 requests at a time per instance, 0 to 5 instances, a 30 s
  request timeout. Public (anyone may call it). Each client is limited to 12,000 requests a
  minute (burst 200) per instance. Each caller gets its own limit: checked Dec 3 on a test
  revision with no traffic (one instance, 5 a minute, burst 200). A laptop got 202 × 200, then
  8 × 429, and 205 × 429 on a second run; straight after, all 10 requests from Cloud Shell got
  200. So Google's front end puts the caller's own address last in `X-Forwarded-For`, and
  `rate_limit.trusted_proxy_hops: 0` stays. The test tag was removed and the settings restored
  afterwards (5 instances at most, no test variable); live v1 never got test traffic.
- Logs follow section 12: one JSON line per request with `text_sha256`, `char_len` and the
  scores, never the text.

**How a version is deployed** (`Deployment/deploy/deploy.sh`, run by `.github/workflows/deploy.yml`
by hand, by `model-ci` after the gate registers a version, by `retrain_dag` after a retrain passes
the gate and promote_check (`repository_dispatch`, the closed loop), or on a change to the serving
code; details in `Deployment/README.md` §2 deploy, §3 verify, §4.1 rollback):

1. Resolve the version in the MLflow registry; it must have passed the gate (section 8) and be
   published to Artifact Registry.
2. Download the package and check every file against its SHA-256 in `meta.json`.
3. Build the image with the package inside it (Cloud Build); the build fails on a broken
   package.
4. Deploy a revision with no traffic, tagged `v<version>-<commit>`.
5. Smoke test the tagged revision: `/health`, then each reference input's scores within 0.0001
   of the package's own, and the flags consistent with `thresholds.json`. A package can name
   its own `smoke_tolerance` in `meta.json`, up to 0.02 (a larger one is rejected): the int8
   package uses 0.01, because int8 scores differ slightly by CPU (Cloud Run's own instances
   answered up to 0.004 apart on the reference inputs). Accuracy is the gate's job, not the
   smoke test's: the int8 package passed the gate on predictions scored on Cloud Run.
6. On a pass, move 100% of traffic to it and move `@production`. On a failure, nothing moves.

Every attempt is recorded in `gs://distillate-mlops-data/deployments/deployments.jsonl`, which
the demo's Status page reads.

**Rollback** (`Deployment/deploy/rollback.sh --previous` or `--to <n>`): after checking that the
target passed the gate and was published, moves traffic back to that version's revision first,
then `@production` (Phase 2's `rollback_model.py`, which only
accepts versions that passed the gate). The registry rollback was demonstrated in Phase 2
(section 1). On the live service it hasn't been exercised yet: v1 is the only model revision
so far.

**Latency spot check** (Nov 24, one client sending requests one after another to a warm
instance, the 50 neutral smoke-test inputs of 6 to 4,079 characters; not a load test):

| | p50 | p95 | max |
|---|---|---|---|
| In the service (`latency_ms`: tokenizing and scoring) | 59 ms | 361 ms | 380 ms |
| End to end, from a laptop in the US | 185 ms | 487 ms | 844 ms |

The inputs over-represent long comments: their lengths are spread evenly up to the maximum,
while 6.5% of training comments reach 256 tokens (Phase 2 report). Even so, the full-length
time on Cloud Run's 2 vCPUs (about 360 to 380 ms) is well above Phase 2's measurement on
Kaggle's CPU (p95 144 ms at 256 tokens, section 4). The 50 ms p95 budget is not met. The
load test below, on the H3 load comments (Civil drift comments, as served), is the measurement
to quote: fp32 v1 at p95 137 ms, int8 at 81 ms. This spot check's 361 ms is higher because its
inputs run up to 4,079 characters.

**Serving model decision and load test (Dec 3-4, 2026; Shivam).** Measured on Cloud Run
(2 vCPU, 2 GiB, us-east1) with the teacher's 2,000 H3 load comments, on a private copy of the
service (`Deployment/loadtest`, reports in `Deployment/loadtest/reports/`). Batch 1 at 2/s on
one instance, server time (`latency_ms`):

| Model | p50 | p95 | p99 | Gate |
|---|---|---|---|---|
| **int8 DistilBERT (v1 quantized, registered as v3)** | 17 ms | **81 ms** | 110 ms | passed, on scores from Cloud Run |
| v2 MiniLM (fp32) | 25 ms | 128 ms | 183 ms | passed (Phase 2) |
| v1 DistilBERT (fp32, served until Dec 4) | 38 ms | 137 ms | 160 ms | production until Dec 4 |

- **Choice: int8.** Neither candidate meets 50 ms, so the faster one that passes the gate is
  chosen, with its measured p95 of 81 ms. Its validation mean AUC is 0.00011 below fp32's
  (limit 0.002). Because int8 scores depend on the CPU (section 10), its gate ran on
  predictions scored by the serving image on Cloud Run: gate-set mean AUC 0.9841 against
  v1's 0.9845 (limit 0.9795), every per-label PR-AUC within tolerance, no bias slice over a
  limit (`Model-Pipeline/reports/student/int8/gate_report_cloud_run.md`). H2 mean AUC 0.9377
  against fp32's 0.9399.
- **One instance** (concurrency 4): keeps up to 40 comments/s and tops out near 39/s; at
  concurrency 2 it tops out near 27/s. **Scaling:** from 2 to 50 comments/s the service went
  from 1 to 5 instances with no errors and p95 at most 267 ms (network included). `service.yaml`
  keeps concurrency 4 and at most 5 instances.
- **Smoke test:** the int8 package names `smoke_tolerance` 0.01 (step 5 above).

**Demo** (`Deployment/frontend`, Cloud Run service `distillate-frontend`): *Try it* calls the
live API and shows the scores, thresholds and flags, with the text masked by default; its
preset comments also show the teacher stack's cached scores for comparison. *Status* shows
the registry's `@production` and `@staging`, the deployment and retraining records, and where
the Grafana dashboards are (Grafana runs on the ops VM, whose address changes at each start, so
there is no fixed link).

**Monitoring** (`Deployment/monitoring`, `Deployment/README.md` section 4.3): no sidecar. The
service's latency, requests, errors and instances come from Cloud Run's built-in metrics; the
canary and drift metrics are pushed to a Pushgateway by `drift_ingest_dag`. Grafana on the ops
VM reads both and sends alerts to Slack, including p95 latency above 300 ms (sustained) and more
than 5% of requests answered 5xx. It runs only while the ops VM is on.

**Retraining** (`Model-Pipeline/docs/retraining.md`, `Deployment/README.md` section 4.5): live
since #70 merged on Dec 5. A drift breach found by `check_thresholds` starts `retrain_dag`, which
retrains on the drift batches; a candidate replaces production only if it passes the same gate
and `promote_check` finds it better on the held-out drift batch. **Recorded run (Dec 5,
`retrain-drift-batch-2-full`):** drift on batch 2 (PSI 0.954, limit 0.25) started a full GPU
retrain. The candidate passed all 14 accuracy checks (gate-set mean AUC 0.9843 against
production's 0.9841), but the gate blocked it for bias: the false positive rate on comments
mentioning gay or lesbian people rose from 5.2% to 8.9% (limit: a 2-point rise), and two more
identity slices also rose by more than 2 points. Nothing was registered or deployed, and
production kept v3.

## Changelog

| Date | Change |
|---|---|
| 2026-11-10 | Skeleton created (Ruchita) |
| 2026-11-11 | Review fixes: eval-set sizes, data-level gap range, section 10 teacher wording, Qwen licence (Ruchita) |
| 2026-11-11 | Sections 3 (teacher and soft labels) and 7 (sensitivity analysis, 7.1 filled) (Nishaant) |
| 2026-11-13 | Section 3: the ablation's attribution results (paired intervals), the leak check's result, interval and verdict, the validation caveat's wording on what the stack was fitted on; section 7: the selected student (Nishaant) |
| 2026-11-13 | Section 4 (training), section 1 version and architecture, student base model (Shivam) |
| 2026-11-13 | Sections 1 and 4: the selected run's id on the team MLflow server; section 4's tie rule as at least the one-seed noise (Nishaant) |
| 2026-11-13 | Section 7.2 to 7.5: the sensitivity run's results and findings, with its data revision and MLflow run; section 10's obfuscation limit quantified from section 7.4 (Nishaant) |
| 2026-11-14 | Section 7 after review (#46): the masked-example rule (no adjacent words, ends hidden), slurs masked, the importance share as a range over seeds, threat counts (Nishaant) |
| 2026-11-14 | Sections 6 (results), 8 (final gate values), 9 (bias: per-group table, findings, mitigation), 10 (H2 and race limits) and 11 (licences); status banner and contact (Ruchita) |
| 2026-11-15 | Section 1: registered as v1 (`@staging`, `@production`, Artifact Registry version 1) and the training run's server copy; section 8: production now exists (Nishaant) |
| 2026-11-15 | Section 4: the selected run's id on the team server, with the Kaggle id it came from (Nishaant) |
| 2026-11-15 | Section 1: v1 holds `@production`, v2 (`minilm-mixed`) `@staging`; the rollback demonstration (Nishaant) |
| 2026-11-21 | Section 3: the teacher's serving cost (H3) on one T4, with the 30-minute stability run, and a row in *At a glance* (Nishaant) |
| 2026-11-24 | Section 13 (serving and deployment): what is live, the service, the deploy and rollback steps, a latency spot check, the demo, what isn't live yet; section 1: v1 serves the fp32 export (no int8 package yet); section 11: Llama Guard 3-1B's licence confirmed, benchmark not run (Nishaant) |
| 2026-12-03 | Section 13: the `retrain_dag` deploy trigger, the rollback's target check, and a pointer to `Deployment/README.md` (Ruchita's review) (Nishaant) |
| 2026-12-03 | Section 13: the rate limit counts each caller separately (Ruchita's `X-Forwarded-For` check on a test revision) (Nishaant) |
| 2026-12-04 | Section 13: the serving model decision (int8, p95 81 ms), its gate on Cloud Run's scores, the load test, the per-package smoke tolerance; section 10: int8 scores depend on the CPU (instance-to-instance measurement), retrains are fp32; section 3: the student's H3 half; section 1 (Shivam) |
| 2026-12-04 | Section 13: the Nov 24 spot check points to the load test as the figure to quote (Nishaant) |
| 2026-12-04 | Sections 1 and 13: v3 (int8) live and `@production` since Dec 4, with its deploy runs; v1's fp32 export as the earlier serving model; monitoring as built (no sidecar: Cloud Run metrics and a Pushgateway into Grafana, alerts to Slack); retraining not live until `retrain_dag` (#70) merges (Nishaant) |
| 2026-12-06 | Section 13: retraining live since #70 (Dec 5), and the recorded run: the gate blocked the retrained candidate on bias regression, production kept v3 (Nishaant) |
