# Data card: Distillate datasets

Owner: Praniti Sunil Kale (data lane). Covers the data the student and its teacher are trained,
evaluated and monitored on: two public Jigsaw datasets, the subsets cut from them, and the
derived tables. Companion to the [model card](model_card.md).

| | Wikipedia Talk (Jigsaw Toxic Comment Classification) | Civil Comments (Jigsaw Unintended Bias) |
|---|---|---|
| Role | Training domain (train, val, gate) | Cross-domain evaluation (H2), bias slices, canary, drift stream |
| Source | Kaggle competition `jigsaw-toxic-comment-classification-challenge` | Kaggle competition `jigsaw-unintended-bias-in-toxicity-classification` |
| Raw rows | train 159,571; labelled test 63,978 | train 1,804,874; public test 97,320; private test 97,320 |
| Labels | Six binary labels | Fractional annotator scores, binarised at 0.5 |
| Licence | Comment text CC BY-SA 3.0 (Wikipedia); annotations CC0 | CC0 |

## 1. Purpose

Distillate distils a large language-model teacher (Qwen3-4B-Instruct-2507 with a calibrated
stack, `stack-v1`) into a small student (DistilBERT, six sigmoid outputs) for toxic-comment
moderation. The data has to support four things: training the student on soft and gold labels;
measuring it in-domain and out of domain; checking it for identity bias; and monitoring it in
production with a drift stream whose gold labels arrive late.

## 2. Sources and licences

**Wikipedia Talk.** Comments from English Wikipedia talk pages, labelled by crowd raters for the
2018 Jigsaw/Kaggle competition. The comment text is Wikipedia content under CC BY-SA 3.0; the
dataset and its labels are released under CC0. Test rows labelled `-1` by the competition (not
used for scoring) are dropped, leaving 63,978 labelled test rows.

**Civil Comments.** Comments from the Civil Comments platform (independent news sites,
2015–2017), released under CC0 for the 2019 Jigsaw Unintended Bias competition. Each comment has
fractional scores (the share of raters who chose a label) and, for a subset, identity
annotations (gender, religion, race or ethnicity, sexual orientation, disability).

Downloads use the Kaggle API (`acquire`); the raw files live under `data/kaggle/`, which is
git-ignored and not versioned, so anyone reproducing the pipeline downloads them under their
own Kaggle account and accepts the competition rules. The full 1.8M-row Civil train file is
cached outside DVC (`data/cache/`); only the subsets below are versioned.

## 3. Labels

Six labels everywhere: `toxicity`, `severe_toxicity`, `obscene`, `threat`, `insult`,
`identity_attack` (Wikipedia's `toxic` and `identity_hate` are renamed to match Civil).

- **Wikipedia:** binary as published.
- **Civil:** a label is positive when its fractional score is ≥ 0.5
  (`labels.civil_positive_threshold`). `sexual_explicit` has no Wikipedia counterpart and is
  dropped. `severe_toxicity` is left out of Civil evaluation: almost no Civil comments reach 0.5
  on it, so its AUC is unstable (the five Civil labels are used for H2, bias, canary and drift).
- **Soft labels (teacher):** `p_<label>` per training row from the `stack-v1` teacher
  (`data/processed/teacher_labels.parquet`, 159,571 rows × 28 columns; mean `p_toxicity` 0.096,
  in line with Wikipedia's toxic rate). Raw Qwen (`p_<label>_raw`), calibrated Qwen
  (`p_<label>_calqwen`) and the out-of-fold TF-IDF baseline (`tfidf_oof_<label>`) are kept for
  analysis. Every shard is validated against the training ids and a fingerprint of the stack and
  calibration (`validate_teacher_shards`) before the merge.

Labels are crowd judgements, not ground truth: raters disagree, and Civil's fractional scores
make that disagreement visible. A comment at 0.5 is as close to "unsure" as the data gets.

## 4. Processing

The `data_prep_dag` stages, in order (all values in `Data-Pipeline/config/pipeline.yaml`):

1. **Acquire:** Kaggle downloads; row counts checked against `datasets.*.expected_rows`.
2. **Validate:** schema and statistics (TFDV); missing text above 0.1% of a file fails the run,
   below it the rows are dropped and counted; label prevalence must stay within 1 point of the
   reference.
3. **Preprocess:** text normalised (Unicode, whitespace); derived columns `char_len`,
   `has_identity_term` (word-boundary match against `config/identity_terms.txt`) and
   `has_obfuscation` (non-alphabetic share of non-space characters ≥ 0.3; flags 1.9% of
   Wikipedia train). Comments over 5,000 characters are flagged, not removed.
4. **Dedupe:** MinHash LSH near-duplicate removal (3-word shingles, 128 permutations, Jaccard
   ≥ 0.9), so near-identical comments can't sit on both sides of a split.
5. **Split and subsets:** the splits in section 5, each written with an id manifest under
   `data/splits/` so it can be rebuilt and checked.
6. **Obfuscate:** the obfuscation set (section 5).
7. **Drift baseline:** bin edges, shares and a hashed vocabulary from Wikipedia train
   (`monitoring/drift_baseline.json`), never comment text.

Every stage writes a JSON summary to `reports/summaries/` (rows in, rows out, rows dropped and
why).

## 5. Splits and subsets

| Table (under `data/processed/`) | Rows | From | Used for |
|---|---|---|---|
| `wikipedia/train` | 132,388 | Wikipedia train | Student training (gold + teacher soft labels) |
| `wikipedia/val` | 21,363 | Wikipedia train (15%) | Early stopping, threshold tuning |
| `wikipedia/gate` | 63,978 | Wikipedia labelled test | H1 and the release gate |
| `wikipedia/canary_wikipedia` | 2,000 | Wikipedia train, held out | Canary replay against the live service |
| `obfuscation` | 3,000 | Toxic gate rows, disguised | Robustness (substitution, homoglyphs, spacing) |
| `civil/h2_eval` | 10,000 | Civil Comments | H2 cross-domain evaluation |
| `civil/canary_civil` | 4,000 | Civil Comments | Canary replay (five labels) |
| `civil/bias_eval` | 21,577 | Civil test rows with identity annotations | Bias slices |
| `civil/drift/batch_00`–`batch_19` | 20 × 2,000 | Civil Comments | The production drift stream |

The canary rows are removed from train before the train/val split; train and val together are
the 153,751 Wikipedia train rows left after the canary and cleaning. Civil rows used to choose the
teacher's prompt (`config/civil_teacher_shift_ids.txt`) are excluded from every Civil evaluation
table, so the teacher was never tuned on rows it is later measured on. The Civil subsets don't
overlap; `civil_drift_ids.csv` fixes which ids form each drift batch.

**The obfuscation set** takes 3,000 toxic gate comments and applies one of three tricks per
comment, seeded by its id: substitution (`idiot` → `1d10t`), Cyrillic homoglyphs, or spaced-out
letters. Labels are unchanged. The retrain adds 3,000 obfuscated copies of toxic training rows
the same way, and the drift demo's attack scenario uses the substitution trick.

## 6. The drift stream

Civil Comments are released to the live service one batch of 2,000 at a time
(`drift_ingest_dag`). Each batch's gold labels are treated as arriving one batch later
("delayed labels"), so batch k's predictions are evaluated when batch k+1 runs. Input drift
(PSI of comment length, out-of-vocabulary rate and non-alphabetic share) is measured against
the Wikipedia training baseline. On the clean stream, the largest PSI stays around 0.18 ("warn",
below the 0.25 alert): Civil differs from Wikipedia, but not enough to trigger a retrain by
itself. The stored predictions hold an id, a SHA-256 of the text and the scores, never the text.

## 7. Distribution and known shifts

- **Prevalence:** about 9.6% of Wikipedia train comments are toxic; Civil's toxic rate at the
  0.5 cut is lower, and its rare labels (`threat`, `identity_attack`) have very few positives
  per batch.
- **Domain:** Wikipedia talk pages are editor discussions, often long, with wiki markup and
  heated edit disputes; Civil comments are shorter news-site replies. Thresholds tuned on
  Wikipedia don't transfer to Civil (model card, section 6).
- **Identity terms:** toxic comments mention identity terms more often than non-toxic ones in
  both datasets, which is the data-level root of the identity false-positive gap the bias
  section measures (slices of at least 100 rows; a slice's toxic rate 15 points above the
  overall rate is reported).

## 8. Versioning and lineage

All processed tables, the split manifests and the drift baseline are versioned with DVC
(`Data-Pipeline/data/processed.dvc`, remote `gs://distillate-mlops-data/dvc`). `load_data`
records the data revision and hashes (`data_hash`, `train_data_hash`) in every training run, and
`fetch_data` reads the same files at the image's Git revision for CI and retraining, so a model
can be traced to the exact data it saw. Teacher shards live in the same bucket under
`teacher/` and `soft_labels/`, each tied to its prompt version and model fingerprint.

## 9. Privacy

Both datasets are public and were released for research, but the comments are real people's
words and can contain names, usernames and personal attacks. The pipeline doesn't try to
identify anyone, keeps raw downloads out of version control, never logs comment text in the
serving API, and stores only text hashes for drift predictions and metrics for the canary.

## 10. Limitations

- English only, from two Western online communities (2010s); performance on other languages,
  platforms or newer slang isn't measured.
- Crowd labels carry rater disagreement and rater bias; Civil's 0.5 cut turns uncertain comments
  into hard labels.
- Identity annotations cover only part of Civil, and only the identity groups its raters were
  asked about; other groups aren't measured.
- The obfuscation set and the drift attack are synthetic: they test known tricks, not every way
  people disguise abuse.
- The delayed-label stream replays historical data in order; real label delays and real drift
  can be slower, faster or uneven.

## Changelog

- 2026-12-03: first version (Praniti).
