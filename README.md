# Distillate: Distilled Real-Time Content Moderation

> **Content warning:** the datasets in this project contain slurs, threats, and hateful language. Examples in this repo and its dashboards are masked.

Distillate scores English comments for six kinds of toxicity (toxicity, severe toxicity, obscene,
threat, insult, identity attack) so a human moderator can review the flagged ones. A large
teacher, Qwen3-4B-Instruct combined with a TF-IDF model, labels the training data; a small
DistilBERT student learns from those labels plus the human ones, and a version compressed to
8-bit (int8) is what we serve: on a CPU, in about 81 ms at p95, for about $4 per million comments
against $30 for the teacher. Around the model is a full MLOps pipeline: versioned data, tracked
experiments, an automatic quality and bias gate, a model registry, CI/CD deploys to Cloud Run,
monitoring with drift detection, and drift-triggered retraining that deploys a new model only if
it passes the same gate.

**Course:** IE7374 Machine Learning Operations, Northeastern University (Prof. Ramin Mohammadi)

**Live:**

| | |
|---|---|
| Model API (Cloud Run) | https://distillate-api-x26zqukapq-ue.a.run.app (`GET /health`, `POST /predict`) |
| Demo app | https://distillate-frontend-x26zqukapq-ue.a.run.app (Try it, Status) |
| Model in production | v3: the selected DistilBERT student, quantized to int8 (live since Dec 4, 2026) |

```bash
curl -X POST https://distillate-api-x26zqukapq-ue.a.run.app/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "thanks for the helpful edit"}'
```

The response holds a score per label, the labels flagged at the tuned thresholds, an overall
`flag`, a `low_confidence` marker for scores near a threshold, the model version and the latency.
A flag means *send it to a human moderator*, never *remove it*.

---

## How it works

```mermaid
flowchart LR
  A[Kaggle datasets] --> B[data_prep_dag: clean, dedupe, validate, split, DVC]
  B --> C[Teacher on Kaggle GPUs: soft labels]
  C --> D[Student training, tracked in MLflow]
  D --> E{Gate}
  E -- pass --> R[MLflow registry and Artifact Registry]
  E -- fail --> X[Not registered]
  R --> P[deploy.yml: build, smoke test, traffic]
  P --> F[Cloud Run API]
  F --> J[Demo app]
  H[drift_ingest_dag: batches, drift, canary] --> F
  H --> T{check_thresholds}
  T -- breach --> I[retrain_dag: train, gate, promote_check]
  I --> R
  F --> M[Cloud Monitoring and Grafana: alerts to Slack]
  H --> M
```

| Component | What we built |
|---|---|
| Data | Wikipedia talk comments (training, validation, gate set) and Civil Comments (cross-domain test, bias set, drift stream); `data_prep_dag` in Airflow, versioned with DVC on GCS |
| Teacher | `stack-v1`: Qwen3-4B-Instruct-2507 zero-shot (pinned revision), combined per label with a TF-IDF model trained on the human labels; run on Kaggle T4s, 0 failed rows |
| Student | DistilBERT with six outputs, trained on a mix of human and teacher labels (tuned with Optuna), chosen from eight arms by a rule fixed in advance on validation only; served as its int8 ONNX package |
| Quality gate | Minimum scores on validation, no regression against the production model, and no identity group with too many false positives; a model is registered only if it passes |
| Registry | MLflow (`distillate-student`, aliases `@staging` and `@production`), packages in Artifact Registry; rollback moves an alias and switches traffic |
| Serving | FastAPI and ONNX Runtime on Cloud Run (CPU, 0 to 5 instances), deployed by `deploy.sh`: checksum check, a no-traffic revision, a smoke test, then traffic |
| CI/CD | GitHub Actions: model-ci trains a candidate on Vertex AI and gates it; `deploy.yml` deploys a registered version, a retrain's request, or a serving-code change |
| Monitoring | Cloud Run's metrics through Cloud Monitoring; canary and drift metrics through a Pushgateway into Prometheus; Grafana dashboards and alerts to Slack |
| Retraining | `check_thresholds` (input drift PSI at least 0.25, with a cooldown) starts `retrain_dag`, which retrains on the drift batches; a candidate replaces production only if it passes the gate and beats production on a held-out batch. The trigger and `retrain_dag` are both live (#70). Recorded run on Dec 5: drift on batch 2 started a full GPU retrain; the candidate passed all accuracy checks, but the gate blocked it for raising false positives on sexual-orientation mentions (8.9% against 5.2%), so production kept v3 ([Deployment README, 4.5](Deployment/README.md)) |
| Demo | Streamlit app on Cloud Run: Try it (masked text, verdict, per-label scores) and Status (registry, deployments, retraining) |

**Results** (details in the [model card](docs/model_card.md)):

| | |
|---|---|
| Gate set (Wikipedia), mean AUC | 0.9845 (fp32 student), 0.9841 (int8, served) |
| Civil Comments (a different site), mean AUC | 0.9399; distillation adds +0.027 over training on human labels alone |
| What the LLM adds | +0.033 AUC on Civil, stack labels against TF-IDF labels alone |
| Serving latency, Cloud Run | p95 81 ms (int8) against 137 ms (fp32): server time in the load test, one comment per request; about 180 ms end to end from a US laptop |
| Bias (paired BPSN AUC against training on human labels alone) | Soft labels raise false alarms on Black and White identity mentions (black −0.039, white −0.053) and lower them for sexual orientation (+0.026); the model passes the gate's bias check. Details: [bias report](Model-Pipeline/reports/bias/bias_report_phase2.md) |
| Serving cost at 10 comments/s | $4.00 per million comments (student) against $30.00 (teacher), 7.5× |

## Data

| Dataset | Kaggle competition | Role | Rows |
|---|---|---|---|
| Wikipedia toxicity | [`jigsaw-toxic-comment-classification-challenge`](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) | Training, validation, gate set | 159,571 train; 63,978 scored test |
| Civil Comments | [`jigsaw-unintended-bias-in-toxicity-classification`](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification) | Shifted-domain test, drift stream, bias evaluation | 1,804,874 train; 97,320 per test file |

The TFDS copies of both datasets began returning HTTP 403, so the pipeline downloads the
original Kaggle competition files they were built from; ids and row counts are identical.
**Every teammate must accept both competitions' rules on Kaggle before downloading.** The
rules permit academic use and forbid redistributing the data, so raw text stays in private
storage and the repository holds only ids, scores, and metrics.

Raw text lives in a private GCS bucket and is pulled with DVC; Git holds only pointer files. Please cite Wulczyn, Thain, and Dixon (2017), "Ex Machina: Personal Attacks Seen at Scale", and Borkan et al. (2019), "Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification". The [data card](docs/data_card.md) describes every split, label and licence.

## Repository layout

```text
Data-Pipeline/       Phase 1: the data pipeline (Airflow DAGs, including drift_ingest_dag and retrain_dag), DVC, tests
Model-Pipeline/      Phase 2: teacher, student, evaluation and gate, registry, Kaggle notebooks, reports
Deployment/          Phase 3: serving/, deploy/, frontend/, monitoring/, ops/, loadtest/, setup_gcp.sh
docs/                Model card, data card
.github/workflows/   CI: tests per folder, model-ci (train, gate, register), deploy, image builds
```

Each phase folder is self-contained, with its own README, and the ones that run containers have
their own `docker compose` that reads `.env` only from that folder (there is no compose file at
the root). File formats and interfaces between the lanes are in
[Data-Pipeline/CONTRACTS.md](Data-Pipeline/CONTRACTS.md).

## Where to start

| To | Read |
|---|---|
| Run the data pipeline locally (Docker, Airflow, Kaggle credentials) | [Data-Pipeline/README.md](Data-Pipeline/README.md) |
| See how the teacher labels were made, and train, evaluate and register a student | [Model-Pipeline/README.md](Model-Pipeline/README.md) |
| Set up from a clean machine, set up GCP, deploy, verify, roll back, monitor, and retrain | [Deployment/README.md](Deployment/README.md) |
| Understand the model and the data, their results and limits | [docs/model_card.md](docs/model_card.md), [docs/data_card.md](docs/data_card.md) |

The quickest look: the live demo app above, or the `curl` command.

## Privacy

The API never logs comment text: each request is logged as one line with a hash of the text, its
length and the scores. The demo app never stores the text it scores, and shows it masked by
default. Drift monitoring stores only ids, text hashes and scores.

## Team

Vaishnavi Hemal Jariwala, Nishaant Sitendra Soni, Ruchita Yogesh Patil, Praniti Sunil Kale, Shivam Singh, Sai Venkata Kashyap Akula

## License

Code: see `LICENSE`. Datasets keep their own licenses (above). Trained model weights are not published outside the course without instructor approval.
