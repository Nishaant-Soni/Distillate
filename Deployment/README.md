# Distillate deployment (Phase 3)

How the selected student is served on Cloud Run, released, checked and rolled back.

**Cloud deployment on Google Cloud Platform** (project `distillate-mlops`, region `us-east1`),
not edge:

| Role | GCP service |
|---|---|
| Serving the model (the `distillate-api` endpoint) and the demo app | **Cloud Run** |
| Building the serving and demo-app images | Cloud Build (the training image is built in GitHub Actions) |
| Model packages and images | Artifact Registry (`distillate-models`, `distillate-images`) |
| Training and retraining jobs | Vertex AI custom jobs |
| Model registry and experiment tracking | MLflow on a Compute Engine VM |
| Pipelines (drift ingestion, retraining) and Grafana | Airflow and the monitoring stack on the ops VM (Compute Engine) |
| Service metrics, logs and secrets | Cloud Monitoring, Cloud Logging, Secret Manager |

Deploys are automated: GitHub Actions (`.github/workflows/deploy.yml`) runs `deploy/deploy.sh`
when a new model version passes the gate, when retraining asks for it, or when the serving code
changes (section 2). Even though this isn't an edge deployment, the served model is optimised:
distilled from a large teacher, then quantized to int8 (section 5).

Each component has its own README for the details:

| Folder | What it is | Owner |
|---|---|---|
| [`serving/`](serving/README.md) | FastAPI service over ONNX Runtime (`/predict`, `/health`; `/metrics` local only, since Cloud Run's built-in metrics cover the live service) and its image | Shivam |
| [`deploy/`](deploy/) | `deploy.sh`, `rollback.sh`, `smoke_test.py`: releasing a model version | Ruchita |
| [`frontend/`](frontend/README.md) | Demo app: Try-it and Status pages | Nishaant |
| [`monitoring/`](monitoring/) | Drift metrics, canary, dashboards and alert rules | Sai |
| [`../Data-Pipeline/dags/`](../Data-Pipeline/dags/) | `drift_ingest_dag`, `check_thresholds`, `retrain_dag` (Airflow on the ops VM) | Praniti, Vaishnavi |

**Live service:** `distillate-api` on Cloud Run (project `distillate-mlops`, region `us-east1`),
public at `https://distillate-api-x26zqukapq-ue.a.run.app`.

## 1. Setup (Vaishnavi)

Everything in a fresh GCP project comes from one script, `setup_gcp.sh`. A project owner runs it
once; running it again is safe (whatever exists is kept, and grants already in place are
no-ops), and it never prints a secret. Details of each identity and secret:
[ops/README.md](ops/README.md).

**From a clean machine.** Only git, Python and the Google Cloud CLI are needed; images are built
by Cloud Build, so Docker isn't. Tested in a fresh `ubuntu:24.04` container (on a VM, put `sudo`
in front of the two `apt-get` commands):

```bash
export DEBIAN_FRONTEND=noninteractive        # otherwise tzdata stops to ask for a time zone
apt-get update && apt-get install -y git python3 python3-venv curl
curl -sSL https://sdk.cloud.google.com | bash -s -- --disable-prompts
source ~/google-cloud-sdk/path.bash.inc      # the installer doesn't add gcloud to the PATH itself

git clone https://github.com/Nishaant-Soni/Distillate.git && cd Distillate
python3 -m venv .venv && . .venv/bin/activate
pip install -r Deployment/deploy/requirements.txt -r Deployment/serving/requirements.txt
python3 -c "import mlflow, onnxruntime, transformers; print('install ok')"
```

**Before you run the setup script:** a GCP project with billing, and `gcloud` logged in as a
project owner. Deploying (section 2) needs only deploy rights, not owner.

```bash
gcloud auth login && gcloud config set project distillate-mlops
PROJECT=distillate-mlops Deployment/setup_gcp.sh
```

`REGION` (`us-east1`), `ZONE` (`us-east1-b`), `BUCKET` (`distillate-mlops-data`) and
`GITHUB_REPO` (`Nishaant-Soni/Distillate`) can be overridden the same way.

**What it creates**, in order:

| Step | What |
|---|---|
| 1 | The APIs: Cloud Run, Cloud Build, Artifact Registry, Vertex AI, Compute Engine, Cloud Storage, Secret Manager, IAM (and the token services Workload Identity uses), Monitoring, Logging |
| 2 | The data bucket (uniform bucket-level access, which the prefix-scoped grants need) and the Artifact Registry repositories `distillate-images` (Docker) and `distillate-models` (generic) |
| 3 | Service accounts, one per job: `vertex-trainer`, `github-ci`, `mlflow-server`, `distillate-api`, `distillate-ops` |
| 4 | Workload Identity for GitHub Actions: pool `github`, provider `distillate-repo`, accepting only this repository, so CI has no key file |
| 5 | Roles: each identity gets only what its job needs, scoped to a bucket prefix, repository, secret or service account where GCP allows it |
| 6 | Secret Manager secrets: `airflow-admin-password` and `grafana-admin-password` are generated; `mlflow-password`, `slack-webhook-url` and `github-dispatch-token` are created empty, to fill by hand |
| 7 | The Cloud Run service `distillate-api` from `deploy/service.yaml`, public, on a placeholder image until the first deploy |
| 8 | The demo app's service account and access (`frontend/setup_frontend.sh`) |
| 9 | The MLflow VM, and the ops VM (`distillate-ops`), which starts Airflow and Grafana on boot (`ops/startup.sh`) |

**Then fill the three secrets** (`printf '%s'` adds no newline, which would break the value):

```bash
printf '%s' '<value>' | gcloud secrets versions add <name> --data-file=- --project distillate-mlops
```

| Secret | Value |
|---|---|
| `mlflow-password` | the MLflow `team` user's password |
| `slack-webhook-url` | an incoming webhook for the team channel. If it is empty, the ops VM warns and uses an `.invalid` placeholder (#86): monitoring and metrics still run, but no alert reaches Slack |
| `github-dispatch-token` | a fine-grained GitHub token from the repository owner: this repository only, Contents read and write (`retrain_dag`'s `repository_dispatch`) |

After filling them, restart the ops VM so it reads them (it reads secrets only at boot), but not
while a retrain is running: `retrain_dag` has no retries, and a rerun would pay for a second job:
`gcloud compute instances reset distillate-ops --zone us-east1-b --project distillate-mlops`.

**Once on a new ops VM, build the drift baseline.** `drift_ingest_dag` compares each batch with
it, and it isn't in DVC, so a fresh VM doesn't have it; without it every batch fails at
`compute_drift` (and the run still shows green, since `check_thresholds` runs either way):

```bash
gcloud compute ssh distillate-ops --zone us-east1-b --project distillate-mlops -- \
  'cd /opt/distillate/Data-Pipeline && sudo docker compose -f docker-compose.yaml \
   -f ../Deployment/ops/airflow.ops.yaml exec -T airflow-scheduler python -m scripts.drift_baseline'
```

**After any VM start, wait for the startup script to finish**, not just for Airflow to answer:
Docker restarts the old containers at once while the script is still rebuilding the image, so for
the first minutes Airflow runs the previous code. `sudo journalctl -fu google-startup-scripts.service`
ends with "Finished running startup scripts".

**GitHub settings** (Settings → Secrets and variables → Actions):

| Name | Kind | Value |
|---|---|---|
| `GCP_WIF_PROVIDER` | variable | `projects/<project number>/locations/global/workloadIdentityPools/github/providers/distillate-repo` |
| `GCP_CI_SERVICE_ACCOUNT` | variable | `github-ci@distillate-mlops.iam.gserviceaccount.com` |
| `MLFLOW_TRACKING_URI` | variable | the MLflow server's URL |
| `MLFLOW_TRACKING_PASSWORD` | **secret** | same as `mlflow-password` |
| `SLACK_WEBHOOK_URL` | **secret** | same as `slack-webhook-url` (without it, deploy.yml and model-ci only log their messages) |

Values that unlock something go under **Secrets**, never Variables, which anyone with read
access can see.

**Check it worked:**

```bash
gcloud run services describe distillate-api --region us-east1 --project distillate-mlops --format='value(status.url)'
gcloud compute instances list --project distillate-mlops   # mlflow-server and distillate-ops
```

Then deploy a model (section 2) and call it (section 3). The `gcp-auth-check` workflow (Actions
→ **gcp-auth-check** → Run workflow) confirms GitHub can authenticate to the project.

**Running costs.** The VMs are the only real cost; Cloud Run scales to zero. The ops VM is off by
default and stops itself at 1 am (`ops-nightly-stop`); MLflow runs 9 am–2 am (`mlflow-hours`).
Team members have a `vmStartStop` role to start or stop either VM themselves. `setup_gcp.sh`
doesn't create `ops-nightly-stop` or the `vmStartStop` role: they were made by hand in this
project, so a new project needs both added separately.

```bash
gcloud compute instances start distillate-ops --zone us-east1-b --project distillate-mlops   # ready in ~5 min
gcloud compute instances stop  distillate-ops --zone us-east1-b --project distillate-mlops
```

The ops VM has no fixed IP, so Grafana's address changes on each start:
`gcloud compute instances describe distillate-ops --zone us-east1-b --project distillate-mlops --format='value(networkInterfaces[0].accessConfigs[0].natIP)'`.
Grafana is then at `http://<that IP>:3000`. Airflow isn't public; open it through an SSH tunnel,
then go to `http://localhost:8080` (details in [ops/README.md](ops/README.md)):

```bash
gcloud compute ssh distillate-ops --zone us-east1-b --project distillate-mlops -- -N -L 8080:localhost:8080
```

## 2. Deploy (Ruchita)

A deploy puts one registered model version on `distillate-api`. Every path runs the same
script, `deploy/deploy.sh`, so a deploy behaves the same from CI, from `retrain_dag` and by hand.

### What a deploy does

1. **Resolve** the version in the MLflow registry (a number, `staging` or `production`). It must
   have passed the gate and been published to Artifact Registry; anything else is refused.
2. **Download** its package from Artifact Registry (`distillate-models`) and **check every
   file** against its SHA-256 in `meta.json`.
3. **Reference outputs** for the smoke test: the package's `reference_outputs.json`, or, if it
   has none, the scores serving's own `scorer.py` gives on 50 neutral filler inputs.
4. **Build** the serving image (`serving/serve.Dockerfile` with the package baked in) with
   Cloud Build, and push it to `distillate-images/distillate-api:v<n>-<commit>`. The build
   itself fails on a broken package.
5. **Deploy a new revision with no traffic**, tagged `v<n>-<commit>`. Users still reach the
   previous version.
6. **Smoke test** the tagged revision: `/health`, then the 50 reference inputs, whose scores
   must match the package's within 1e-4, with flags consistent with the thresholds.
7. **Pass:** shift 100% of traffic to the new revision, then move `@production` to it.
   **Fail:** nothing moves; traffic and `@production` stay on the previous version.
8. **Record** the outcome every time: a line in `deployments.jsonl`, the GitHub job summary
   and Slack.

### Ways to start one

| Trigger | When | Version |
|---|---|---|
| `model-ci.yml`, last job | CI registered a new version (the gate passed) | that version |
| `repository_dispatch` (`deploy-model`) | `retrain_dag` after a retrain | from the payload |
| push to `Deployment/serving/**` | serving code changed on main | `production` |
| **By hand:** Actions → **deploy** → **Run workflow** | any time | the one you enter |

All four run `.github/workflows/deploy.yml`. Deploys never overlap: they share one
concurrency group, a running deploy is never cancelled, and a newer request replaces one that
is still waiting. A replaced run never starts and records nothing, so if that version should
still go out, run it again by hand.

From a machine with `gcloud` (logged in, with deploy rights):

```bash
pip install -r Deployment/deploy/requirements.txt -r Deployment/serving/requirements.txt
export MLFLOW_TRACKING_URI=<team MLflow URL> MLFLOW_TRACKING_USERNAME=team
# Optional: post the result to Slack (the value never prints)
export SLACK_WEBHOOK_URL="$(gcloud secrets versions access latest \
  --secret=slack-webhook-url --project distillate-mlops)"
./Deployment/deploy/deploy.sh --version production
```

The MLflow password comes from `MLFLOW_TRACKING_PASSWORD`, or from Secret Manager
(`mlflow-password`) when it isn't set. Without `SLACK_WEBHOOK_URL` the deploy still runs and
records its result in the deployment log; it just doesn't post to Slack.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Deployed (or a test package passed its smoke test) |
| 1 | Smoke test failed; traffic and `@production` unchanged |
| 2 | Usage error |
| 3 | Stopped before any traffic change (registry, package check, build, revision) |
| 4 | Traffic moved but `@production` didn't; finish with `cd Model-Pipeline && python -m src.pipeline.rollback_model --to <n> --alias production --reason "<why>"` |

## 3. Verify (Ruchita)

**The service:**

```bash
URL=https://distillate-api-x26zqukapq-ue.a.run.app
curl "$URL/health"
curl -X POST "$URL/predict" -H "Content-Type: application/json" \
  -d '{"text": "thanks for the edit"}'
```

`/health` returns `{"status": "ok", "model_version": "<package model_version>"}`; `/predict`
returns `scores`, `flagged`, `flag`, `low_confidence`, `model_version` and `latency_ms`
(contract: [serving/README.md](serving/README.md)).

**What's deployed, and the history:**

```bash
gcloud storage cat gs://distillate-mlops-data/deployments/deployments.jsonl | tail -5
```

One JSON line per deploy or rollback: `at`, `action` (`deploy` or `rollback`), `status`
(`deployed`, `rolled-back`, `smoke-failed`, `smoke-passed-not-promoted`, `partial`, `error`),
`step`, `version`, `model_version`, `tag`, `from_version`, `detail`, `smoke` (`passed`,
`n_inputs`, `max_abs_diff`) and, from CI, `run_url`. The demo app's Status page reads the same
file.

**Revisions and traffic:**

```bash
gcloud run services describe distillate-api --region=us-east1 --project=distillate-mlops \
  --format='yaml(status.traffic)'
```

Every deployed revision keeps its tag (`v<n>-<commit>`) and its own URL, which is what makes a
rollback a traffic switch.

## 4. Operations

### 4.1 Rollback (Ruchita)

```bash
./Deployment/deploy/rollback.sh --previous --reason "<why>"   # back one version
./Deployment/deploy/rollback.sh --to <n> --reason "<why>"      # to version n
```

1. The target must have passed the gate and been published; checked before anything moves.
2. **Traffic first:** 100% goes to the newest revision tagged `v<n>-...`, so users are back on
   the old model straight away.
3. **Then `@production`** moves to `n` (Model-Pipeline's `rollback_model.py`).
4. Recorded like a deploy (`action: rollback`), in `deployments.jsonl`, the job summary and
   Slack.

A version can only be rolled back to if it was deployed before (its revision exists). If not,
deploy it with `deploy.sh --version <n>`. Exit codes: 0 rolled back, 2 usage, 3 nothing moved,
4 traffic moved but `@production` didn't.

### 4.2 A degraded candidate is blocked (Ruchita)

`deploy.sh --package-dir <dir> --label <name>` deploys a local package as a tagged revision,
smoke-tests it, and **never** gives it traffic or `@production`. With a deliberately broken
package, the smoke test fails and nothing moves:

**Recorded run (Dec 4, 2026).** A copy of the v1 package with one expected score changed
(input 0's toxicity raised by 0.2 in `reference_outputs.json`), deployed with
`deploy.sh --package-dir <copy> --label degraded`:

- The image built and the revision `distillate-api-00009-nin` deployed with **no traffic**,
  tagged `degraded-1cd2048`.
- **Smoke test FAILED**: 50 inputs checked, 1 problem: input 0's toxicity, service 0.000318 vs
  package 0.200318 (difference 0.2 against the 1e-4 tolerance).
- `deploy.sh` exited with **1** ("smoke test failed"): "traffic and @production stay on the
  previous version".
- Afterwards, `/health` still returned v1 (`student-distilbert-mixed-5ep-20261112T210931Z`)
  and v1's revision (`distillate-api-00002-mib`) still had 100% of traffic.
- `deployments.jsonl` recorded `"status": "smoke-failed"`, `"step": "smoke-test"`,
  `"tag": "degraded-1cd2048"`, `"smoke": {"passed": false, "n_inputs": 50, "max_abs_diff": 0.2}`.

The test revision's tag was removed afterwards; the image is left for the end-of-project cleanup.

**What this proves, and what it doesn't.** The smoke test blocks a package whose served scores
don't match its own reference outputs: a broken export, the wrong tokenizer, a corrupted file,
quantization drift. It doesn't judge accuracy: a worse model that is consistent with itself
passes it (Shivam's `minilm-1cd2048` test passed on Dec 4 at 02:54 UTC). Worse models are stopped
earlier, by the gate before a version is registered (section 2, step 1) and, for retrains, by
promote_check (section 4.5).

**A real case the same day.** Shivam's first int8 package (`int8-1cd2048`, Dec 4, 02:51 UTC)
failed this same check on its own: largest difference 0.0038 against the 1e-4 tolerance, because
int8 scores differ slightly between CPUs. A package can now name its own `smoke_tolerance` in
`meta.json` (int8: 0.01, at most 0.02; #91), and v3, the int8 package, passed at 0.00006.

**Slack.** `deploy.sh` posts its result to Slack when `SLACK_WEBHOOK_URL` is set; without it, the
message is only logged. `deploy.yml` and `model-ci.yml` pass the repository secret of that name,
which is set (Dec 5, from `slack-webhook-url` in Secret Manager; a test message arrived), so CI
deploys and model-ci runs post to Slack. The ops VM's Airflow and Grafana alerts use the same
webhook from Secret Manager.

### 4.3 Monitoring and alert thresholds (Sai)

Details, every rule and the reasoning behind each threshold: [`monitoring/thresholds.md`](monitoring/thresholds.md)
and [`monitoring/README.md`](monitoring/README.md). Builds on #82 (Pushgateway) and #83 (Grafana).

**What is monitored, and from where**. There is no sidecar on Cloud Run:

| Metrics | Source | How they reach Grafana |
|---|---|---|
| Service: p50/p95 latency, requests per second, 5xx errors, instances | Cloud Run's built-in metrics for `distillate-api` | Grafana's Google Cloud Monitoring data source, signing in as the ops VM's service account (no key file) |
| Model: canary AUC, F1, flag precision and recall (five labels on Civil) | The canary task in `drift_ingest_dag` (`Data-Pipeline/scripts/canary.py`) | Pushed to the Pushgateway (job `distillate_canary`), scraped by Prometheus. Pushed after each canary run (`scripts/metrics_push.py`, #85) |
| Drift: PSI on length, out-of-vocabulary rate, non-alphabetic share and flag rate; delayed-label AUC | `drift_ingest_dag` (`Data-Pipeline/scripts/drift.py`) | Pushed to the Pushgateway (job `distillate_drift`, text from `drift.prometheus_text()`), scraped by Prometheus. Pushed once per batch, after the evaluate step (#85) |

No comment text reaches any metric, dashboard or alert: the canary and drift metrics are
numbers only (tests check it), and `/metrics` stays off on Cloud Run.

**Where Grafana lives.** On the ops VM (`distillate-ops`), from
`monitoring/docker-compose.yml` plus `ops/monitoring.ops.yaml`, which `ops/startup.sh` starts on
every boot. Data sources, the dashboard ("Distillate: service, canary and drift") and the alert
rules are provisioned from the repository, so a restart recreates them. The VM is off by
default to save credits, and its address changes at each start:

```bash
gcloud compute instances start distillate-ops --zone us-east1-b --project distillate-mlops
gcloud compute instances describe distillate-ops --zone us-east1-b --project distillate-mlops \
  --format='value(networkInterfaces[0].accessConfigs[0].natIP)'          # then http://<IP>:3000
gcloud secrets versions access latest --secret grafana-admin-password --project distillate-mlops
```

Grafana and Airflow are ready about 5 minutes after the VM starts. Log in as `admin`. Only
port 3000 is open; Prometheus and the Pushgateway listen on the VM only. Stop the VM when done.

**Alerts go to Slack** (v5: "All alerts go to Slack"). Prometheus here has no Alertmanager, so
Grafana does the notifying: every active rule in `monitoring/prometheus/alert_rules.yml` is
generated into a Grafana rule (`monitoring/grafana_rules.py`), and one contact point sends every
alert to Slack with the webhook from Secret Manager (`slack-webhook-url`). Alerts are for people:
they never start a retrain. They also only run while the ops VM is on.

| Alert | Fires when | Why there |
|---|---|---|
| `DistillateLatencyP95High` | Cloud Run's 5-minute p95 for `distillate-api` above 300 ms in every window with traffic over the last 15 min (at least two windows), then for 5 min | The served model is int8 (v3): Shivam's load test measured p95 81 ms at low load and at most 267 ms up to 50 comments/s (§5), so 300 ms is above all of it. A single burst can't fire it. If a retrain puts fp32 back in production (it was 500 ms for fp32), raise it again |
| `DistillateCloudRunErrorRate` | More than 5% of `distillate-api`'s requests answered 5xx in the latest 5-minute window (at least 20 requests), for 5 min | The live service's error alert, on Cloud Run's `request_count`. A service that is down answers 5xx too. Consider a rollback (§4.1) |
| `DistillateDomainShiftBeyondKnown` | Input-drift PSI at or above 0.25 against Wikipedia train | The condition `check_thresholds` retrains on, so a breach posts twice: from `check_thresholds` (which says whether a retrain started) and from Grafana |
| `DistillateCanaryAUCDrop` | Canary mean AUC more than 0.02 below its 7-day average, for 3 runs | The canary replays the same comments, so an unchanged model gives the same AUC every run: a drop means the service changed |
| `DistillateCanaryFlagRecallDrop` | Canary flag recall more than 5 points below its 7-day average, for 3 runs | Toxic comments getting through is the failure moderation cares about most |
| `DistillateCanaryErrors` | The last canary run had failed calls | The canary sends the same comments every time, so any failure is worth knowing |

The service-health rules on the mock's `/metrics` (`DistillateServiceDown`, the error-rate rules,
`DistillateFlagRateShift`) apply to local runs only: `/metrics` is off on Cloud Run, so on the VM
they never have data. On the live service, `DistillateCloudRunErrorRate` and
`DistillateLatencyP95High` cover errors and latency. The two canary freshness rules are planned,
not active: the canary runs with the drift batches (v5: "model metrics and drift metrics share one
schedule"), so a 2-hour window would fire almost all the time. Of the drift rules, only the one
against Wikipedia train is active; the others wait on the `civil_start` reference and a two-batch
mean of the delayed-label AUC (`monitoring/thresholds.md`).

**Retraining thresholds** (`check_thresholds` in `drift_ingest_dag`, values in
`Data-Pipeline/config/pipeline.yaml`, `drift_ingest.thresholds`). These, not the alerts, start
`retrain_dag`; §4.4 describes the task.

| Setting | Value | Why |
|---|---|---|
| `psi_alert` | 0.25 | A large shift by the usual PSI rule of thumb. PSI is measured against the Wikipedia training baseline, where the natural Civil stream peaks around 0.18 (non-alphabetic share 0.10 to 0.18, OOV 0.05 to 0.13, no trend over the 20 batches), so 0.25 means traffic further from the training data than the known domain shift. On the natural stream no batch should trigger by itself; the obfuscation scenario (disguised comments in batch 2) is designed to push the non-alphabetic share past it for the closed-loop demo |
| `delayed_auc_drop` | 0.03 below `reference_auc`, on the mean of the last two batches | One 2,000-comment batch moves by up to about ±0.04 by chance; the mean of two by about ±0.03, so a larger drop is more than noise. **Off while `reference_auc` is `null`**: set it to production's delayed-label mean AUC to turn this rule on |
| `min_next_batch` | 3 | A retrain trains on batches 0 to n−3 and holds out the second-newest (n−2) for the promotion check; the newest (n−1) has no labels yet (v5 6.1). So none before three batches are out |
| `cooldown_batches`, `cooldown_hours` | 2 batches, 6 hours | No second trigger while a retrain runs (up to about 5 hours) or before the new model has seen new batches (v5: "within the next two batches") |

A breach always posts to Slack, including when the retrain is deferred by `min_next_batch` or the
cooldown, and each batch is decided once.

**Why the canary doesn't trigger retraining.** v5 lists a canary AUC drop among the retraining
conditions, but a drop on fixed comments means the service changed (a bad deploy, a broken
package), not that the data drifted. Retraining wouldn't fix that; a rollback (§4.1) would. So a
canary drop alerts people through Grafana, and retraining stays on data signals: input drift, and
delayed-label AUC once `reference_auc` is set.

**Known limits.** The Cloud Monitoring query was checked live: `request_latencies` for
`distillate-api` returns data. What is left to check is Grafana itself on the ops VM, where it signs
in to Cloud Monitoring: that the service panels show traffic and the two Cloud Run rules show
`health: ok`. Locally, the rules were checked by loading them into Grafana 11.3 and evaluating
their conditions on test data. The canary's mean AUC is fragile on rare labels
(`canary_civil` has only 3 threat positives), so a canary AUC used for any automatic decision
should be weighted by positives.

### 4.4 Drift ingestion, canary and thresholds (Praniti)

`drift_ingest_dag` (`Data-Pipeline/dags/drift_ingest_dag.py`, logic in
`Data-Pipeline/scripts/drift_ingest.py`, settings under `drift_ingest` in
`Data-Pipeline/config/pipeline.yaml`) plays production traffic: each run sends the next of the 20
Civil drift batches (2,000 comments each) through the live service, measures drift, evaluates
the previous batch once its labels "arrive", replays the canary, and decides whether to retrain.

**The tasks, one run per batch:**

| Task | What it does |
|---|---|
| `release_batch` | Reads `civil/drift/batch_XX.parquet` and checks its columns, its size (2,000) and that its ids are exactly that batch in `data/splits/civil_drift_ids.csv`. When all 20 are out it skips the rest of the run (and evaluates the last batch once) |
| `compute_drift` | PSI of comment length, OOV rate and non-alphabetic share against the Wikipedia training baseline (`scripts/drift.py`) |
| `score_batch` | `GET /health`, then every comment to `POST /predict` on the live service. Stores id, a SHA-256 of the text, the scores, flags and `model_version`, never the text, in `reports/drift/predictions/batch_XX.parquet`; also the flag rate and flag-rate drift |
| `evaluate_previous` | The previous batch's predictions against its gold labels (labels arrive one batch late): AUC and F1 per Civil label |
| `merge_overrides` | A stub: the moderation queue's overrides would be merged here once a feedback log exists |
| `finish_batch` | Writes `reports/drift/batch_XX.json`, moves `next_batch` on in `reports/drift/state.json`, and pushes the batch's drift metrics |
| `canary_replay` | Replays the canary sets (`scripts/canary.py`) through the same client; metrics go into the batch record and are pushed |
| `check_thresholds` | Applies the §4.3 rules and, on a breach that may retrain, lets `trigger_retrain` run; runs even if the canary failed |
| `trigger_retrain` | Starts `retrain_dag` (§4.5) |

**Talking to the live service.** Scoring uses 16 requests in parallel
(`drift_ingest.workers`); each worker thread reuses one connection, so a batch takes about a
minute instead of a TLS handshake per comment. A request is retried twice (after 1 s and 2 s) on
a dropped connection, a timeout, a 5xx or a 429, never on a 422. A comment that still fails
fails the whole batch at once, naming its id but not its text, and the queued requests are
cancelled, so a broken service never produces a partial batch. With `service_url: null` the
same code uses a mock with the API's response format (the tests do).

**Canary.** After each batch, `canary_replay` sends the labeled canary sets (2,000 Wikipedia and
4,000 Civil comments) through the same client. `drift_ingest.canary_every_run` turns it off;
`drift_ingest.canary_max_rows` caps each set (500 means 1,000 requests instead of 6,000). A
capped run measures a subset, so its AUC isn't comparable with a full-set reference. Full sets
for the recorded run (batches are triggered by hand), 500 for the 5-minute expo schedule.

**Pushgateway.** `finish_batch` pushes job `distillate_drift` once per batch, in one call: the
input PSIs, the flag-rate PSI when it's known, the delayed-label mean AUC and the batch number.
One push, because a push replaces the job's previous metrics. The delayed-label AUC belongs to
the **previous** batch, since its labels arrive a batch late. `canary_replay` pushes
`reports/canary/canary.prom` as job `distillate_canary`. Nothing is pushed without
`PUSHGATEWAY_URL`, and a failed push only logs a warning, so monitoring can't block the loop.

**`check_thresholds`.** The values and the reasoning are in §4.3; how the task applies them:

- It checks the batch that has just finished. A breach (PSI ≥ `psi_alert`, or, when
  `reference_auc` is set, the delayed-label drop) always posts to Slack.
- A breach triggers a retrain only when `next_batch ≥ min_next_batch`, no retrain was triggered
  within `cooldown_batches` batches and none within `cooldown_hours` hours. Otherwise the reason
  it was deferred is recorded and posted.
- Each batch is decided once: the decision is kept in `state.json` (`threshold_checks`, plus
  `last_trigger_batch` and `last_trigger_at` when it triggers), and a retried task reuses it
  without a second Slack message.
- While a batch is still in progress (an earlier task failed), it decides nothing.
- `trigger_retrain` starts `retrain_dag` with run id `drift-batch-<k>` (so a re-run can't queue
  a second retrain for the same batch) and `conf` `{reason, source: "alert", batch}`. It doesn't
  wait for the retrain.

**Schedules.** The DAG is created paused and, with `drift_ingest.enabled: false` (the default),
has no schedule: each batch is released by triggering the DAG by hand. That's on purpose for the
demo, so the stream only moves when someone presents it. With `enabled: true`,
`drift_ingest.schedule` picks `demo` (every 5 minutes) or `real` (`@weekly`). Either way the DAG
must be **unpaused** first: on a paused DAG, a run triggered by hand only waits in the queue, and
a schedule doesn't run at all. `max_active_runs: 1` and no catch-up, so runs never overlap and a
slow run delays the next one instead.

**The obfuscation scenario.** The natural stream stays below the 0.25 alert, so the closed loop
needs an attack. With `drift_ingest.scenario.kind: obfuscation`, half the comments of the listed
batches (`batches: [2]`) are disguised with Phase 1's substitution trick (`idiot` → `1d10t`,
`scripts/obfuscate.py`), seeded by comment id. It happens in memory: the DVC files, the ids and
the gold labels don't change. On the live service, an attacked batch 0 gave a max PSI of 1.08
(non-alphabetic share 1.08, OOV 0.97, length 0.01) and the flag rate fell from 4.7% to 3.4%,
since disguised toxic comments slip past the model. Batch 2 is attacked because after it
`next_batch` is 3, the first point a retrain is allowed. That retrain trains on batch 0 and is
judged on clean batch 1 (§4.5), so the attack starts the loop; the promotion check decides on
held-out data. Don't list a batch that a later retrain holds out (batch 2 is the holdout at
`next_batch = 4`): its stored predictions are on the disguised text.

**Running the closed loop (the recorded run and the expo):**

1. Start the ops VM and wait for Airflow, then make the edits below. A restart does **not** undo
   them: `startup.sh`'s `git checkout -B` on every boot keeps uncommitted changes (and if `main`
   has changed the same file, the update fails and the old checkout starts), so always undo them
   with step 4.
2. Reset the stream: delete `Data-Pipeline/reports/drift/` (it holds `state.json`, so
   `next_batch` goes back to 0 and any earlier trigger is forgotten). Set
   `drift_ingest.scenario.kind: obfuscation` (`batches: [2]`); for the expo schedule also
   `canary_max_rows: 500`, `enabled: true`, `schedule: demo`.
3. **Unpause `drift_ingest_dag` and `retrain_dag`,** then trigger `drift_ingest_dag` three times
   (batches 0, 1, 2), or let the demo schedule do it. Batches 0 and 1 show the usual "warn"
   drift; batch 2 breaches and triggers `retrain_dag`.
4. Afterwards, undo everything: set `scenario.kind` back to `null`, pause `drift_ingest_dag` and
   `retrain_dag` again, and for the expo set `enabled: false` and `canary_max_rows: null`.

Outside Airflow, `python -m scripts.drift_ingest` (from `Data-Pipeline`) runs one batch without
the canary, and reports what `check_thresholds` would decide without recording a trigger or
posting to Slack. It does release the batch and move `next_batch` on in `state.json`, so don't
mix command-line runs with DAG runs without resetting the stream first.

### 4.5 Retraining and the closed loop (Vaishnavi)

`retrain_dag` (`Data-Pipeline/dags/retrain_dag.py`, logic in `Data-Pipeline/scripts/retrain.py`,
settings under `retrain` in `Data-Pipeline/config/pipeline.yaml`) turns a retraining request into
a new candidate, and deploys it only if it beats production. It runs on the ops VM, has no
schedule and is created paused: `check_thresholds` (§4.4) triggers it on a breach, or someone
triggers it by hand. How the drift stream is used, and why, is in
[Model-Pipeline/docs/retraining.md](../Model-Pipeline/docs/retraining.md).

**The tasks, in order:**

| Task | What it does |
|---|---|
| `pull_data` | Reads `next_batch = n` from drift_ingest's `state.json`: train on drift batches 0 … n−3, hold out n−2 (labels have arrived, never trained on), leave n−1 (no labels yet). Until three batches are out it skips the run with a Slack message, and every later task does nothing |
| `submit_training` | Starts a Vertex AI custom job with model-ci's trainer image (newest, pinned by digest), running v1's recipe plus the retraining overrides. The job fetches the tables and the drift batches 0 … n−2 (`fetch_data --drift-batches`), trains, and writes to `ci/retrain/<run_id>/`. Waits for it (at most `job_timeout_h`, 5 h) |
| `gate` | Downloads the outputs and runs the same gate as model-ci (`src.eval.gate`) against `@production`'s predictions |
| `promote_check` | The candidate against `@production` on the held-out batch: it must have a higher mean AUC over the five Civil labels on the same rows (`src.pipeline.promote_check`). Production's scores are the ones drift_ingest stored for that batch; they are rescored through the live service if `@production` has changed since, or if the batch was attacked by the obfuscation scenario (its stored scores are on the disguised text) |
| `register` | Only if **both** the gate and promote_check passed: registers the version as `@staging` and publishes its package to Artifact Registry |
| `dispatch` | `repository_dispatch` (`deploy-model`, with the version) to `deploy.yml`, which deploys it as in section 2. Needs the `github-dispatch-token` secret |
| `notify` | Writes the run record to `reports/retrain/<run_id>.json` and copies it, plus `latest.json`, to `gs://distillate-mlops-data/deployments/retrain/`, where the demo app's Status page reads it. Posts the result to Slack |

A candidate that fails either check is never registered or deployed: production stays as it is,
and the record and Slack say which check stopped it. Slack gets "retraining triggered" (or
"skipped") from `pull_data`, "deployment requested" from `dispatch` and the outcome from
`notify`, so a run can be followed without opening Airflow.

**Where the job runs.** `retrain.submit: false` (the default) records the job it would submit and
stops there, so a run costs nothing; `true` really trains. The machine is set in the config, so
a run can be moved without a code change:

| Setting | Default (test runs) | Recorded run |
|---|---|---|
| `region` | `us-central1` | `us-east1` |
<<<<<<< Updated upstream
| `machine_type` | `n1-standard-8` (30 GB; a retrain ran out of memory on `n1-standard-4`'s 15 GB) | `n1-standard-8` |
=======
| `machine_type` | `n1-standard-8` | `n1-standard-8` |
>>>>>>> Stashed changes
| `accelerator_type`, `accelerator_count` | `NVIDIA_TESLA_T4`, 1 | `NVIDIA_TESLA_T4`, 1 |
| `scheduling_strategy` | `SPOT` (cheaper; can be preempted) | `null` (on-demand: can't be preempted) |

The project's GPU quota: spot T4 in us-east1, us-central1 and us-west1; one on-demand T4 in
us-east1; spot A100 in us-central1 (`a2-highgpu-1g`, `NVIDIA_TESLA_A100`). A preempted spot job
ends as failed, and `retrain_dag` reports it; resubmit in another region by changing `region`.
A retrain on one T4 takes about 1.5 hours (84 minutes in the recorded run).

Two things the first runs found, both fixed in `retrain.py` and the config:

- **Memory.** A retrain loads more than a normal training run (the drift rows, their soft labels
  and the obfuscated rows), and ran out of memory on `n1-standard-4`'s 15 GB, so the default is
  `n1-standard-8` (30 GB, still T4-compatible).
- **The GPU.** Vertex mounts the GPU driver at `/usr/local/nvidia/lib64`, which the trainer image
  (built on `python:slim`, not an NVIDIA base image) doesn't search. Without it torch can't load
  `libcuda` and silently trains on the CPU (about 12 s a step, roughly 70 hours for a retrain), so
  GPU jobs set `LD_LIBRARY_PATH=/usr/local/nvidia/lib64`. On the T4 a step takes about 0.2 s.

**Running it.** The recorded closed loop follows the steps at the end of §4.4. On the day, after
the ops VM has started, also set `retrain.submit: true`, `region: us-east1` and
`scheduling_strategy: null` in `pipeline.yaml`, and unpause `retrain_dag`. The drift baseline
must exist first: `processed.dvc` (Nov 2) predates the `drift_baseline` stage (Nov 14), so on a
fresh VM `compute_drift` fails until it is built once:

```bash
cd /opt/distillate/Data-Pipeline
sudo docker compose -f docker-compose.yaml -f ../Deployment/ops/airflow.ops.yaml exec \
  -w /opt/airflow/repo/Data-Pipeline airflow-scheduler \
  python -m scripts.drift_baseline --config config/pipeline.yaml
```

Batch 2 (attacked)
breaches, `check_thresholds` triggers `retrain_dag` with `next_batch = 3`: the candidate trains
on batch 0 and is judged on clean batch 1. MLflow runs 9 am–2 am, so record within those hours.
Afterwards set `submit: false` again with the §4.4 undo steps. Outside Airflow, the same seven
steps run with `python -m scripts.retrain --reason "manual check"` (from `Data-Pipeline`).

<<<<<<< Updated upstream
**The recorded run (Dec 5): the gate blocked the candidate, and production kept v3.**

- **Trigger:** batch 2 (obfuscation) breached input drift, PSI 0.954 against the 0.25 limit, and
  `check_thresholds` started `retrain-drift-batch-2-full`: train on drift batch 0, hold out
  batch 1.
- **Training:** on one T4, 9:11 to 10:35 pm Eastern (all 21,470 steps), val mean AUC 0.9933.
- **Gate (10:36 pm): blocked.** All 14 accuracy checks passed (gate-set mean AUC 0.9843 against
  production's 0.9841), but three bias slices' false positive rate rose more than the 2-point
  limit over production:

  | Slice | Comments | Candidate FPR | Production FPR | Rise |
  |---|---|---|---|---|
  | `sexual_orientation:homosexual_gay_or_lesbian` | 538 | 8.9% | 5.2% | +3.6 |
  | `sexual_orientation:any` | 570 | 8.8% | 5.1% | +3.7 |
  | `religion:atheist` | 149 | 2.2% | 0.0% | +2.2 |

  The candidate's thresholds flag more comments (gate-set recall 0.90, precision 0.54), so FPR
  rose on almost every slice; these three passed the limit.
- **Not reached:** `promote_check`, `register` and `dispatch`, so nothing was deployed.
- **Evidence:** the Slack message "retrain_dag: gate blocked, production kept", the run record
  `reports/retrain/retrain-drift-batch-2-full.json`, and the gate report
  `gs://distillate-mlops-data/ci/retrain/retrain-drift-batch-2-full/retrain-distilbert-mixed-20261206T021050Z/retrain-gate/gate/gate_report.md`.
- **Earlier attempts the same day:** one ran out of memory on `n1-standard-4`, and its retry
  trained on the CPU because the job couldn't find the GPU driver. Both were fixed in `ac91e03`
  (`n1-standard-8`, and `LD_LIBRARY_PATH` set to the driver Vertex mounts). A 300-step check then
  ran the whole chain on the GPU before the full run.
=======
**The recorded run (Dec 5–6, 2026): production kept, blocked by the bias gate.** Production was
v3 (int8 DistilBERT).

| Step | Result |
|---|---|
| Drift | Batches 0 and 1: no breach. Batch 2, attacked by the obfuscation scenario: **input drift PSI 0.954** (limit 0.25), a breach |
| Trigger | `check_thresholds` started `retrain_dag` itself (`next_batch = 3`): train on drift batch 0, hold out batch 1 |
| Training | Vertex AI, one on-demand T4 on `n1-standard-8`, us-east1: **84 minutes** of training (5 epochs, 21,470 steps), about $1.20 |
| Gate: quality | Passed. Validation mean AUC **0.9933** (minimum 0.98); gate set **0.9843 against production's 0.9841** (limit: production minus 0.005) |
| Gate: bias | **Failed.** 18 identity slices judged (n ≥ 100), 3 over the limit of +2.0 FPR points against production: *homosexual, gay or lesbian* +3.6, *sexual orientation (any)* +3.7, *atheist* +2.2 |
| promote_check, register, dispatch | Not run: "gate blocked, production kept". v3 stayed live |
| Notify | Run record written and copied to `gs://distillate-mlops-data/deployments/retrain/` (the Status page reads it); Slack: "retraining triggered", then "gate blocked, production kept" |

The retrained model was as accurate as production but flagged more harmless comments that
mention sexual orientation or atheism, so the per-slice bias check stopped it before it could be
registered or deployed: the loop's safety check catching a real regression. The final run was
`retrain_dag` run `drift-batch-2-full`, started by hand with the same trigger after the two fixes
above; the automatic run (`drift-batch-2`) and its first retry stopped at `submit_training`
(memory, then CPU-only training). A 300-step check run (`short-run-1`) beforehand went through
every task in 7 minutes and was, as expected, blocked by the gate.
>>>>>>> Stashed changes

**Known limit: retrains are fp32.** `retrain_dag` trains v1's recipe and registers the package
unquantized, while production (v3) is int8. A retrain that wins would serve at fp32's latency
(p95 137 ms against int8's 81 ms, section 5) until it is quantized. The fix is running
`Model-Pipeline/src/student/quantize.py` in the job and re-scoring the evaluation sets with the
int8 package before the gate and promote_check. promote_check decides on clean batch 1, so the
recorded loop can also end with production kept, which is a valid outcome.

## 5. Costs and limits (Shivam)

Measured on Cloud Run (us-east1, 2 vCPU, 2 GiB) with Locust and the teacher's 2,000 H3 load
comments, on a private copy of the service, never `distillate-api` itself. How to run it, and
every number below: [loadtest/README.md](loadtest/README.md) and
[loadtest/reports/](loadtest/reports/).

**Latency against the 50 ms p95 target.** One comment per request, at 2/s on one instance;
server time (`latency_ms`, tokenizing and scoring):

| Model | p50 | p95 | p99 |
|---|---|---|---|
| **int8 DistilBERT (v3, the serving choice)** | 17 ms | **81 ms** | 110 ms |
| v2 MiniLM | 25 ms | 128 ms | 183 ms |
| v1 DistilBERT fp32 | 38 ms | 137 ms | 160 ms |

- No model meets 50 ms, so the faster one that passes the gate serves: int8, at a measured p95
  of 81 ms. The tail comes from long comments (truncated at 256 tokens); the median is 17 ms.
- From a laptop in the US, network adds about 70 ms: int8's end-to-end p95 is about 180 ms.

**Concurrency and max instances** ([deploy/service.yaml](deploy/service.yaml)):

- **Concurrency 4.** One instance keeps up to 40 comments/s (p95 1.4 s; 30/s at p95 330 ms)
  and tops out near 39/s. At concurrency 2 it topped out near 27/s, with higher latency at
  every rate.
- **Max instances 5.** In the scale run, 2 → 10 → 25 → 50 comments/s took the service from 1
  to 2 to 5 instances, with no errors and p95 at most 267 ms (19,603 requests). Five instances
  reach about 190 comments/s, far above the 10/s H3 comparison rate, and cap the cost.

**Costs** (list prices, us-east1, checked against the Cloud Billing Catalog on Dec 3, 2026):

- **Idle: $0.** `min-instances` 0, and with CPU throttling an instance is billed only while it
  serves requests (request-based billing).
- **Under load:** $0.000024 per vCPU-second and $0.0000025 per GiB-second while serving, plus
  $0.40 per million requests (the first 2 million a month are free). Kept busy the whole time,
  one instance would cost $5.70 per million comments, an upper bound.
- **H3:** priced as an always-on instance like the teacher's GPU VM, the student costs **$4.00
  per million comments** at 10/s against the teacher's **$30.00** (7.5×), with gate-set mean AUC
  0.9841 against the stack teacher's 0.9822
  ([loadtest/reports/h3_report.md](loadtest/reports/h3_report.md)).
- **One warm instance** (`min-instances` 1) costs about $0.036 an hour while idle ($0.86 a day).

**Limits:**

- A comment is at most 10,000 characters (64 KB body) and is scored up to 256 tokens.
- 12,000 requests a minute per caller (burst 200); requests time out after 30 s.
- int8's scores differ slightly between Cloud Run instances: for 0.7% of comments a label's flag
  can differ depending on which instance answers, and all of those are marked
  `low_confidence` (model card section 10).
- Retrains (section 4.5) register fp32 packages, which would serve at fp32's latency (p95
  137 ms) until `quantize.py` runs in the retrain job.

**Expo day (Shivam).** Keep one instance warm so the first visitor doesn't wait for a cold
start, and scale back to zero after:

```bash
# Morning of the Expo
gcloud run services update distillate-api --region us-east1 --project distillate-mlops --min-instances 1
gcloud run services update distillate-frontend --region us-east1 --project distillate-mlops --min-instances 1
# After the Expo
gcloud run services update distillate-api --region us-east1 --project distillate-mlops --min-instances 0
gcloud run services update distillate-frontend --region us-east1 --project distillate-mlops --min-instances 0
```

For `distillate-api`, `deploy.sh` and `rollback.sh` keep these settings: `deploy.sh` changes
only the image (`gcloud run deploy --image`) and `rollback.sh` only moves traffic. The demo app
is different: `frontend/deploy_frontend.sh` re-applies its `service.yaml` (`minScale: "0"`) with
`gcloud run services replace`, so if the demo app is redeployed (`deploy_frontend.sh`), set its
`min-instances` 1 again afterwards.
