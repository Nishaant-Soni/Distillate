# Distillate deployment (Phase 3)

How the selected student is served on Cloud Run, released, checked and rolled back. Each
component has its own README for the details:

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

TODO (Vaishnavi): fresh-environment setup with `deploy/setup_gcp.sh` (APIs, buckets, Artifact
Registry, service accounts and roles, the Cloud Run services), and the GitHub variables and
secrets the workflows use.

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
./Deployment/deploy/deploy.sh --version production
```

The MLflow password comes from `MLFLOW_TRACKING_PASSWORD`, or from Secret Manager
(`mlflow-password`) when it isn't set.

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
(contract: work plan §2.4).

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
message is only logged. `deploy.yml` passes the repository secret of that name, so CI deploys post
once the secret is set.

### 4.3 Monitoring and alert thresholds (Sai)

Details, every rule and the reasoning behind each threshold: [`monitoring/thresholds.md`](monitoring/thresholds.md)
and [`monitoring/README.md`](monitoring/README.md). Builds on #82 (Pushgateway) and #83 (Grafana).

**What is monitored, and from where** (work plan v5, 6.1). There is no sidecar on Cloud Run:

| Metrics | Source | How they reach Grafana |
|---|---|---|
| Service: p50/p95 latency, requests per second, 5xx errors, instances | Cloud Run's built-in metrics for `distillate-api` | Grafana's Google Cloud Monitoring data source, signing in as the ops VM's service account (no key file) |
| Model: canary AUC, F1, flag precision and recall (five labels on Civil) | The canary task in `drift_ingest_dag` (`Data-Pipeline/scripts/canary.py`) | Pushed to the Pushgateway (job `distillate_canary`), scraped by Prometheus. The push call in the task is still to come; `scripts/metrics_push.py` provides it |
| Drift: PSI on length, out-of-vocabulary rate, non-alphabetic share and flag rate; delayed-label AUC | `drift_ingest_dag` (`Data-Pipeline/scripts/drift.py`) | Pushed to the Pushgateway (job `distillate_drift`, text from `drift.prometheus_text()`), scraped by Prometheus. Push call still to come, as above |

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
| `DistillateLatencyP95High` | Cloud Run's p95 latency for `distillate-api` above 500 ms for 10 min | v5's 50 ms budget is for the int8 package, which isn't built; the deployed fp32 p95 is about 360 ms, so 500 ms catches a real slowdown without firing on normal traffic. Revisit with the serving decision (§5) |
| `DistillateCanaryAUCDrop` | Canary mean AUC more than 0.02 below its 7-day average, for 3 runs | The canary replays the same comments, so an unchanged model gives the same AUC every run: a drop means the service changed |
| `DistillateCanaryFlagRecallDrop` | Canary flag recall more than 5 points below its 7-day average, for 3 runs | Toxic comments getting through is the failure moderation cares about most |
| `DistillateCanaryErrors` | The last canary run had failed calls | The canary sends the same comments every time, so any failure is worth knowing |

The service-health rules on the mock's `/metrics` (`DistillateServiceDown`, the error-rate rules,
`DistillateFlagRateShift`) apply to local runs; on the VM they have no data, which is their
healthy state. The two canary freshness rules are planned, not active: the canary runs with the
drift batches (v5: "model metrics and drift metrics share one schedule"), so a 2-hour window
would fire almost all the time. The drift alert rules are planned until the drift pushes land.

**Retraining thresholds** (`check_thresholds` in `drift_ingest_dag`, values in
`Data-Pipeline/config/pipeline.yaml`, `drift_ingest.thresholds`). These, not the alerts, start
`retrain_dag`; §4.4 describes the task.

| Setting | Value | Why |
|---|---|---|
| `psi_alert` | 0.25 | A large shift by the usual PSI rule of thumb. PSI is measured against the Wikipedia training baseline, where the natural Civil stream peaks around 0.18 (non-alphabetic share 0.10 to 0.18, OOV 0.05 to 0.13, no trend over the 20 batches), so 0.25 means traffic further from the training data than the known domain shift. On the natural stream no batch should trigger by itself; the obfuscation scenario (disguised comments in batch 2) is designed to push the non-alphabetic share past it for the closed-loop demo |
| `delayed_auc_drop` | 0.03 below `reference_auc`, on the mean of the last two batches | One 2,000-comment batch moves by up to about ±0.04 by chance; the mean of two by about ±0.03, so a larger drop is more than noise. **Off while `reference_auc` is `null`**: set it to production's delayed-label mean AUC to turn this rule on |
| `min_next_batch` | 3 | A retrain needs labeled batches to train on plus the newest one held out for the promotion check (v5 6.1), so none before three batches are out |
| `cooldown_batches`, `cooldown_hours` | 2 batches, 6 hours | No second trigger while a retrain runs (up to about 5 hours) or before the new model has seen new batches (v5: "within the next two batches") |

A breach always posts to Slack, including when the retrain is deferred by `min_next_batch` or the
cooldown, and each batch is decided once.

**Why the canary doesn't trigger retraining.** v5 lists a canary AUC drop among the retraining
conditions, but a drop on fixed comments means the service changed (a bad deploy, a broken
package), not that the data drifted. Retraining wouldn't fix that; a rollback (§4.1) would. So a
canary drop alerts people through Grafana, and retraining stays on data signals: input drift, and
delayed-label AUC once `reference_auc` is set.

**Known limits.** The Cloud Monitoring panels and the latency alert are checked for format only:
they return real data only on the ops VM. The canary's mean AUC is fragile on rare labels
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

1. Start the ops VM and wait for Airflow. Make the edits below **on the day, after the VM has
   started**: `startup.sh` checks the branch out again on every boot, and the VM stops itself at
   1 am, so earlier edits are gone after a restart.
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

TODO (Vaishnavi): `retrain_dag` (pull_data → submit_training → gate → promote_check → register
`@staging` → `repository_dispatch` to `deploy.yml` → notify; a version is registered only if both
the gate and promote_check pass), and the recorded Dec 2 run: breach → `check_thresholds` →
`retrain_dag` → gate → promote_check → deploy → Slack.

## 5. Costs and limits (Shivam)

- The service scales to zero when idle (`min-instances` 0). Plan: one warm instance on Expo day.
- TODO (Shivam): load-test results and the chosen `service.yaml` concurrency and max instances;
  latency against the 50 ms target.
