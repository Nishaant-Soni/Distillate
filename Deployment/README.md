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

TODO (Ruchita): the recorded run (command, smoke test output, the `deployments.jsonl` line and
the Slack message).

### 4.3 Monitoring and alert thresholds (Sai)

TODO (Sai): dashboards, alert rules and thresholds, and where Grafana lives.

### 4.4 Drift ingestion, canary and thresholds (Praniti)

TODO (Praniti): `drift_ingest_dag` against the live endpoint (batch release, schema check,
drift, delayed gold labels, reviewer overrides), the canary task, the Pushgateway pushes, the
demo and weekly schedules, the obfuscation scenario, and `check_thresholds` with its cooldown.

### 4.5 Retraining and the closed loop (Vaishnavi)

TODO (Vaishnavi): `retrain_dag` (pull_data → submit_training → gate → promote_check → register
`@staging` → `repository_dispatch` to `deploy.yml` → notify; a version is registered only if both
the gate and promote_check pass), and the recorded Dec 2 run: breach → `check_thresholds` →
`retrain_dag` → gate → promote_check → deploy → Slack.

## 5. Costs and limits (Shivam)

- The service scales to zero when idle (`min-instances` 0). Plan: one warm instance on Expo day.
- TODO (Shivam): load-test results and the chosen `service.yaml` concurrency and max instances;
  latency against the 50 ms target.
