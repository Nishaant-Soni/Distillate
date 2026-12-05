# Demo app (`Deployment/frontend/`)

Streamlit app with two tabs under one "Distillate" title (work plan v5, section 6). Live at
https://distillate-frontend-x26zqukapq-ue.a.run.app, on the live `distillate-api`: v1 from Nov 24,
v3 (v1's int8 package) since Dec 4.

* **Try it:** a short intro (the student, the teacher, and that a flag means *send it to a
  human moderator*, never *remove it*), then scores a comment through the serving API
  (contract section 4).
  * **The verdict names the labels:** "Flagged for review: Toxicity, Insult." (or "Not
    flagged"), and, when the API says `low_confidence`, which scores are borderline:
    "Borderline: Obscene (0.17, threshold 0.21)…". Borderline uses the serving app's rule
    (strictly less than `low_confidence_margin`, 0.1, from the threshold), so it always agrees
    with the API. Without thresholds it falls back to a general line.
  * **A table** of the six labels in plain words: score, threshold (`@production`'s package,
    from the registry; the column is left out without it), flagged, and for presets the
    teacher stack's cached score, with a note on what the Teacher column is.
  * Text is shown **masked by default** (listed words keep only their first and last letters,
    `demo_app/masking.py`), with a toggle for the original. Presets are shown masked and never
    in an editable box. Rate limited per visitor and per instance.
* **Status:** `@production` and `@staging` from the MLflow registry (version, gate result,
  Artifact Registry upload, last alias move); what is serving, as one line ("**v3** live since
  2026-12-04 17:40 UTC · smoke test passed on 50 inputs · deploy run"), from the newest
  `deployed` or `rolled-back` line of `deployments.jsonl`, and any newer attempt that didn't
  succeed; the last retraining, also as one line; and where the Grafana dashboards are (a note
  pointing to `Deployment/README.md` 4.3: Grafana runs on the ops VM, whose address changes at
  each start, so there is no fixed link). Anything that doesn't exist yet shows as "not yet". **Who ran a deploy is never shown** (the page is public; the
  record stays in the log and the run).
  * **The `@staging` flag** (v5 section 6.1): `@staging` newer than `@production` with no
    deployment line naming it means a requested deploy never ran (a replaced deploy run never
    starts, so it leaves no line and no Slack message). When a line shows the deploy ran and
    failed, it says that instead. A version **registered before the first deployment record**
    isn't flagged for a missing line: it predates the deploy pipeline, so no deploy of it was
    requested (v2, `@staging` since the Phase 2 rollback demo). It needs the version's
    `creation_timestamp`; without it, or without dated records, the flag stays as it was.

The words both tabs show are built in `demo_app/display.py`, without Streamlit. Streamlit runs
both tabs on every interaction, so the Status data is cached for 30 s and a Score doesn't query
the registry again.

The app never logs or stores the text it scores. The presets (`presets.json`) are written for
the demo; none comes from a dataset.

## Run locally

```bash
cd Deployment/frontend
pip install -r requirements.txt
streamlit run app.py                                   # the built-in mock, no settings needed
```

Against a local HTTP mock of the serving API, or the live service:

```bash
python ../monitoring/mock_service.py --port 8000 &      # Sai's mock, same contract
DISTILLATE_API_URL=http://127.0.0.1:8000 streamlit run app.py
```

## Settings (environment variables)

| Variable | Default | What it does |
|---|---|---|
| `DISTILLATE_API_URL` | unset: the mock | the serving API |
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | unset: no registry | the team MLflow server, for Status and the thresholds. On Cloud Run the password comes from Secret Manager (`--set-secrets`) |
| `DEPLOYMENTS_LOG` | unset: "not yet" | `deploy.sh`'s `deployments.jsonl`, a local path (on Cloud Run, the read-only mount of `gs://distillate-mlops-data/deployments/`) |
| `RETRAIN_RECORDS` | unset: "not yet" | a folder of `retrain_dag`'s `<run_id>.json` records (on Cloud Run, `/mnt/deployments/retrain`: `gs://distillate-mlops-data/deployments/retrain/` through the same mount) |
| `GRAFANA_URL` | unset: a note pointing to `Deployment/README.md` 4.3 | a Grafana link. Left unset: Grafana runs on the ops VM, which is off by default and gets a new address at each start, so there is no fixed URL |
| `DISTILLATE_SESSION_PER_MINUTE`, `DISTILLATE_INSTANCE_PER_MINUTE` | 10, 60 | the rate limits |
| `DISTILLATE_MAX_CHARS` | 2000 | the longest comment the page sends |

## Image

```bash
docker build -f frontend.Dockerfile -t distillate-frontend .
docker run -p 8080:8080 distillate-frontend
```

## Deploying to Cloud Run

Its own service, `distillate-frontend` (us-east1), defined in [service.yaml](service.yaml):

* **session affinity**, so a visitor's websocket reconnects reach the instance holding their
  session; **request timeout 3600 s**, since each visitor's websocket is one request and the
  300 s default would cut it after 5 minutes; 0 to 2 instances, 1 vCPU, 1 GiB;
* its own service account, `distillate-frontend`; the MLflow password from Secret Manager
  (`mlflow-password`) as a reference, never a value;
* `deployments.jsonl` through a read-only Cloud Storage mount of **only** the bucket's
  `deployments/` folder (`only-dir=deployments`); the service account can read only that prefix,
  since the bucket also holds data. Cloud Storage mounts need the gen2 execution environment.

**Once, by a project owner** (enables the APIs, creates the service account and its access;
safe to rerun; belongs with `setup_gcp.sh`):

```bash
PROJECT=distillate-mlops Deployment/frontend/setup_frontend.sh --deployer user:<email>
```

**Each deploy** (from the repository root; needs `gcloud`, logged in):

```bash
Deployment/frontend/deploy_frontend.sh            # GRAFANA_URL=<url> to add the Grafana link
```

It checks the APIs, builds the image with Cloud Build (`cloudbuild.yaml`; the image is
`distillate-images/frontend:<commit>`), fills `service.yaml` (`render_service.py`; an unset
field stops it), applies it with `gcloud run services replace`, makes the service public, and
waits for `/_stcore/health`. The serving API is `distillate-api`'s URL when that service
exists and its `/health` answers `{"status": "ok"}` (a placeholder service, before the first
`deploy.sh` run, falls back to the mock with a warning); `API_URL=` (empty) forces the built-in
mock. `MLFLOW_TRACKING_URI` defaults to the repository variable of the same name (through `gh`, the value model-ci uses) and `MLFLOW_TRACKING_USERNAME` to `team`; an empty `MLFLOW_TRACKING_URI` is warned about, since the Status page then shows "not yet"
for the registry.

Things to know:

* Cloud Run reaches the MLflow server at its external address, with the team login; if MLflow
  ever becomes private to the VPC, the service needs Direct VPC egress.
* Cloud Build pushes the image as the project's build service account, which needs
  Artifact Registry write access on `distillate-images`.
* `gcloud builds submit` uploads the build files to Cloud Build's staging bucket
  (`gs://distillate-mlops_cloudbuild`) and streams the build's logs. `cloudbuild.yaml` sends the
  logs to Cloud Logging only, since the default logs bucket can be read only by project
  Viewers. `setup_frontend.sh --deployer` creates the staging bucket if needed, and grants
  access to it and Logs Viewer.
* `deploy_frontend.sh` names the staging folder (`--gcs-source-staging-dir`): with the default
  one, gcloud first lists the project's buckets to check it owns the bucket, which needs
  project-wide `storage.buckets.list`.
* Creating a build needs Service Account User on the account Cloud Build runs builds as (the
  Compute Engine default account here); `setup_frontend.sh --deployer` grants it.
* **To narrow later:** acting as the Compute default account amounts to project Editor, since
  that account has Editor (and `setup_gcp.sh` gives `github-ci` the same). A dedicated build
  account (Artifact Registry Writer on `distillate-images`, Log Writer, read on the staging
  bucket), passed as `BUILD_SA` and named in `cloudbuild.yaml`, would avoid that. The deployer's
  Cloud Run Admin could also be granted on the `distillate-frontend` service rather than the
  whole project.
* Retraining records: `retrain_dag` writes them to `gs://distillate-mlops-data/deployments/retrain/`,
  inside the same read-only mount, so `RETRAIN_RECORDS=/mnt/deployments/retrain` needs no
  other mount or permission. The card shows "not yet" until the first record exists.

### If the mount fails

The prefix-limited mount **works on the live service**: it has been in place since the first
frontend deploy (Nov 21), and the Status page has read `deployments.jsonl` through it since
the first `deploy.sh` run (Nov 24). This section is for setting it up elsewhere. The
prefix-limited grant has two requirements:

* **Uniform bucket-level access on the bucket.** IAM conditions don't work with fine-grained
  ACLs, so `setup_frontend.sh` checks this first and stops before changing anything if it's off.
* **The mount only makes calls the grant allows.** The condition allows reading objects under
  `deployments/` and listing with that prefix, which is what `only-dir=deployments` needs.
  If gcsfuse also makes a bucket-level call when it mounts, that call is refused. The new
  revision then fails to start, or the Status page says the deployment log doesn't exist, with
  a permission error in the service's logs.

Either way, the fallback is a **separate small bucket that holds only the deployment log**, so
no condition is needed:

```bash
gcloud storage buckets create gs://distillate-mlops-deployments --project=distillate-mlops \
  --location=us-east1 --uniform-bucket-level-access
gcloud storage buckets add-iam-policy-binding gs://distillate-mlops-deployments \
  --member=serviceAccount:distillate-frontend@distillate-mlops.iam.gserviceaccount.com \
  --role=roles/storage.objectViewer
# plus write access (roles/storage.objectAdmin) for whoever runs deploy.sh / rollback.sh
```

Then:

* deploy with `BUCKET=distillate-mlops-deployments`; the mount keeps `only-dir=deployments`, so
  the log goes in a `deployments/` folder there too;
* `deploy.sh` writes to `DEPLOYMENTS_LOG=gs://distillate-mlops-deployments/deployments/deployments.jsonl`
  (its setting in #64).

## Tests

```bash
pip install pytest ruff
ruff check . && python -m pytest tests -v
```

The masking, rate limits, API contract check, registry client (against recorded MLflow answers),
Status logic (including the `@staging` flag's cases), the page's words (`display.py`: verdicts,
the borderline margin's edge, times in UTC, no actor), and both tabs end to end with
Streamlit's `AppTest` on the mock. No network.
