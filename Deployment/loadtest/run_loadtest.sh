#!/usr/bin/env bash
# Load test of the serving API on Cloud Run (work plan v5 section 6). Owner: Shivam.
#
#   run_loadtest.sh --mode <scale|sweep|latency> [--image <uri>] [--drift-dir <dir>]
#                   [--name <suffix>] [--concurrency <n>] [--keep]
#
#   --mode       scale: instances rise with load (up to 5); sweep: one instance's ceiling (H3);
#                latency: batch-1 latency at a low rate (the serving model decision)
#   --image      the serving image to test; default: the image of the distillate-api revision
#                that serves traffic. For a package that isn't deployed (int8, MiniLM),
#                build it first with Deployment/deploy/deploy.sh --package-dir <dir> (a
#                tagged revision with no traffic) and pass the image it printed
#   --drift-dir  the Civil drift batches (batch_*.parquet), for the H3 load's real comments;
#                without it, neutral filler with the same lengths is sent
#   --name       write reports/loadtest_<mode>_<suffix>.json instead of loadtest_<mode>.json
#                (one latency run per candidate image)
#   --concurrency  override the mode's containerConcurrency (to compare settings)
#   --keep       leave the load-test service up afterwards
#
# Steps: deploy a private copy of the service (config.yaml `service`, never distillate-api)
# from the image, with the mode's concurrency and max instances and the app's rate limit off;
# run Locust headless against it with an identity token; delete the copy; wait for Cloud
# Monitoring; write reports/loadtest_<mode>.json (summarize.py, with instance counts).
#
# Needs gcloud (logged in, with Cloud Run Admin, Service Account User on distillate-api's
# service account and Monitoring Viewer), python3 with requirements.txt, and, with
# --drift-dir, pyarrow.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

MODE="" IMAGE="" DRIFT_DIR="" NAME="" CONCURRENCY_OVERRIDE="" KEEP=false
PYTHON="${PYTHON:-python3}"
MONITORING_WAIT="${MONITORING_WAIT:-240}"

usage() { sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'; }
need_value() { if [ $# -lt 2 ] || [ -z "$2" ]; then echo "$1 needs a value" >&2; exit 2; fi; }
while [ $# -gt 0 ]; do
  case "$1" in
    --mode) need_value "$@"; MODE="$2"; shift 2 ;;
    --image) need_value "$@"; IMAGE="$2"; shift 2 ;;
    --drift-dir) need_value "$@"; DRIFT_DIR="$2"; shift 2 ;;
    --name) need_value "$@"; NAME="$2"; shift 2 ;;
    --concurrency) need_value "$@"; CONCURRENCY_OVERRIDE="$2"; shift 2 ;;
    --keep) KEEP=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
case "$MODE" in scale|sweep|latency) ;; *) echo "--mode must be scale, sweep or latency" >&2; exit 2 ;; esac
case "$NAME" in *[!a-z0-9-]*) echo "--name: lowercase letters, digits and hyphens" >&2; exit 2 ;; esac
REPORT="reports/loadtest_${MODE}${NAME:+_$NAME}.json"

# Settings from config.yaml (one source for the script, the locustfile and the summary).
read_cfg() {
  "$PYTHON" - "$MODE" <<'EOF'
import sys
from plan import load_config, mode
cfg = load_config()
m = mode(cfg, sys.argv[1])
for k, v in [("PROJECT", cfg["project"]), ("REGION", cfg["region"]),
             ("SERVICE", cfg["service"]), ("CPU", cfg["cpu"]), ("MEMORY", cfg["memory"]),
             ("CONCURRENCY", m["concurrency"]), ("MAX_INSTANCES", m["max_instances"])]:
    print(f"{k}={v}")
EOF
}
eval "$(read_cfg)"
if [ -n "$CONCURRENCY_OVERRIDE" ]; then
  case "$CONCURRENCY_OVERRIDE" in *[!0-9]*|0) echo "--concurrency: a positive integer" >&2; exit 2 ;; esac
  CONCURRENCY="$CONCURRENCY_OVERRIDE"
fi
PROD_SERVICE=distillate-api
if [ "$SERVICE" = "$PROD_SERVICE" ]; then echo "refusing to load-test $PROD_SERVICE" >&2; exit 2; fi

if [ -z "$IMAGE" ]; then
  # The image of the revision serving the most traffic. Not the service template's image:
  # deploy.sh's no-traffic test revisions (--package-dir) become the template.
  LIVE_REV="$(gcloud run services describe "$PROD_SERVICE" --region="$REGION" --project="$PROJECT" \
    --format=json | "$PYTHON" -c 'import json, sys
t = [x for x in json.load(sys.stdin)["status"].get("traffic", []) if x.get("percent")]
print(max(t, key=lambda x: x["percent"])["revisionName"] if t else "")')"
  [ -n "$LIVE_REV" ] || { echo "$PROD_SERVICE has no revision serving traffic" >&2; exit 3; }
  IMAGE="$(gcloud run revisions describe "$LIVE_REV" --region="$REGION" --project="$PROJECT" \
    --format='value(spec.containers[0].image)')"
  echo "default image: $LIVE_REV (serving traffic) runs $IMAGE"
fi
[ -n "$IMAGE" ] || { echo "no image (and $PROD_SERVICE has none)" >&2; exit 3; }
SA="$(gcloud run services describe "$PROD_SERVICE" --region="$REGION" --project="$PROJECT" \
  --format='value(spec.template.spec.serviceAccountName)' 2>/dev/null || true)"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RESULTS="$HERE/results/$MODE${NAME:+-$NAME}-$STAMP"
mkdir -p "$RESULTS" "$HERE/reports"

cleanup() {
  if [ "$KEEP" = false ]; then
    echo "deleting $SERVICE"
    gcloud run services delete "$SERVICE" --region="$REGION" --project="$PROJECT" --quiet \
      >/dev/null 2>&1 || echo "warning: couldn't delete $SERVICE; delete it by hand" >&2
  fi
}
trap cleanup EXIT

echo "deploying $SERVICE ($MODE: concurrency $CONCURRENCY, max $MAX_INSTANCES) from $IMAGE"
gcloud run deploy "$SERVICE" --image="$IMAGE" --region="$REGION" --project="$PROJECT" \
  --cpu="$CPU" --memory="$MEMORY" --concurrency="$CONCURRENCY" --max-instances="$MAX_INSTANCES" \
  --min-instances=0 --timeout=30 --cpu-throttling --no-allow-unauthenticated \
  ${SA:+--service-account="$SA"} --labels=app=distillate,purpose=loadtest \
  --set-env-vars=DISTILLATE_RATE_LIMIT_PER_MINUTE=0 --quiet >/dev/null
URL="$(gcloud run services describe "$SERVICE" --region="$REGION" --project="$PROJECT" \
  --format='value(status.url)')"
TOKEN="$(gcloud auth print-identity-token)"

HEALTH="$(curl -fsS -H "Authorization: Bearer $TOKEN" "$URL/health")"
VERSION="$("$PYTHON" -c 'import json,sys; print(json.loads(sys.argv[1])["model_version"])' "$HEALTH")"
echo "serving $VERSION at $URL"

echo "running Locust ($MODE), results in $RESULTS"
LOADTEST_MODE="$MODE" LOADTEST_OUT="$RESULTS/requests.csv" LOADTEST_TOKEN="$TOKEN" \
LOADTEST_DRIFT_DIR="$DRIFT_DIR" "$PYTHON" -m locust -f locustfile.py --headless --host "$URL" \
  --csv "$RESULTS/locust" --html "$RESULTS/locust.html" --only-summary \
  || echo "warning: Locust exited non-zero (failed requests count as errors in the summary)" >&2

cleanup
trap - EXIT

echo "waiting ${MONITORING_WAIT}s for Cloud Monitoring's instance counts"
sleep "$MONITORING_WAIT"
"$PYTHON" summarize.py --results "$RESULTS" --monitoring --model-version "$VERSION" \
  --concurrency "$CONCURRENCY" --image "$IMAGE" --out "$HERE/$REPORT"
echo "image: $IMAGE" > "$RESULTS/image.txt"
echo "wrote $REPORT"
