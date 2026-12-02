"""Push the metrics of short jobs (the canary, the drift checks) to the Prometheus Pushgateway.

Prometheus pulls metrics from long-running services, but the canary and drift_ingest_dag's checks
run for a few minutes and exit. So after each run they push their metrics (Prometheus text
format, the same text canary.prom holds) to the Pushgateway, which keeps them for Prometheus to
scrape (Deployment/monitoring: prometheus.yml locally, prometheus.ops.yml on the ops VM).

Each job's metrics are pushed with PUT to /metrics/job/<job>, which REPLACES everything that job
pushed before. So the Pushgateway always holds exactly the latest run: a label that disappears
from a run (a canary set that wasn't run) disappears from Prometheus too, instead of lingering.

Jobs (the job label Prometheus keeps, through honor_labels):
    distillate_canary   the canary's metrics: the text of reports/canary/canary.prom
    distillate_drift    drift.prometheus_text(...): PSI per feature and reference, and the
                        delayed-label mean AUC

Where to push: the PUSHGATEWAY_URL environment variable, else monitoring.pushgateway_url in
config/pipeline.yaml; when neither is set, nothing is pushed. On the ops VM, startup.sh sets
PUSHGATEWAY_URL=http://pushgateway:9091 for Airflow (the shared distillate-ops network).

    from scripts import metrics_push
    metrics_push.push_if_configured(cfg, "distillate_canary", canary_prom_text)
"""

from __future__ import annotations

import os
import re
import urllib.error
import urllib.request
from typing import Any

from scripts.utils import get_logger

logger = get_logger(__name__)
JOB_NAME = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


class PushError(RuntimeError):
    """The Pushgateway didn't accept the metrics (unreachable, or a non-2xx answer)."""


def pushgateway_url(cfg: dict[str, Any] | None = None) -> str | None:
    """PUSHGATEWAY_URL, else monitoring.pushgateway_url in config, else None."""
    url = os.environ.get("PUSHGATEWAY_URL") or ((cfg or {}).get("monitoring") or {}).get(
        "pushgateway_url")
    return url.rstrip("/") if url else None


def push(url: str, job: str, text: str, timeout_s: float = 10.0) -> None:
    """Replace ``job``'s metrics on the Pushgateway at ``url`` with ``text`` (Prometheus format)."""
    if not JOB_NAME.match(job):
        raise ValueError(f"job must be a Prometheus name (letters, digits, _): {job!r}")
    body = text if text.endswith("\n") else text + "\n"  # the format needs a final newline
    request = urllib.request.Request(
        f"{url.rstrip('/')}/metrics/job/{job}", data=body.encode("utf-8"), method="PUT",
        headers={"Content-Type": "text/plain; version=0.0.4"})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            status = response.status
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise PushError(f"Pushgateway refused {job}: HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise PushError(f"Pushgateway unreachable at {url}: {exc}") from exc
    if not 200 <= status < 300:
        raise PushError(f"Pushgateway answered HTTP {status} for {job}")
    logger.info("Pushed %s metrics to %s", job, url)


def push_if_configured(cfg: dict[str, Any] | None, job: str, text: str,
                       timeout_s: float = 10.0) -> bool:
    """Push when a Pushgateway is configured; return whether anything was pushed.

    Not configured (local runs, tests) returns False and logs it. A configured but failing
    Pushgateway raises PushError: the caller decides whether that fails its task.
    """
    url = pushgateway_url(cfg)
    if not url:
        logger.info("No Pushgateway configured (PUSHGATEWAY_URL); %s metrics not pushed", job)
        return False
    push(url, job, text, timeout_s)
    return True
