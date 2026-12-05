"""Tests for scripts/metrics_push.py, against a local server standing in for the Pushgateway."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts import metrics_push

TEXT = 'distillate_canary_mean_auc{set="civil"} 0.83\n'


class _Gateway(BaseHTTPRequestHandler):
    received = []      # (method, path, content type, body)
    status = 200

    def do_PUT(self):  # noqa: N802 - http.server's naming
        body = self.rfile.read(int(self.headers["Content-Length"])).decode()
        type(self).received.append((self.command, self.path, self.headers["Content-Type"], body))
        self.send_response(self.status)
        self.end_headers()
        if self.status >= 400:
            self.wfile.write(b"text format parsing error")

    def log_message(self, *args):
        pass


@pytest.fixture
def gateway(monkeypatch):
    monkeypatch.delenv("PUSHGATEWAY_URL", raising=False)
    _Gateway.received, _Gateway.status = [], 200
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Gateway)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_push_replaces_the_jobs_metrics_with_put(gateway):
    metrics_push.push(gateway, "distillate_canary", TEXT)
    [(method, path, content_type, body)] = _Gateway.received
    assert method == "PUT" and path == "/metrics/job/distillate_canary"
    assert content_type.startswith("text/plain") and body == TEXT


def test_push_adds_the_final_newline_the_format_needs(gateway):
    metrics_push.push(gateway + "/", "distillate_drift", TEXT.rstrip("\n"))
    assert _Gateway.received[0][1] == "/metrics/job/distillate_drift"  # no double slash
    assert _Gateway.received[0][3].endswith("\n")


def test_a_refused_push_raises_with_the_gateways_reason(gateway):
    _Gateway.status = 400
    with pytest.raises(metrics_push.PushError, match="HTTP 400: text format parsing error"):
        metrics_push.push(gateway, "distillate_canary", TEXT)


def test_an_unreachable_gateway_raises():
    with pytest.raises(metrics_push.PushError, match="unreachable"):
        metrics_push.push("http://127.0.0.1:9", "distillate_canary", TEXT, timeout_s=2)


def test_job_names_must_be_prometheus_names(gateway):
    with pytest.raises(ValueError, match="Prometheus name"):
        metrics_push.push(gateway, "canary/../x", TEXT)
    assert _Gateway.received == []


def test_nothing_is_pushed_when_no_gateway_is_configured(gateway):
    assert metrics_push.push_if_configured({}, "distillate_canary", TEXT) is False
    assert metrics_push.push_if_configured({"monitoring": {"pushgateway_url": None}},
                                           "distillate_canary", TEXT) is False
    assert _Gateway.received == []


def test_the_env_var_wins_over_config(gateway, monkeypatch):
    monkeypatch.setenv("PUSHGATEWAY_URL", gateway)
    cfg = {"monitoring": {"pushgateway_url": "http://127.0.0.1:9"}}
    assert metrics_push.push_if_configured(cfg, "distillate_canary", TEXT) is True
    assert len(_Gateway.received) == 1


def test_config_is_used_when_the_env_var_is_unset(gateway):
    cfg = {"monitoring": {"pushgateway_url": gateway}}
    assert metrics_push.push_if_configured(cfg, "distillate_drift", TEXT) is True
