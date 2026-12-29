import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from environment.lab.proxy import create_server
from environment.lab.telemetry import parse_proxy_log_line, validate_record


class UpstreamHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        body = json.dumps({"ok": True, "path": self.path}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _post(url, payload, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Lab-Control-Token"] = token
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        return exc.code, json.loads(raw or b"{}")


def _get(url, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        return exc.code, json.loads(raw or b"{}")


def _load_proxy_records(path):
    records = []
    for line in path.read_text().splitlines():
        if line.strip():
            records.append(validate_record(parse_proxy_log_line(line)))
    return records


@pytest.fixture
def lab_servers(tmp_path):
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    log_path = tmp_path / "proxy.jsonl"
    proxy = create_server(
        "127.0.0.1", 0,
        upstream=f"http://127.0.0.1:{upstream.server_address[1]}",
        log_path=log_path, control_token="test-token")
    proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    proxy_thread.start()
    base = f"http://127.0.0.1:{proxy.server_address[1]}"
    try:
        yield base, log_path
    finally:
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()


def test_proxy_forwards_and_logs_real_lab_telemetry(lab_servers):
    base, log_path = lab_servers
    status, body = _get(base + "/hello")
    assert status == 200 and body["path"] == "/hello"
    rows = _load_proxy_records(log_path)
    assert len(rows) == 1
    assert rows[0]["origin"] == "real_lab"
    assert rows[0]["time_unit"] == "wall_clock"
    assert rows[0]["fields"]["path"] == "/hello"
    assert rows[0]["fields"]["client_ip"] == "127.0.0.1"


def test_proxy_control_endpoints_block_throttle_revoke(lab_servers):
    base, log_path = lab_servers
    status, _ = _post(base + "/__lab/block", {"ip": "127.0.0.1"})
    assert status == 403  # control token required
    status, body = _post(base + "/__lab/block", {"ip": "127.0.0.1"},
                         token="test-token")
    assert status == 200 and body["blocked"] is True
    status, body = _get(base + "/")
    assert status == 403 and body["error"] == "blocked_ip"
    _post(base + "/__lab/unblock", {"ip": "127.0.0.1"}, token="test-token")
    assert _get(base + "/")[0] == 200

    status, body = _post(base + "/__lab/throttle",
                         {"ip": "127.0.0.1", "limit": 1, "window_s": 60},
                         token="test-token")
    assert status == 200 and body["throttled"] is True
    assert _get(base + "/")[0] == 200
    status, body = _get(base + "/")
    assert status == 429 and body["error"] == "rate_limited"
    _post(base + "/__lab/unthrottle", {"ip": "127.0.0.1"}, token="test-token")
    assert _get(base + "/")[0] == 200

    status, body = _post(base + "/__lab/revoke", {"token": "tok-1"},
                         token="test-token")
    assert status == 200 and body["revoked"] is True
    status, body = _get(base + "/", token="tok-1")
    assert status == 401 and body["error"] == "revoked_session"
    assert _get(base + "/", token="tok-2")[0] == 200

    _post(base + "/__lab/reset", {}, token="test-token")
    assert _post(base + "/__lab/status", {}, token="test-token")[0] == 200
    rows = _load_proxy_records(log_path)
    assert any(row["fields"].get("reason") == "blocked_ip" for row in rows)
    assert any(row["fields"].get("reason") == "rate_limited" for row in rows)
