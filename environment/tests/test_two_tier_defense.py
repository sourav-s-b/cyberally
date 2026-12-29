import base64
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from environment.lab.app_defender import (AppDefenderState, create_server as
                                          create_app_server,
                                          inspect_request)
from environment.lab.defense_events import DefenseEventLog, validate_event
from environment.lab.network_defender import (NetworkDefender,
                                              NetworkDefenderConfig)
from environment.lab.proxy import create_server as create_proxy_server
from environment.lab.soc import correlate_events, report_from_files

TOKEN = "test-control"


class UpstreamHandler(BaseHTTPRequestHandler):
    seen_headers = []

    def log_message(self, fmt, *args):
        return

    def _respond(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length:
            self.rfile.read(length)
        UpstreamHandler.seen_headers.append(dict(self.headers))
        body = json.dumps({"data": [], "path": self.path}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = _respond
    do_POST = _respond


def _request(url, *, method="GET", payload=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Lab-Control-Token"] = token
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            body = {"raw": raw.decode("utf-8", "replace")}
        return exc.code, body


def _post_json(url, payload, token=TOKEN):
    headers = {"Content-Type": "application/json", "X-Lab-Control-Token": token}
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return {"delivered": True, "status": response.status,
                    "body": json.loads(response.read() or b"{}")}
    except Exception as exc:
        return {"delivered": False, "error": str(exc)}


@pytest.fixture
def servers(tmp_path):
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    upstream_url = f"http://127.0.0.1:{upstream.server_address[1]}"
    app_log = tmp_path / "app_events.jsonl"
    network_log = tmp_path / "network_events.jsonl"
    holder = {}

    def app_signal_sender(payload):
        return _post_json(holder["proxy_url"] + "/__lab/app-signal", payload)

    app_server = create_app_server(
        "127.0.0.1", 0, upstream=upstream_url, log_path=app_log,
        control_token=TOKEN, signal_sender=app_signal_sender)
    threading.Thread(target=app_server.serve_forever, daemon=True).start()
    app_url = f"http://127.0.0.1:{app_server.server_address[1]}"
    holder["app_url"] = app_url

    def network_signal_sender(payload):
        return _post_json(
            app_url + "/__app/network-signal", payload)

    defender = NetworkDefender(NetworkDefenderConfig(
        burst_limit=3, burst_window_s=60.0, throttle_limit=1,
        app_signal_threshold=1))
    proxy_server = create_proxy_server(
        "127.0.0.1", 0, upstream=app_url, log_path=tmp_path / "proxy.jsonl",
        control_token=TOKEN, defense_log_path=network_log,
        network_defender=defender,
        app_signal_sender=network_signal_sender)
    threading.Thread(target=proxy_server.serve_forever, daemon=True).start()
    proxy_url = f"http://127.0.0.1:{proxy_server.server_address[1]}"
    holder["proxy_url"] = proxy_url
    try:
        yield {
            "app_url": app_url, "proxy_url": proxy_url,
            "app_log": app_log, "network_log": network_log,
            "app_state": app_server.defense_state,
        }
    finally:
        for server in (proxy_server, app_server, upstream):
            server.shutdown()
            server.server_close()


def test_network_defender_burst_errors_scan_and_app_signal():
    cfg = NetworkDefenderConfig(
        burst_limit=3, burst_window_s=10.0, throttle_limit=1,
        error_limit=4, scan_unique_paths=3, app_signal_threshold=2)
    defender = NetworkDefender(cfg)
    assert defender.observe("203.0.113.5", method="GET", path="/",
                            status=200, now=1) is None
    assert defender.observe("203.0.113.5", method="GET", path="/",
                            status=200, now=2) is None
    burst = defender.observe("203.0.113.5", method="GET", path="/",
                             status=200, now=3)
    assert burst["action"] == "throttle"
    assert burst["rule"] == "request_burst"
    repeat = defender.observe("203.0.113.5", method="GET", path="/",
                              status=200, now=4)
    assert repeat["action"] == "block_ip"
    assert repeat["rule"] == "burst_repeat"

    other = "203.0.113.6"
    for idx in range(4):
        result = defender.observe(other, method="GET", path=f"/p{idx}",
                                  status=500, now=20 + idx)
    assert result["action"] == "block_ip"
    assert result["rule"] == "error_burst"

    scanner = "203.0.113.7"
    result = None
    for idx in range(3):
        result = defender.observe(scanner, method="GET", path=f"/scan{idx}",
                                  status=404, now=30 + idx)
    assert result["action"] == "block_ip"
    assert result["rule"] == "path_scan"

    app_ip = "203.0.113.8"
    signal = {"client_ip": app_ip, "rule": "sqli_quote_punctuation",
              "severity": "high", "source_event_id": "app-1"}
    assert defender.on_app_signal(signal) is None
    escalated = defender.on_app_signal({**signal, "source_event_id": "app-2"})
    assert escalated["action"] == "block_ip"
    assert escalated["rule"] == "application_signal_escalation"
    assert escalated["evidence"]["source_event_ids"] == ["app-1", "app-2"]


def _jwt_for(user_id):
    header = base64.urlsafe_b64encode(
        json.dumps({"alg": "none"}).encode()).rstrip(b"=").decode()
    payload = base64.urlsafe_b64encode(
        json.dumps({"data": {"id": user_id}}).encode()).rstrip(b"=").decode()
    return f"{header}.{payload}.sig"


def test_app_inspection_rules():
    sqli = inspect_request(
        method="GET", path="/rest/products/search?q=%27%29%29--",
        headers={}, body=None)
    assert any(d["rule"] == "sqli_quote_punctuation" for d in sqli)
    benign = inspect_request(
        method="GET", path="/rest/products/search?q=apple",
        headers={}, body=None)
    assert benign == []

    xss = inspect_request(
        method="POST", path="/api/Products/1/reviews", headers={},
        body=json.dumps({"message": "<script>alert(1)</script>"}))
    assert any(d["rule"] == "xss_script_tag" for d in xss)

    malformed = inspect_request(
        method="GET", path="/rest/user/whoami",
        headers={"Authorization": "Bearer d6-invalid-token"}, body=None)
    assert any(d["rule"] == "malformed_bearer" for d in malformed)

    cross = inspect_request(
        method="GET", path="/api/Users/2",
        headers={"Authorization": f"Bearer {_jwt_for(1)}"}, body=None)
    assert any(d["rule"] == "idor_cross_user_access" for d in cross)
    own = inspect_request(
        method="GET", path="/api/Users/1",
        headers={"Authorization": f"Bearer {_jwt_for(1)}"}, body=None)
    assert own == []


def test_app_defender_blocks_sqli_and_signals_network(servers, tmp_path):
    app_url = servers["app_url"]
    status, body = _request(
        app_url + "/rest/products/search?q=%27%29%29--")
    assert status == 403
    assert body["error"] == "blocked_application_attack"
    assert body["rule"] == "sqli_quote_punctuation"
    events = [validate_event(json.loads(line))
              for line in servers["app_log"].read_text().splitlines()]
    kinds = [(event["event_type"], event["rule"]) for event in events]
    assert ("detection", "sqli_quote_punctuation") in kinds
    assert ("signal", "sqli_quote_punctuation") in kinds
    signal_event = next(event for event in events
                        if event["event_type"] == "signal"
                        and event["rule"] == "sqli_quote_punctuation")
    assert signal_event["signal_direction"] == "app_to_network"
    assert signal_event["source_event_id"].startswith("app-")
    assert signal_event["executed"] is True

    # Reset the app-tier network-signal state; then a benign request passes.
    assert _request(app_url + "/__app/reset", method="POST", token=TOKEN,
                    payload={})[0] == 200
    status, body = _request(app_url + "/rest/products/search?q=apple")
    assert status == 200 and body["path"].endswith("q=apple")


def test_app_defender_accepts_network_signal_and_restricts_ip(servers):
    status, _ = _request(
        servers["app_url"] + "/__app/network-signal",
        method="POST", token=TOKEN,
        payload={"client_ip": "127.0.0.1", "action": "block_ip",
                 "rule": "request_burst", "source_event_id": "net-1"})
    assert status == 200
    status, body = _request(servers["app_url"] + "/rest/products/search?q=a")
    assert status == 403
    assert body["error"] == "network_restricted"
    status, body = _request(
        servers["app_url"] + "/__app/reset", method="POST", token=TOKEN,
        payload={})
    assert status == 200 and body["reset"] is True
    assert _request(servers["app_url"] + "/rest/products/search?q=a")[0] == 200


def test_proxy_network_burst_and_app_signal_connection(servers):
    proxy_url = servers["proxy_url"]
    for _ in range(2):
        assert _request(proxy_url + "/rest/products/search?q=a")[0] == 200
    # Third request crosses burst_limit=3 and triggers throttle for subsequent.
    assert _request(proxy_url + "/rest/products/search?q=a")[0] == 200
    status, body = _request(proxy_url + "/rest/products/search?q=a")
    assert status == 429 and body["error"] == "rate_limited"
    events = [validate_event(json.loads(line))
              for line in servers["network_log"].read_text().splitlines()]
    assert any(e["event_type"] == "detection" and
               e["action"] == "throttle" for e in events)
    assert any(e["event_type"] == "signal" and
               e["signal_direction"] == "network_to_application" and
               e["executed"] is True for e in events)

    # Reset and exercise app->network connection via the control signal.
    assert _request(proxy_url + "/__lab/reset", method="POST", token=TOKEN,
                    payload={})[0] == 200
    status, body = _request(
        proxy_url + "/__lab/app-signal", method="POST", token=TOKEN,
        payload={"client_ip": "127.0.0.1", "rule": "sqli_quote_punctuation",
                 "severity": "high", "source_event_id": "app-xyz",
                 "method": "GET", "path": "/rest/products/search"})
    assert status == 200
    assert body["decision"]["action"] == "block_ip"
    assert _request(proxy_url + "/rest/products/search?q=a")[0] == 403
    events = [validate_event(json.loads(line))
              for line in servers["network_log"].read_text().splitlines()]
    assert any(e["event_type"] == "signal" and
               e["signal_direction"] == "app_to_network" and
               e["source_event_id"] == "app-xyz" for e in events)
    assert any(e["event_type"] == "detection" and
               e["rule"] == "application_signal_escalation" for e in events)


def test_sql_attack_is_blocked_by_app_tier_through_proxy(servers):
    status, body = _request(
        servers["proxy_url"] + "/rest/products/search?q=%27%29%29--")
    assert status == 403
    assert body["error"] == "blocked_application_attack"
    # App signal auto-escalates to network block for the next request.
    status, body = _request(servers["proxy_url"] + "/rest/products/search?q=a")
    assert status == 403 and body["error"] == "blocked_ip"


def test_soc_correlates_cross_layer_incident(servers):
    _request(servers["proxy_url"] + "/rest/products/search?q=%27%29%29--")
    report = report_from_files(servers["network_log"], servers["app_log"])
    summary = report["summary"]
    assert summary["events"] >= 3
    assert summary["incidents"] == 1
    incident = report["incidents"][0]
    assert incident["status"] == "contained"
    assert incident["cross_layer"] is True
    assert set(incident["layers"]) == {"network", "application"}
    assert "sqli_quote_punctuation" in incident["rules"]
    assert report["summary"]["containment_actions"]
