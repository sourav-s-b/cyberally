"""Application-tier defender for the isolated OWASP lab.

Sits between the network proxy and Juice Shop on ``app_net``.  Unlike the
network-tier proxy policy, this component inspects decoded HTTP paths, query
strings, headers and bodies and applies application-aware rules (SQL injection
payloads, XSS payloads, malformed bearer tokens and object-reference abuse).

When it blocks an application attack it emits a structured defense event and
sends a threat signal to the network-tier proxy's ``/__lab/app-signal`` control
endpoint.  It also accepts network-tier signals at ``/__app/network-signal``
so the two tiers are connected in both directions.

Only defense metadata is logged; raw request bodies and Authorization values
are never stored in event logs.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import unquote_plus, urlsplit

try:
    from .defense_events import (DefenseEventLog, make_event, new_event_id,
                                 sanitize_path)
except ImportError:  # flat Docker image / script execution
    from defense_events import (DefenseEventLog, make_event, new_event_id,
                                sanitize_path)

HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host",
    "content-length", "accept-encoding",
})

SQLI_PATTERNS = (
    ("sqli_quote_punctuation", re.compile(
        r"(?i)['\"]\s*(?:\)|;|--|\bor\b|\band\b)")),
    ("sqli_union_select", re.compile(r"(?i)\bunion\s+select\b")),
    ("sqli_tautology", re.compile(r"(?i)\bor\s+1\s*=\s*1\b")),
    ("sqli_time_based", re.compile(
        r"(?i)\b(?:sleep|benchmark|pg_sleep)\s*\(")),
    ("sqli_schema_probe", re.compile(r"(?i)\binformation_schema\b")),
)
XSS_PATTERNS = (
    ("xss_script_tag", re.compile(r"(?i)<\s*script\b")),
    ("xss_script_close", re.compile(r"(?i)<\s*/\s*script\s*>")),
    ("xss_javascript_uri", re.compile(r"(?i)javascript\s*:")),
    ("xss_event_handler", re.compile(
        r"(?i)\bon(?:error|load|click|mouseover)\s*=")),
    ("xss_svg", re.compile(r"(?i)<\s*svg\b")),
    ("xss_cookie_access", re.compile(r"(?i)document\s*\.\s*cookie")),
)
USER_OBJECT_RE = re.compile(r"^/api/Users/([0-9]+)(?:/|$)")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _bearer_token(headers: Mapping[str, str]) -> str | None:
    value = None
    for key, item in headers.items():
        if str(key).lower() == "authorization":
            value = str(item)
            break
    if not value:
        return None
    if value.lower().startswith("bearer "):
        return value[7:].strip()
    return value.strip()


def _jwt_claim_id(token: str) -> str | None:
    parts = token.split(".")
    if len(parts) != 3:
        return None
    try:
        padded = parts[1] + "=" * (-len(parts[1]) % 4)
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
        payload = json.loads(raw.decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    for key in ("id", "sub", "userId"):
        if key in payload and payload[key] is not None:
            return str(payload[key])
    data = payload.get("data")
    if isinstance(data, dict):
        for key in ("id", "userId"):
            if key in data and data[key] is not None:
                return str(data[key])
    return None


def _decoded_text(text: str | None) -> str:
    if not text:
        return ""
    return unquote_plus(str(text))


def inspect_request(*, method: str, path: str, headers: Mapping[str, str],
                    body: str | None = None) -> list[dict]:
    """Return all application-layer detections for one request."""
    raw_path = str(path or "/")
    split = urlsplit(raw_path)
    decoded_path = _decoded_text(split.path)
    decoded_query = _decoded_text(split.query)
    decoded_body = _decoded_text(body)
    haystacks = {
        "path": decoded_path,
        "query": decoded_query,
        "body": decoded_body,
    }
    detections: list[dict] = []

    for rule, pattern in SQLI_PATTERNS:
        for location, text in haystacks.items():
            if text and pattern.search(text):
                detections.append({
                    "rule": rule,
                    "severity": "high",
                    "location": location,
                })
                break

    for rule, pattern in XSS_PATTERNS:
        for location, text in haystacks.items():
            if text and pattern.search(text):
                detections.append({
                    "rule": rule,
                    "severity": "high",
                    "location": location,
                })
                break

    match = USER_OBJECT_RE.match(decoded_path)
    if match and method.upper() in {"GET", "DELETE", "PUT", "PATCH"}:
        token = _bearer_token(headers)
        target_id = match.group(1)
        if not token:
            detections.append({
                "rule": "unauthenticated_object_access",
                "severity": "high",
                "location": "path",
                "target_id": target_id,
            })
        elif token.count(".") != 2:
            detections.append({
                "rule": "malformed_bearer",
                "severity": "medium",
                "location": "header",
                "target_id": target_id,
            })
        else:
            claim_id = _jwt_claim_id(token)
            if claim_id is None:
                detections.append({
                    "rule": "unverified_object_access",
                    "severity": "medium",
                    "location": "path",
                    "target_id": target_id,
                })
            elif claim_id != target_id:
                detections.append({
                    "rule": "idor_cross_user_access",
                    "severity": "high",
                    "location": "path",
                    "target_id": target_id,
                    "claimed_id": claim_id,
                })

    token = _bearer_token(headers)
    if token and token.count(".") != 2:
        detections.append({
            "rule": "malformed_bearer",
            "severity": "medium",
            "location": "header",
        })

    # De-duplicate repeated rules while keeping the first occurrence.
    unique = []
    seen = set()
    for item in detections:
        key = (item["rule"], item.get("location"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


class AppDefenderState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.restricted_ips: dict[str, list[dict]] = {}
        self.network_signals: list[dict] = []
        self.detections: list[dict] = []
        self.blocked_requests = 0

    def record_network_signal(self, signal: Mapping[str, Any]) -> dict:
        ip = str(signal.get("client_ip") or "")
        if not ip:
            raise ValueError("network signal needs client_ip")
        entry = dict(signal)
        action = str(signal.get("action") or "")
        restricted = action in {"block_ip", "block_request"}
        with self.lock:
            self.network_signals.append(entry)
            # Hard-restrict only on explicit block actions. Throttles remain a
            # network-tier rate control; we record them for correlation but do
            # not convert them into app-tier 403s.
            if restricted:
                self.restricted_ips.setdefault(ip, []).append(entry)
        return {"client_ip": ip, "network_restricted": restricted,
                "signal_count": len(self.network_signals)}

    def record_detection(self, detection: dict) -> None:
        with self.lock:
            self.detections.append(detection)
            self.blocked_requests += 1

    def is_restricted(self, ip: str) -> bool:
        with self.lock:
            return ip in self.restricted_ips

    def reset(self) -> dict:
        with self.lock:
            self.restricted_ips.clear()
            self.network_signals.clear()
            self.detections.clear()
            self.blocked_requests = 0
        return {"reset": True}

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "restricted_ips": sorted(self.restricted_ips),
                "network_signal_count": len(self.network_signals),
                "detection_count": len(self.detections),
                "blocked_requests": self.blocked_requests,
                "recent_detections": self.detections[-10:],
            }


def _post_json(url: str, payload: Mapping[str, Any], *,
               control_token: str | None = None,
               timeout: float = 3.0) -> dict:
    headers = {"Content-Type": "application/json"}
    if control_token:
        headers["X-Lab-Control-Token"] = control_token
    request = urllib.request.Request(
        url, data=json.dumps(dict(payload)).encode("utf-8"),
        headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", "replace")
            try:
                body = json.loads(raw or "{}")
            except ValueError:
                body = {"raw": raw}
            return {"delivered": True, "status": response.status,
                    "body": body}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        return {"delivered": False, "status": exc.code,
                "error": raw[:300]}
    except Exception as exc:  # network failure must not crash the request path
        return {"delivered": False, "error": f"{type(exc).__name__}: {exc}"}


def create_server(listen_host: str, listen_port: int, *, upstream: str,
                  log_path: str | Path | None = None,
                  access_log_path: str | Path | None = None,
                  control_token: str | None = None,
                  network_url: str | None = None,
                  network_control_token: str | None = None,
                  state: AppDefenderState | None = None,
                  signal_sender: Callable[[dict], dict] | None = None,
                  timeout: float = 10.0) -> ThreadingHTTPServer:
    upstream = upstream.rstrip("/")
    state = state or AppDefenderState()
    event_log = DefenseEventLog(log_path)
    defense_lock = threading.Lock()
    timeout = float(timeout)
    control_token = control_token
    network_control_token = network_control_token or control_token

    if signal_sender is None:
        def signal_sender(payload: dict) -> dict:
            if not network_url:
                return {"delivered": False,
                        "error": "network_url not configured"}
            return _post_json(
                network_url.rstrip("/") + "/__lab/app-signal", payload,
                control_token=network_control_token, timeout=3.0)

    def emit(event: dict) -> dict:
        with defense_lock:
            return event_log.write(event)

    def append_access(row: dict) -> None:
        if not access_log_path:
            return
        path = Path(access_log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with defense_lock, path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "CyberallyAppDefender/1.0"

        def log_message(self, fmt, *args):
            return

        def _json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _admin(self, path: str) -> bool:
            if path == "/__app/health" and self.command == "GET":
                self._json(200, {"ok": True})
                return True
            if not path.startswith("/__app/"):
                return False
            if control_token:
                if self.headers.get("X-Lab-Control-Token") != control_token:
                    self._json(403, {"error": "missing/invalid control token"})
                    return True
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw.decode("utf-8") or "{}")
            except ValueError:
                self._json(400, {"error": "invalid JSON body"})
                return True
            try:
                if path == "/__app/network-signal":
                    result = state.record_network_signal(body)
                    emit(make_event(
                        layer="application", component="app_defender",
                        event_type="signal",
                        client_ip=str(body.get("client_ip") or ""),
                        rule=str(body.get("rule") or "network_signal"),
                        severity=str(body.get("severity") or "medium"),
                        action=str(body.get("action") or ""),
                        executed=True,
                        source_event_id=body.get("source_event_id"),
                        signal_direction="network_to_application",
                        target_layer="network",
                        evidence={
                            "received_by": "app_defender",
                            "network_action": body.get("action"),
                            "network_rule": body.get("rule"),
                        },
                    ))
                elif path == "/__app/status":
                    result = state.snapshot()
                elif path == "/__app/reset":
                    result = state.reset()
                else:
                    self._json(404, {"error": "unknown control endpoint"})
                    return True
            except (KeyError, TypeError, ValueError) as exc:
                self._json(400, {"error": str(exc)})
                return True
            self._json(200, result)
            return True

        def _client_ip(self) -> str:
            forwarded = self.headers.get("X-Forwarded-For")
            if forwarded:
                return forwarded.split(",", 1)[0].strip()
            ip = self.client_address[0]
            if ip.startswith("::ffff:"):
                ip = ip[7:]
            return ip

        def _handle(self) -> None:
            path = urlsplit(self.path).path
            if self._admin(path):
                return
            client_ip = self._client_ip()
            body_bytes = b""
            if self.command in {"POST", "PUT", "PATCH", "DELETE"}:
                length = int(self.headers.get("Content-Length", "0") or 0)
                body_bytes = self.rfile.read(length) if length else b""
            body_text = body_bytes.decode("utf-8", "replace")
            request_headers = {k: v for k, v in self.headers.items()}

            if state.is_restricted(client_ip):
                event = make_event(
                    layer="application", component="app_defender",
                    event_type="detection", client_ip=client_ip,
                    method=self.command, path=self.path, status=403,
                    rule="network_restricted_ip", severity="high",
                    action="block_request", executed=True,
                    evidence={"upstream_contacted": False,
                              "reason": "network tier marked source restricted"},
                )
                emit(event)
                state.record_detection({
                    "rule": "network_restricted_ip",
                    "client_ip": client_ip,
                    "event_id": event["event_id"],
                })
                self._json(403, {"error": "network_restricted",
                                 "rule": "network_restricted_ip",
                                 "event_id": event["event_id"]})
                return

            detections = inspect_request(
                method=self.command, path=self.path,
                headers=request_headers, body=body_text)
            if detections:
                primary = detections[0]
                event_id = new_event_id("app")
                event = make_event(
                    layer="application", component="app_defender",
                    event_type="detection", client_ip=client_ip,
                    method=self.command, path=self.path, status=403,
                    rule=primary["rule"], severity=primary["severity"],
                    action="block_request", executed=True,
                    event_id=event_id,
                    evidence={
                        "rules": [d["rule"] for d in detections],
                        "locations": [d.get("location") for d in detections],
                        "upstream_contacted": False,
                    },
                )
                emit(event)
                signal = {
                    "client_ip": client_ip,
                    "rule": primary["rule"],
                    "severity": primary["severity"],
                    "source_event_id": event_id,
                    "method": self.command,
                    "path": sanitize_path(self.path),
                    "action": "block_request",
                }
                result = signal_sender(signal)
                emit(make_event(
                    layer="application", component="app_defender",
                    event_type="signal", client_ip=client_ip,
                    method=self.command, path=self.path, status=None,
                    rule=primary["rule"], severity=primary["severity"],
                    action="block_request",
                    executed=bool(result.get("delivered")),
                    source_event_id=event_id,
                    signal_direction="app_to_network",
                    target_layer="network",
                    evidence=result,
                ))
                state.record_detection({
                    "rule": primary["rule"],
                    "client_ip": client_ip,
                    "event_id": event_id,
                    "source_event_id": event_id,
                })
                self._json(403, {
                    "error": "blocked_application_attack",
                    "rule": primary["rule"],
                    "event_id": event_id,
                })
                return

            forward_headers = {
                k: v for k, v in self.headers.items()
                if k.lower() not in HOP_BY_HOP
                and k.lower() != "x-forwarded-for"
            }
            forward_headers["X-Forwarded-For"] = client_ip
            request = urllib.request.Request(
                upstream + self.path,
                data=body_bytes if body_bytes else None,
                headers=forward_headers, method=self.command)
            started = datetime.now(timezone.utc)
            try:
                with urllib.request.urlopen(request, timeout=timeout) as resp:
                    body = resp.read()
                    status = resp.status
                    headers = list(resp.headers.items())
            except urllib.error.HTTPError as exc:
                body = exc.read()
                status = exc.code
                headers = list((exc.headers or {}).items())
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                body = json.dumps({
                    "error": "upstream unavailable",
                    "detail": str(exc),
                }).encode("utf-8")
                status = 502
                headers = [("Content-Type", "application/json")]
            duration_ms = round(
                (datetime.now(timezone.utc) - started).total_seconds() * 1000.0,
                3)
            append_access({
                "timestamp": _utc_now_iso(),
                "client_ip": client_ip,
                "method": self.command,
                "path": sanitize_path(self.path),
                "status": status,
                "duration_ms": duration_ms,
            })
            self.send_response(status)
            for key, value in headers:
                if key.lower() in HOP_BY_HOP or key.lower() == "content-length":
                    continue
                if key.lower() in {"transfer-encoding", "connection"}:
                    continue
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = _handle
        do_HEAD = _handle
        do_POST = _handle
        do_PUT = _handle
        do_PATCH = _handle
        do_DELETE = _handle

    server = ThreadingHTTPServer((listen_host, listen_port), Handler)
    server.defense_state = state  # type: ignore[attr-defined]
    server.event_log = event_log  # type: ignore[attr-defined]
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", default="127.0.0.1:8080")
    parser.add_argument("--upstream", default="http://juice-shop:3000")
    parser.add_argument("--log", default="runs/app_events.jsonl")
    parser.add_argument("--access-log", default=None)
    parser.add_argument("--control-token", default=None)
    parser.add_argument("--network-url", default=None,
                        help="network proxy base URL for app->network signals")
    parser.add_argument("--network-control-token", default=None)
    args = parser.parse_args(argv)
    host, _, port = args.listen.rpartition(":")
    server = create_server(
        host or "127.0.0.1", int(port), upstream=args.upstream,
        log_path=args.log, access_log_path=args.access_log,
        control_token=args.control_token, network_url=args.network_url,
        network_control_token=args.network_control_token)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
