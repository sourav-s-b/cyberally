"""Small stdlib HTTP reverse proxy with allow-listed lab actuators.

It gives the real lab a real, testable place for D9 actions that do not need
Docker: ``block_ip``, ``revoke_session`` and ``throttle``. It also emits the
D8 ``proxy_access`` JSONL telemetry used by the lab telemetry producer.

Admin endpoints live under ``/__lab/`` and are protected by an optional
``--control-token`` (sent as ``X-Lab-Control-Token``). Never expose this proxy
outside loopback/private lab networking.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

try:
    from .defense_events import (DefenseEventLog, make_event, new_event_id,
                                 sanitize_path)
    from .network_defender import NetworkDefender, NetworkDefenderConfig
except ImportError:  # flat Docker image / script execution
    from defense_events import (DefenseEventLog, make_event, new_event_id,
                                sanitize_path)
    from network_defender import NetworkDefender, NetworkDefenderConfig

HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host",
    "content-length", "accept-encoding",
})


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ProxyState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.blocked_ips: set[str] = set()
        self.revoked_tokens: set[str] = set()
        self.throttles: dict[str, dict[str, Any]] = {}
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def block(self, ip: str) -> dict:
        with self.lock:
            self.blocked_ips.add(ip)
        return {"ip": ip, "blocked": True}

    def unblock(self, ip: str) -> dict:
        with self.lock:
            self.blocked_ips.discard(ip)
        return {"ip": ip, "blocked": False}

    def revoke(self, token: str) -> dict:
        with self.lock:
            self.revoked_tokens.add(token)
        return {"revoked": True}

    def unrevoke(self, token: str) -> dict:
        with self.lock:
            self.revoked_tokens.discard(token)
        return {"revoked": False}

    def throttle(self, ip: str, *, limit: int = 0, window_s: float = 60.0) -> dict:
        if limit < 0 or window_s <= 0:
            raise ValueError("limit must be >= 0 and window_s > 0")
        with self.lock:
            self.throttles[ip] = {"limit": int(limit), "window_s": float(window_s)}
            self._hits[ip].clear()
        return {"ip": ip, "throttled": True, "limit": limit, "window_s": window_s}

    def unthrottle(self, ip: str) -> dict:
        with self.lock:
            self.throttles.pop(ip, None)
            self._hits.pop(ip, None)
        return {"ip": ip, "throttled": False}

    def reset(self) -> dict:
        with self.lock:
            self.blocked_ips.clear()
            self.revoked_tokens.clear()
            self.throttles.clear()
            self._hits.clear()
        return {"reset": True}

    def check_request(self, ip: str, token: str | None) -> tuple[int | None, str | None]:
        with self.lock:
            if ip in self.blocked_ips:
                return 403, "blocked_ip"
            if token and token in self.revoked_tokens:
                return 401, "revoked_session"
            rule = self.throttles.get(ip)
            if rule is not None:
                limit = rule["limit"]
                if limit == 0:
                    return 429, "throttled"
                now = time.monotonic()
                hits = self._hits[ip]
                while hits and now - hits[0] > rule["window_s"]:
                    hits.popleft()
                if len(hits) >= limit:
                    return 429, "rate_limited"
                hits.append(now)
        return None, None

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "blocked_ips": sorted(self.blocked_ips),
                "revoked_token_count": len(self.revoked_tokens),
                "throttled_ips": sorted(self.throttles),
            }


def _token_from_headers(headers) -> str | None:
    value = headers.get("Authorization") or headers.get("authorization")
    if not value:
        return None
    if value.lower().startswith("bearer "):
        return value[7:].strip()
    return value.strip()


def _validate_ip(value: str) -> str:
    try:
        return str(ipaddress.ip_address(str(value)))
    except ValueError as exc:
        raise ValueError(f"invalid IP address {value!r}") from exc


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
    except Exception as exc:
        return {"delivered": False, "error": f"{type(exc).__name__}: {exc}"}


def create_server(listen_host: str, listen_port: int, *, upstream: str,
                  log_path: str | Path | None = None,
                  control_token: str | None = None,
                  state: ProxyState | None = None,
                  defense_log_path: str | Path | None = None,
                  network_defender: NetworkDefender | None = None,
                  app_defender_url: str | None = None,
                  app_control_token: str | None = None,
                  app_signal_sender: Callable[[dict], dict] | None = None
                  ) -> ThreadingHTTPServer:
    upstream = upstream.rstrip("/")
    state = state or ProxyState()
    log_file_path = Path(log_path) if log_path else None
    log_lock = threading.Lock()
    defense_log = DefenseEventLog(defense_log_path)
    defense_lock = threading.Lock()

    def emit(row: dict) -> None:
        if log_file_path is None:
            return
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        with log_lock:
            with log_file_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")

    def emit_defense(event: dict) -> dict:
        with defense_lock:
            return defense_log.write(event)

    if app_signal_sender is None:
        def app_signal_sender(payload: dict) -> dict:
            if not app_defender_url:
                return {"delivered": False,
                        "error": "app_defender_url not configured"}
            return _post_json(
                app_defender_url.rstrip("/") + "/__app/network-signal",
                payload, control_token=app_control_token, timeout=3.0)

    def apply_network_decision(decision: dict, *, client_ip: str,
                               method: str, path: str, status: int | None,
                               source_event_id: str | None = None
                               ) -> tuple[dict, dict]:
        event_id = new_event_id("net")
        evidence = dict(decision.get("evidence") or {})
        if decision["action"] == "block_ip":
            enforcement = state.block(client_ip)
        elif decision["action"] == "throttle":
            limit = int(evidence.get("throttle_limit", 5))
            window_s = float(evidence.get("throttle_window_s", 10.0))
            enforcement = state.throttle(
                client_ip, limit=limit, window_s=window_s)
            # The request that triggered this decision already consumed one slot;
            # seed the hit window so the next request is rate-limited immediately
            # when limit is exhausted.
            if limit > 0:
                with state.lock:
                    hits = state._hits[client_ip]
                    if not hits:
                        hits.append(time.monotonic())
        else:
            enforcement = {"action": decision["action"], "enforced": False}
        evidence["enforcement"] = enforcement
        event = make_event(
            layer="network", component="proxy", event_type="detection",
            client_ip=client_ip, method=method, path=path, status=status,
            rule=decision["rule"], severity=decision["severity"],
            action=decision["action"], executed=True, event_id=event_id,
            source_event_id=source_event_id, evidence=evidence)
        emit_defense(event)
        signal_payload = {
            "client_ip": client_ip,
            "action": decision["action"],
            "rule": decision["rule"],
            "severity": decision["severity"],
            "source_event_id": event_id,
            "method": method,
            "path": sanitize_path(path),
        }
        signal_result = app_signal_sender(signal_payload)
        emit_defense(make_event(
            layer="network", component="proxy", event_type="signal",
            client_ip=client_ip, method=method, path=path, status=status,
            rule=decision["rule"], severity=decision["severity"],
            action=decision["action"],
            executed=bool(signal_result.get("delivered")),
            source_event_id=event_id,
            signal_direction="network_to_application",
            target_layer="application", evidence=signal_result))
        return event, signal_result

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "CyberallyLabProxy/1.0"

        def log_message(self, fmt, *args):  # keep test/CLI output quiet
            return

        def _json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _admin(self, path: str) -> bool:
            if not path.startswith("/__lab/"):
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
                if path == "/__lab/block":
                    result = state.block(str(body["ip"]))
                elif path == "/__lab/unblock":
                    ip = str(body["ip"])
                    result = state.unblock(ip)
                    if network_defender is not None:
                        network_defender.reset(ip)
                elif path == "/__lab/revoke":
                    result = state.revoke(str(body["token"]))
                elif path == "/__lab/unrevoke":
                    result = state.unrevoke(str(body["token"]))
                elif path == "/__lab/throttle":
                    result = state.throttle(
                        str(body["ip"]), limit=int(body.get("limit", 0)),
                        window_s=float(body.get("window_s", 60.0)))
                elif path == "/__lab/unthrottle":
                    ip = str(body["ip"])
                    result = state.unthrottle(ip)
                    if network_defender is not None:
                        network_defender.reset(ip)
                elif path == "/__lab/reset":
                    result = state.reset()
                    if network_defender is not None:
                        network_defender.reset()
                elif path == "/__lab/status":
                    result = state.snapshot()
                    if network_defender is not None:
                        result = {**result,
                                  "network_defender": network_defender.snapshot()}
                elif path == "/__lab/app-signal":
                    client_ip = _validate_ip(str(body["client_ip"]))
                    decision = None
                    if network_defender is not None:
                        decision = network_defender.on_app_signal(
                            {**body, "client_ip": client_ip})
                    signal_event_id = new_event_id("sig")
                    emit_defense(make_event(
                        layer="network", component="proxy",
                        event_type="signal", client_ip=client_ip,
                        method=str(body.get("method") or "ANY"),
                        path=str(body.get("path") or "/"),
                        rule=str(body.get("rule") or "application_detection"),
                        severity=str(body.get("severity") or "high"),
                        action=(decision or {}).get("action")
                        or body.get("action"),
                        executed=bool(decision),
                        event_id=signal_event_id,
                        source_event_id=body.get("source_event_id"),
                        signal_direction="app_to_network",
                        target_layer="network",
                        evidence={
                            "received_by": "proxy",
                            "app_action": body.get("action"),
                            "decision": decision,
                        }))
                    result = {
                        "received": True,
                        "client_ip": client_ip,
                        "signal_event_id": signal_event_id,
                        "decision": decision,
                    }
                    if decision is not None:
                        network_event, signal_result = apply_network_decision(
                            decision, client_ip=client_ip,
                            method=str(body.get("method") or "ANY"),
                            path=str(body.get("path") or "/"),
                            status=403,
                            source_event_id=body.get("source_event_id"))
                        result["network_event_id"] = network_event["event_id"]
                        result["network_signal"] = signal_result
                else:
                    self._json(404, {"error": "unknown control endpoint"})
                    return True
            except (KeyError, TypeError, ValueError) as exc:
                self._json(400, {"error": str(exc)})
                return True
            self._json(200, result)
            return True

        def _handle(self) -> None:
            if self._admin(self.path):
                return
            started = time.perf_counter()
            client_ip = self.client_address[0]
            if client_ip.startswith("::ffff:"):
                client_ip = client_ip[7:]
            token = _token_from_headers(self.headers)
            blocked_status, reason = state.check_request(client_ip, token)
            if blocked_status is not None:
                row = {
                    "timestamp": utc_now_iso(), "event": "access",
                    "client_ip": client_ip, "method": self.command,
                    "path": self.path, "status": blocked_status,
                    "upstream_status": None, "duration_ms": 0.0,
                    "reason": reason,
                }
                emit(row)
                self._json(blocked_status, {"error": reason})
                return
            length = int(self.headers.get("Content-Length", "0") or 0)
            data = self.rfile.read(length) if length else None
            forward_headers = {
                k: v for k, v in self.headers.items()
                if k.lower() not in HOP_BY_HOP
                and k.lower() != "x-forwarded-for"
            }
            forward_headers["X-Forwarded-For"] = client_ip
            request = urllib.request.Request(
                upstream + self.path, data=data, headers=forward_headers,
                method=self.command)
            try:
                with urllib.request.urlopen(request, timeout=10) as resp:
                    body = resp.read()
                    status = resp.status
                    headers = resp.headers.items()
                    upstream_status = status
            except urllib.error.HTTPError as exc:
                body = exc.read()
                status = exc.code
                headers = (exc.headers or {}).items()
                upstream_status = exc.code
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                body = json.dumps({"error": "upstream unavailable",
                                   "detail": str(exc)}).encode("utf-8")
                status = 502
                headers = [("Content-Type", "application/json")]
                upstream_status = None
            if network_defender is not None:
                decision = network_defender.observe(
                    client_ip, method=self.command, path=self.path,
                    status=status)
                if decision is not None:
                    apply_network_decision(
                        decision, client_ip=client_ip, method=self.command,
                        path=self.path, status=status)
            duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
            emit({
                "timestamp": utc_now_iso(), "event": "access",
                "client_ip": client_ip, "method": self.command,
                "path": self.path, "status": status,
                "upstream_status": upstream_status,
                "duration_ms": duration_ms,
            })
            self.send_response(status)
            for key, value in headers:
                if key.lower() in HOP_BY_HOP or key.lower() == "content-length":
                    continue
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = _handle
        do_POST = _handle
        do_PUT = _handle
        do_PATCH = _handle
        do_DELETE = _handle
        do_HEAD = _handle

    return ThreadingHTTPServer((listen_host, listen_port), Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", default="127.0.0.1:8080")
    parser.add_argument("--upstream", default="http://127.0.0.1:3000")
    parser.add_argument("--log", default="runs/lab_proxy.jsonl")
    parser.add_argument("--control-token", default=None)
    parser.add_argument("--network-defense", action="store_true",
                        help="enable network-tier burst/scan/signal policy")
    parser.add_argument("--defense-log", default=None)
    parser.add_argument("--app-defender-url", default=None)
    parser.add_argument("--app-control-token", default=None)
    parser.add_argument("--burst-limit", type=int, default=20)
    parser.add_argument("--burst-window-s", type=float, default=10.0)
    parser.add_argument("--throttle-limit", type=int, default=5)
    parser.add_argument("--error-limit", type=int, default=10)
    parser.add_argument("--scan-limit", type=int, default=8)
    parser.add_argument("--app-signal-threshold", type=int, default=1)
    args = parser.parse_args(argv)
    host, _, port = args.listen.rpartition(":")
    host = host or "127.0.0.1"
    defender = None
    if args.network_defense:
        defender = NetworkDefender(NetworkDefenderConfig(
            burst_limit=args.burst_limit,
            burst_window_s=args.burst_window_s,
            throttle_limit=args.throttle_limit,
            error_limit=args.error_limit,
            scan_unique_paths=args.scan_limit,
            app_signal_threshold=args.app_signal_threshold))
    server = create_server(
        host, int(port), upstream=args.upstream, log_path=args.log,
        control_token=args.control_token, defense_log_path=args.defense_log,
        network_defender=defender, app_defender_url=args.app_defender_url,
        app_control_token=args.app_control_token)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
