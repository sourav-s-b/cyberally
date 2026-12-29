"""D9 allow-listed lab actuators with append-only JSONL audit logging.

Actions are a closed allow-list. No shell command is built from user input:
Docker commands use fixed argv lists and a validated container name; proxy
actions call fixed admin endpoints. Failures are returned and logged as
failures, never swallowed or reported as success.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

ALLOWED_ACTIONS = frozenset({
    "monitor", "detect", "block_ip", "revoke_session", "throttle",
    "pause", "restart", "unpause",
})
READ_ONLY_ACTIONS = frozenset({"monitor", "detect"})
DESTRUCTIVE_ACTIONS = ALLOWED_ACTIONS - READ_ONLY_ACTIONS
CONTAINER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


def validate_ip(value: str) -> str:
    try:
        return str(ipaddress.ip_address(str(value)))
    except ValueError as exc:
        raise ValueError(f"invalid target IP address {value!r}") from exc


def validate_container(value: str) -> str:
    if not isinstance(value, str) or not CONTAINER_RE.fullmatch(value):
        raise ValueError(f"invalid container name {value!r}")
    return value


@dataclass(frozen=True)
class ActionRequest:
    action: str
    target: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.action not in ALLOWED_ACTIONS:
            raise ValueError(f"action {self.action!r} is not allow-listed")

    def target_for_log(self) -> str | None:
        if self.target is None:
            return None
        if self.action == "revoke_session":
            return f"sha256:{_token_digest(self.target)}"
        return self.target


class ProxyControlClient:
    """HTTP client for the allow-listed ``/__lab/*`` endpoints."""

    def __init__(self, base_url: str, *, control_token: str | None = None,
                 timeout: float = 5.0,
                 post: Callable[[str, dict, dict], tuple[int, dict]] | None = None):
        self.base_url = base_url.rstrip("/")
        self.control_token = control_token
        self.timeout = float(timeout)
        self._post = post or self._urllib_post

    def _urllib_post(self, url: str, payload: dict,
                     headers: dict) -> tuple[int, dict]:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json", **headers},
            method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8", "replace")
                return response.status, json.loads(raw or "{}")
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            try:
                body = json.loads(raw or "{}")
            except ValueError:
                body = {"error": raw}
            return exc.code, body

    def _call(self, endpoint: str, payload: dict) -> dict:
        headers = {}
        if self.control_token:
            headers["X-Lab-Control-Token"] = self.control_token
        status, body = self._post(self.base_url + endpoint, payload, headers)
        if status < 200 or status >= 300:
            raise RuntimeError(f"proxy control {endpoint} returned {status}: {body}")
        return body

    def block_ip(self, ip: str) -> dict:
        return self._call("/__lab/block", {"ip": ip})

    def revoke_session(self, token: str) -> dict:
        return self._call("/__lab/revoke", {"token": token})

    def throttle(self, ip: str, *, limit: int = 0,
                 window_s: float = 60.0) -> dict:
        return self._call("/__lab/throttle",
                          {"ip": ip, "limit": limit, "window_s": window_s})

    def unblock_ip(self, ip: str) -> dict:
        return self._call("/__lab/unblock", {"ip": ip})

    def status(self) -> dict:
        return self._call("/__lab/status", {})


class DockerBackend:
    """Fixed-argv Docker actuator backend (pause/unpause/restart)."""

    def __init__(self, container: str = "juice-shop",
                 run: Callable[..., Any] | None = None,
                 timeout: float = 30.0):
        self.container = validate_container(container)
        self.timeout = float(timeout)
        self._run = run or subprocess.run

    def _docker(self, verb: str) -> dict:
        cmd = ["docker", verb, self.container]
        proc = self._run(cmd, capture_output=True, text=True,
                         timeout=self.timeout)
        return {
            "command": cmd,
            "returncode": proc.returncode,
            "stdout": (proc.stdout or "").strip(),
            "stderr": (proc.stderr or "").strip(),
        }

    def pause(self) -> dict:
        return self._docker("pause")

    def unpause(self) -> dict:
        return self._docker("unpause")

    def restart(self) -> dict:
        return self._docker("restart")


class AuditLog:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None

    def write(self, row: dict) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")


class ActionExecutor:
    """Execute allow-listed actuators, gated by ``approve`` and fully logged."""

    def __init__(self, *, proxy: ProxyControlClient | None = None,
                 docker: DockerBackend | None = None,
                 audit: AuditLog | None = None,
                 container: str = "juice-shop",
                 approve: bool = False,
                 default_throttle_limit: int = 0,
                 default_throttle_window_s: float = 60.0):
        self.proxy = proxy
        self.docker = docker or DockerBackend(container)
        self.audit = audit or AuditLog(None)
        self.approve = bool(approve)
        self.default_throttle_limit = int(default_throttle_limit)
        self.default_throttle_window_s = float(default_throttle_window_s)

    def execute(self, request: ActionRequest | str, *,
                target: str | None = None,
                params: Mapping[str, Any] | None = None,
                approve: bool | None = None) -> dict:
        started = time.perf_counter()
        timestamp = utc_now_iso()
        try:
            if isinstance(request, str):
                request = ActionRequest(request, target, dict(params or {}))
        except ValueError as exc:
            row = {
                "schema_version": "lab-action-v1",
                "timestamp": timestamp,
                "action": request if isinstance(request, str) else str(request),
                "target": target,
                "approved": bool(self.approve if approve is None else approve),
                "executed": False,
                "ok": False,
                "backend": None,
                "detail": None,
                "error": str(exc),
                "duration_ms": 0.0,
            }
            self.audit.write(row)
            return row

        approved = self.approve if approve is None else bool(approve)
        row = {
            "schema_version": "lab-action-v1",
            "timestamp": timestamp,
            "action": request.action,
            "target": request.target_for_log(),
            "approved": approved,
            "executed": False,
            "ok": False,
            "backend": None,
            "detail": None,
            "error": None,
            "duration_ms": 0.0,
        }
        try:
            if request.action in DESTRUCTIVE_ACTIONS and not approved:
                row["error"] = "approval required (--approve to execute)"
                return self._finish(row, started)
            if request.action in READ_ONLY_ACTIONS:
                row.update(executed=True, ok=True, backend="noop",
                           detail={"read_only": True})
                return self._finish(row, started)
            if request.action == "block_ip":
                ip = validate_ip(request.target)
                if self.proxy is None:
                    raise RuntimeError("no proxy control client configured")
                result = self.proxy.block_ip(ip)
                row.update(executed=True, ok=True, backend="proxy",
                           target=ip, detail=result)
            elif request.action == "revoke_session":
                token = request.target
                if not token:
                    raise ValueError("revoke_session needs a session token")
                if self.proxy is None:
                    raise RuntimeError("no proxy control client configured")
                result = self.proxy.revoke_session(token)
                row.update(executed=True, ok=True, backend="proxy",
                           detail=result)
            elif request.action == "throttle":
                ip = validate_ip(request.target)
                if self.proxy is None:
                    raise RuntimeError("no proxy control client configured")
                limit = int(request.params.get(
                    "limit", self.default_throttle_limit))
                window_s = float(request.params.get(
                    "window_s", self.default_throttle_window_s))
                result = self.proxy.throttle(ip, limit=limit, window_s=window_s)
                row.update(executed=True, ok=True, backend="proxy",
                           target=ip, detail=result)
            elif request.action in ("pause", "unpause", "restart"):
                result = getattr(self.docker, request.action)()
                ok = result.get("returncode") == 0
                row.update(executed=ok, ok=ok, backend="docker",
                           detail=result)
                if not ok:
                    row["error"] = result.get("stderr") or "docker action failed"
        except Exception as exc:  # recorded as failure, never hidden
            row["ok"] = False
            row["error"] = f"{type(exc).__name__}: {exc}"
        return self._finish(row, started)

    def _finish(self, row: dict, started: float) -> dict:
        row["duration_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        self.audit.write(row)
        return row


def parse_action_line(line: str) -> ActionRequest:
    """Parse one compact policy line like ``block_ip 203.0.113.10``."""
    parts = line.strip().split()
    if not parts:
        raise ValueError("empty action line")
    action = parts[0]
    target = parts[1] if len(parts) > 1 else None
    params: dict[str, str] = {}
    for token in parts[2:]:
        key, sep, value = token.partition("=")
        if not sep:
            raise ValueError(f"expected key=value parameter, got {token!r}")
        params[key] = value
    return ActionRequest(action, target, params)
