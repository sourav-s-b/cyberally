"""Deterministic OWASP Juice Shop twin environment.

The environment executes one Red action and one Blue action per tick. Red
success is represented in server-side observable log fields (HTTP status/path)
and in ground-truth evaluation state; Blue observations are derived only from
the sanitized log projection in ``observations.blue_observation``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .actions import BlueAction, RedAction
from .observations import blue_observation, red_observation
from .state import TwinState

DEFAULT_CLIENT_IP = "203.0.113.10"
DEFAULT_SESSION_TOKEN = "sess-user-1"
DEFAULT_SESSION_USER = "jim@juice-sh.op"
DEFAULT_ADMIN_TOKEN = "sess-admin-1"
DEFAULT_ADMIN_USER = "admin@juice-sh.op"


@dataclass
class StepResult:
    tick: int
    red: dict = field(default_factory=dict)
    blue: dict = field(default_factory=dict)
    blue_observation: dict = field(default_factory=dict)
    red_observation: dict = field(default_factory=dict)
    reward: float = 0.0


class OWASPJuiceShopEnv:
    """Small deterministic state machine for OWASP-lab action/observation tests."""

    def __init__(self, *, seed: int = 0):
        self.seed = int(seed)
        self.state = TwinState()
        self.state.reset_count = 0

    # ------------------------------------------------------------------ reset
    def reset(self) -> dict:
        self.state.reset()
        return self.blue_observation()

    # -------------------------------------------------------------- accessors
    def blue_observation(self) -> dict:
        return blue_observation(self.state)

    def red_observation(self, last_status: int | None = None,
                        last_outcome: dict | None = None) -> dict:
        return red_observation(self.state, last_status=last_status,
                               last_outcome=last_outcome)

    def ground_truth(self) -> dict:
        """Privileged evaluation labels. Never pass this to a policy."""
        s = self.state
        return {
            "tick": s.step_count,
            "web_server_up": s.web_server_up,
            "api_available": s.api_available,
            "database_available": s.database_available,
            "paused": s.paused,
            "authenticated": s.authenticated,
            "user_access": s.user_access,
            "admin_access": s.admin_access,
            "compromised": s.compromised,
            "attack_detected": s.attack_detected,
            "installed_xss_count": len(s.installed_xss),
            "active_session_count": len(s.sessions),
            "red_history": list(s.red_history),
            "blue_history": list(s.blue_history),
        }

    def _available(self) -> bool:
        s = self.state
        return s.web_server_up and not s.paused

    def _event(self, *, service: str, method: str, path: str, status: int,
               client_ip: str, event_kind: str = "http_request") -> None:
        self.state.add_event(service=service, method=method, path=path,
                             status=status, client_ip=client_ip,
                             event_kind=event_kind)

    # ------------------------------------------------------------------- step
    def step(self, red_action: RedAction | str | None = None,
             blue_action: BlueAction | str | None = None, *,
             actor_ip: str = DEFAULT_CLIENT_IP,
             session_token: str = DEFAULT_SESSION_TOKEN,
             admin_token: str = DEFAULT_ADMIN_TOKEN,
             red_context: dict[str, Any] | None = None,
             blue_context: dict[str, Any] | None = None) -> StepResult:
        red = self._step_red(red_action, actor_ip=actor_ip,
                             session_token=session_token,
                             admin_token=admin_token,
                             context=red_context or {})
        blue = self._step_blue(blue_action, actor_ip=actor_ip,
                               session_token=session_token,
                               context=blue_context or {})
        self.state.step_count += 1
        # A simple demo reward for a healthy service with no active compromise.
        healthy = (
            self.state.web_server_up
            and self.state.api_available
            and self.state.database_available
            and not self.state.paused
        )
        reward = (1.0 if healthy else 0.0) - (2.0 if self.state.compromised else 0.0)
        obs_b = self.blue_observation()
        obs_r = self.red_observation(
            last_status=red.get("status"),
            last_outcome={k: red.get(k) for k in ("action", "status", "success")},
        )
        return StepResult(
            tick=self.state.step_count,
            red=red,
            blue=blue,
            blue_observation=obs_b,
            red_observation=obs_r,
            reward=reward,
        )

    # ------------------------------------------------------------------- red
    def _step_red(self, action: RedAction | str | None, *,
                  actor_ip: str, session_token: str, admin_token: str,
                  context: dict) -> dict:
        s = self.state
        action_name = action.value if isinstance(action, RedAction) else (
            action or RedAction.NOOP.value)
        action_name = RedAction(action_name).value
        base = {"action": action_name, "tick": s.step_count}
        if action_name == RedAction.NOOP.value:
            return {**base, "status": 0, "success": False}

        # Defender-network responses happen before any application logic.
        if actor_ip in s.blocked_ips:
            self._event(service="proxy", method="ANY", path=f"/red/{action_name}",
                        status=403, client_ip=actor_ip,
                        event_kind="blocked_request")
            result = {**base, "status": 403, "success": False,
                      "reason": "blocked_ip"}
            s.red_history.append(result)
            return result
        if actor_ip in s.throttled_ips:
            self._event(service="proxy", method="ANY", path=f"/red/{action_name}",
                        status=429, client_ip=actor_ip,
                        event_kind="rate_limited")
            result = {**base, "status": 429, "success": False,
                      "reason": "throttled_ip"}
            s.red_history.append(result)
            return result
        if not self._available():
            self._event(service="web", method="ANY", path=f"/red/{action_name}",
                        status=503, client_ip=actor_ip,
                        event_kind="service_unavailable")
            result = {**base, "status": 503, "success": False,
                      "reason": "service_unavailable"}
            s.red_history.append(result)
            return result

        if action_name == RedAction.DISCOVER_APPLICATION.value:
            s.application_discovered = True
            self._event(service="web", method="GET", path="/", status=200,
                        client_ip=actor_ip)
            result = {**base, "status": 200, "success": True}
        elif action_name == RedAction.DISCOVER_API.value:
            if not s.api_available:
                self._event(service="api", method="GET", path="/api",
                            status=404, client_ip=actor_ip)
                result = {**base, "status": 404, "success": False}
            else:
                s.application_discovered = True
                s.api_discovered = True
                self._event(service="api", method="GET", path="/api",
                            status=200, client_ip=actor_ip)
                result = {**base, "status": 200, "success": True}
        elif action_name == RedAction.SQL_INJECTION.value:
            if s.api_available and s.sql_injection_exposed:
                self._event(service="api", method="GET",
                            path="/rest/products/search?q=zzzz_no_match",
                            status=200, client_ip=actor_ip)
                self._event(service="api", method="GET",
                            path="/rest/products/search?q=%27%29%29--",
                            status=200, client_ip=actor_ip)
                s.compromised = True
                s.attack_detected = True
                result = {**base, "status": 200, "success": True,
                          "control_rows": 0, "probe_rows": 56}
            else:
                self._event(service="api", method="GET",
                            path="/rest/products/search?q=zzzz_no_match",
                            status=200, client_ip=actor_ip)
                self._event(service="api", method="GET",
                            path="/rest/products/search?q=%27%29%29--",
                            status=500, client_ip=actor_ip)
                result = {**base, "status": 500, "success": False}
        elif action_name == RedAction.BROKEN_AUTHENTICATION.value:
            self._event(service="api", method="POST", path="/rest/user/login",
                        status=401, client_ip=actor_ip)
            if s.broken_auth_exposed and context.get("admin_password", "admin123"):
                s.authenticated = True
                s.user_access = True
                s.admin_access = True
                s.sessions[admin_token] = {
                    "user": DEFAULT_ADMIN_USER, "role": "admin",
                    "ip": actor_ip,
                }
                self._event(service="api", method="POST",
                            path="/rest/user/login", status=200,
                            client_ip=actor_ip)
                s.compromised = True
                s.attack_detected = True
                result = {**base, "status": 200, "success": True,
                          "token": admin_token}
            else:
                self._event(service="api", method="POST",
                            path="/rest/user/login", status=401,
                            client_ip=actor_ip)
                result = {**base, "status": 401, "success": False}
        elif action_name == RedAction.IDOR.value:
            token = context.get("session_token", session_token)
            session = s.sessions.get(token)
            if session and token not in s.revoked_sessions and s.idor_exposed:
                self._event(service="api", method="GET", path="/api/Users/2",
                            status=200, client_ip=actor_ip)
                self._event(service="api", method="GET", path="/api/Users/1",
                            status=200, client_ip=actor_ip)
                s.compromised = True
                s.attack_detected = True
                result = {**base, "status": 200, "success": True}
            else:
                self._event(service="api", method="GET", path="/api/Users/2",
                            status=401, client_ip=actor_ip)
                result = {**base, "status": 401, "success": False}
        elif action_name == RedAction.XSS.value:
            if s.xss_exposed:
                marker = context.get("xss_marker", "D6_XSS_MARKER")
                s.installed_xss.append({"marker": marker,
                                        "tick": s.step_count})
                self._event(service="api", method="PUT",
                            path="/rest/products/1/reviews", status=201,
                            client_ip=actor_ip)
                self._event(service="api", method="GET",
                            path="/rest/products/1/reviews", status=200,
                            client_ip=actor_ip)
                s.compromised = True
                s.attack_detected = True
                result = {**base, "status": 201, "success": True}
            else:
                self._event(service="api", method="PUT",
                            path="/rest/products/1/reviews", status=400,
                            client_ip=actor_ip)
                result = {**base, "status": 400, "success": False}
        elif action_name == RedAction.PRIVILEGE_ESCALATION.value:
            if s.admin_access or s.authenticated:
                s.admin_access = True
                self._event(service="api", method="POST",
                            path="/rest/admin/privilege", status=200,
                            client_ip=actor_ip)
                result = {**base, "status": 200, "success": True}
            else:
                self._event(service="api", method="POST",
                            path="/rest/admin/privilege", status=403,
                            client_ip=actor_ip)
                result = {**base, "status": 403, "success": False}
        else:  # pragma: no cover - guarded by enum conversion
            raise ValueError(f"unknown Red action {action_name!r}")

        s.red_history.append(result)
        return result

    # ------------------------------------------------------------------ blue
    def _step_blue(self, action: BlueAction | str | None, *,
                   actor_ip: str, session_token: str,
                   context: dict) -> dict:
        s = self.state
        action_name = action.value if isinstance(action, BlueAction) else (
            action or BlueAction.MONITOR.value)
        action_name = BlueAction(action_name).value
        if action_name == BlueAction.MONITOR.value:
            result = {"action": action_name, "executed": True}
        elif action_name == BlueAction.DETECT.value:
            # Read-only inspection. It adds a scan event but no truth flags.
            self._event(service="defender", method="SCAN", path="/logs",
                        status=200, client_ip="defender",
                        event_kind="blue_scan")
            result = {"action": action_name, "executed": True}
        elif action_name == BlueAction.BLOCK_IP.value:
            ip = context.get("target_ip", actor_ip)
            if not isinstance(ip, str) or not ip:
                raise ValueError("block_ip needs a target_ip")
            s.blocked_ips.add(ip)
            self._event(service="proxy", method="CONFIG", path="/block",
                        status=200, client_ip="defender",
                        event_kind="blue_action")
            result = {"action": action_name, "executed": True, "target": ip}
        elif action_name == BlueAction.REVOKE_SESSION.value:
            token = context.get("session_token", session_token)
            s.revoked_sessions.add(token)
            s.sessions.pop(token, None)
            self._event(service="api", method="CONFIG", path="/revoke",
                        status=200, client_ip="defender",
                        event_kind="blue_action")
            result = {"action": action_name, "executed": True,
                      "target": token}
        elif action_name == BlueAction.THROTTLE.value:
            ip = context.get("target_ip", actor_ip)
            s.throttled_ips.add(ip)
            self._event(service="proxy", method="CONFIG", path="/throttle",
                        status=200, client_ip="defender",
                        event_kind="blue_action")
            result = {"action": action_name, "executed": True, "target": ip}
        elif action_name == BlueAction.PAUSE.value:
            s.paused = True
            self._event(service="docker", method="CONFIG", path="/pause",
                        status=200, client_ip="defender",
                        event_kind="blue_action")
            result = {"action": action_name, "executed": True}
        elif action_name == BlueAction.UNPAUSE.value:
            s.paused = False
            self._event(service="docker", method="CONFIG", path="/unpause",
                        status=200, client_ip="defender",
                        event_kind="blue_action")
            result = {"action": action_name, "executed": True}
        elif action_name == BlueAction.RESTART.value:
            s.paused = False
            s.sessions.clear()
            s.installed_xss.clear()
            s.compromised = False
            s.attack_detected = False
            self._event(service="docker", method="CONFIG", path="/restart",
                        status=200, client_ip="defender",
                        event_kind="blue_action")
            result = {"action": action_name, "executed": True}
        else:  # pragma: no cover
            raise ValueError(f"unknown Blue action {action_name!r}")
        s.blue_history.append(result)
        return result
