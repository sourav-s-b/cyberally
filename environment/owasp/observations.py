"""Role-specific observations for the OWASP twin.

Blue observations are a strict allow-list projection of service traffic and
log events. They never include vulnerability flags, Red sessions/tokens,
ground-truth compromise/detection flags, or Red action success labels.
"""

from __future__ import annotations

from collections import Counter

from .state import TwinState

# Keys that must never appear anywhere inside a Blue observation.
BLUE_FORBIDDEN_KEYS = frozenset({
    "success",
    "attack_detected",
    "compromised",
    "sql_injection_exposed",
    "broken_auth_exposed",
    "idor_exposed",
    "xss_exposed",
    "vulnerabilities",
    "admin_access",
    "authenticated",
    "sessions",
    "installed_xss",
    "red_history",
    "blue_history",
    "events",
    "ground_truth",
})

BLUE_OBSERVATION_FIELDS = frozenset({
    "schema_version",
    "tick",
    "time_unit",
    "service",
    "defender",
    "traffic",
    "log_summary",
    "recent_logs",
})

RED_OBSERVATION_FIELDS = frozenset({
    "schema_version",
    "tick",
    "application_discovered",
    "api_discovered",
    "authenticated",
    "user_access",
    "admin_access",
    "last_status",
    "last_outcome",
})


def _status_class(status: int) -> str:
    return f"{status // 100}xx"


def _status_count(statuses: Counter, bucket: int) -> int:
    return sum(count for status, count in statuses.items()
               if status // 100 == bucket)


def _recent_logs(events: list[dict], limit: int = 20) -> list[dict]:
    """Sanitized server-log projection: no success/truth notes."""
    allowed = ("tick", "event_kind", "method", "path", "status",
               "client_ip", "service")
    return [
        {key: event[key] for key in allowed if key in event}
        for event in events[-limit:]
    ]


def blue_observation(state: TwinState, *, recent_limit: int = 20) -> dict:
    statuses = Counter(int(e.get("status", 0)) for e in state.events
                       if "status" in e)
    recent = _recent_logs(state.events, recent_limit)
    traffic_events = [e for e in state.events if "method" in e]
    paths = [str(e.get("path", "")) for e in traffic_events]
    observed = {
        "schema_version": "owasp-twin-obs-v1",
        "tick": state.step_count,
        "time_unit": "sim_tick",
        "service": {
            "web_server_up": bool(state.web_server_up),
            "api_available": bool(state.api_available),
            "database_available": bool(state.database_available),
            "paused": bool(state.paused),
        },
        "defender": {
            "blocked_ips": sorted(state.blocked_ips),
            "throttled_ips": sorted(state.throttled_ips),
            "revoked_session_count": len(state.revoked_sessions),
        },
        "traffic": {
            "requests": len(traffic_events),
            "status_2xx": _status_count(statuses, 2),
            "status_4xx": _status_count(statuses, 4),
            "status_5xx": _status_count(statuses, 5),
            "rate_limited": sum(
                1 for e in traffic_events
                if e.get("status") == 429 or e.get("event_kind") == "rate_limited"
            ),
            "auth_failures": sum(
                1 for e in traffic_events if e.get("status") == 401
            ),
            "sql_keyword_requests": sum(
                1 for p in paths
                if any(tok in p.lower() for tok in ("'", "--", " or ", "%27"))
            ),
            "xss_payload_requests": sum(
                1 for p in paths if "<script" in p.lower() or "%3cscript" in p.lower()
            ),
            "idor_path_requests": sum(
                1 for p in paths if "/api/users/" in p.lower()
            ),
        },
        "log_summary": {
            "total_events": len(state.events),
            "recent_event_count": len(recent),
            "unique_paths": len(set(paths)),
        },
        "recent_logs": recent,
    }
    return observed


def red_observation(state: TwinState, *, last_status: int | None = None,
                    last_outcome: dict | None = None) -> dict:
    """Red may learn from its own discovery/auth state and HTTP results."""
    return {
        "schema_version": "owasp-twin-red-obs-v1",
        "tick": state.step_count,
        "application_discovered": bool(state.application_discovered),
        "api_discovered": bool(state.api_discovered),
        "authenticated": bool(state.authenticated),
        "user_access": bool(state.user_access),
        "admin_access": bool(state.admin_access),
        "last_status": last_status,
        "last_outcome": dict(last_outcome or {}),
    }


def validate_blue_observation(observation: dict) -> dict:
    """Strict boundary check used by tests and adapters."""
    if not isinstance(observation, dict):
        raise TypeError("Blue observation must be a mapping")
    if set(observation) != BLUE_OBSERVATION_FIELDS:
        extra = sorted(set(observation) - BLUE_OBSERVATION_FIELDS)
        missing = sorted(BLUE_OBSERVATION_FIELDS - set(observation))
        raise ValueError(f"Blue observation field mismatch: extra={extra} missing={missing}")
    stack = [observation]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            bad = sorted(set(value) & BLUE_FORBIDDEN_KEYS)
            if bad:
                raise ValueError(f"privileged keys in Blue observation: {bad}")
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value)
    return observation
