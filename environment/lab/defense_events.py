"""Shared versioned event records for the two-tier SOC lab defenders.

Network-tier events come from the reverse proxy (``proxy.py``) and
application-tier events come from the application-edge defender
(``app_defender.py``).  Both write JSONL so ``environment.lab.soc`` can
correlate one incident across layers without merging their enforcement state.

Schema fields are intentionally small and auditable.  Raw authorization
headers/tokens and request bodies are never stored.
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = "lab-defense-event-v1"
LAYERS = frozenset({"network", "application"})
EVENT_TYPES = frozenset({
    "detection", "action", "signal", "network_signal", "access",
})
SEVERITIES = frozenset({"low", "medium", "high"})


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_event_id(prefix: str = "evt") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


def sanitize_path(path: str, *, max_len: int = 240) -> str:
    """Keep a short path/query for evidence without storing huge payloads."""
    text = str(path or "/")
    if len(text) > max_len:
        return text[:max_len] + "...[truncated]"
    return text


def make_event(*, layer: str, component: str, event_type: str,
               client_ip: str | None = None, method: str | None = None,
               path: str | None = None, status: int | None = None,
               rule: str | None = None, severity: str = "low",
               action: str | None = None, executed: bool | None = None,
               event_id: str | None = None,
               correlation_id: str | None = None,
               source_event_id: str | None = None,
               signal_direction: str | None = None,
               target_layer: str | None = None,
               evidence: Mapping[str, Any] | None = None,
               timestamp: str | None = None) -> dict:
    if layer not in LAYERS:
        raise ValueError(f"unknown defense layer {layer!r}")
    if event_type not in EVENT_TYPES:
        raise ValueError(f"unknown defense event_type {event_type!r}")
    if severity not in SEVERITIES:
        raise ValueError(f"unknown severity {severity!r}")
    event = {
        "schema_version": SCHEMA_VERSION,
        "event_id": event_id or new_event_id("evt"),
        "timestamp": timestamp or utc_now_iso(),
        "layer": layer,
        "component": component,
        "event_type": event_type,
        "client_ip": client_ip,
        "method": method,
        "path": sanitize_path(path) if path is not None else None,
        "status": status,
        "rule": rule,
        "severity": severity,
        "action": action,
        "executed": executed,
        "correlation_id": correlation_id,
        "source_event_id": source_event_id,
        "signal_direction": signal_direction,
        "target_layer": target_layer,
        "evidence": dict(evidence or {}),
    }
    return event


def validate_event(event: Mapping[str, Any]) -> dict:
    if not isinstance(event, Mapping):
        raise ValueError("defense event must be a mapping")
    if event.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported defense event schema_version")
    for field in ("event_id", "timestamp", "layer", "component", "event_type"):
        if not isinstance(event.get(field), str) or not event[field]:
            raise ValueError(f"defense event missing {field}")
    if event["layer"] not in LAYERS:
        raise ValueError(f"unknown defense layer {event['layer']!r}")
    if event["event_type"] not in EVENT_TYPES:
        raise ValueError(f"unknown defense event_type {event['event_type']!r}")
    if event.get("severity") not in SEVERITIES:
        raise ValueError(f"unknown severity {event.get('severity')!r}")
    if not isinstance(event.get("evidence", {}), Mapping):
        raise ValueError("defense event evidence must be a mapping")
    return dict(event)


class DefenseEventLog:
    """Append-only JSONL defense-event writer safe for threaded servers."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()

    def write(self, event: Mapping[str, Any]) -> dict:
        checked = validate_event(event)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(checked, sort_keys=True) + "\n")
        return checked

    def read(self, *, limit: int | None = None) -> list[dict]:
        if self.path is None or not self.path.exists():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rows.append(validate_event(json.loads(line)))
        if limit is not None:
            return rows[-int(limit):]
        return rows
