"""D8/S3 real-lab telemetry producer and schema validation.

Records carry ``origin: "real_lab"`` and ``time_unit: "wall_clock"``. They are
never mixed with simulator ticks: the simulator producer remains in
``blue.core.telemetry`` with ``origin: "simulated"``.

Sources supported:
- ``proxy_access``: JSONL access log emitted by ``environment.lab.proxy``.
- ``juice_shop_log``: Docker/JSON or plain stdout line from Juice Shop.
- ``http_probe``: request/response facts derived from D6 attack outcomes.
- ``ebpf``: normalized JSON event from the optional eBPF collector.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TELEMETRY_SCHEMA_VERSION = "lab-telemetry-v1"
TELEMETRY_ORIGIN = "real_lab"
TELEMETRY_TIME_UNIT = "wall_clock"
ALLOWED_SOURCES = frozenset({
    "proxy_access", "juice_shop_log", "http_probe", "ebpf", "docker_log",
})
SENSITIVE_KEYS = frozenset({
    "authorization", "password", "token", "secret", "cookie",
    "set-cookie", "jwt", "api_key", "apikey",
})


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_iso(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("timestamp must be a nonempty ISO-8601 string")
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    # Python 3.10's fromisoformat accepts at most microsecond precision, while
    # Docker/RFC3339 timestamps often carry nanoseconds. Truncate, don't round.
    if "." in text:
        head, tail = text.split(".", 1)
        digits = ""
        rest = tail
        for ch in tail:
            if ch.isdigit():
                digits += ch
            else:
                rest = tail[len(digits):]
                break
        else:
            rest = ""
        if len(digits) > 6:
            text = head + "." + digits[:6] + rest
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"invalid wall-clock timestamp {value!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError("wall-clock timestamp must include a timezone")
    return parsed.astimezone(timezone.utc).isoformat()


def _redact(value: Any) -> Any:
    if isinstance(value, Mapping):
        out = {}
        for key, item in value.items():
            if str(key).lower() in SENSITIVE_KEYS:
                out[str(key)] = "[redacted]"
            else:
                out[str(key)] = _redact(item)
        return out
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, tuple):
        return [_redact(item) for item in value]
    return value


def make_record(*, timestamp: str, source: str, event_type: str,
                fields: Mapping[str, Any] | None = None,
                host: str = "juice-shop",
                origin: str = TELEMETRY_ORIGIN,
                time_unit: str = TELEMETRY_TIME_UNIT) -> dict:
    if source not in ALLOWED_SOURCES:
        raise ValueError(f"unknown telemetry source {source!r}")
    if not isinstance(event_type, str) or not event_type:
        raise ValueError("event_type must be a nonempty string")
    if not isinstance(host, str) or not host:
        raise ValueError("host must be a nonempty string")
    return {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "origin": origin,
        "time_unit": time_unit,
        "timestamp": _normalize_iso(timestamp),
        "host": host,
        "source": source,
        "event_type": event_type,
        "fields": _redact(dict(fields or {})),
    }


def validate_record(record: Mapping[str, Any]) -> dict:
    required = {
        "schema_version", "origin", "time_unit", "timestamp", "host",
        "source", "event_type", "fields",
    }
    if set(record) != required:
        raise ValueError(
            f"telemetry record fields mismatch: extra={sorted(set(record) - required)} "
            f"missing={sorted(required - set(record))}")
    if record["schema_version"] != TELEMETRY_SCHEMA_VERSION:
        raise ValueError("unsupported telemetry schema_version")
    if record["origin"] != TELEMETRY_ORIGIN:
        raise ValueError("lab telemetry origin must be 'real_lab'")
    if record["time_unit"] != TELEMETRY_TIME_UNIT:
        raise ValueError("lab telemetry time_unit must be 'wall_clock'")
    _normalize_iso(record["timestamp"])
    if record["source"] not in ALLOWED_SOURCES:
        raise ValueError(f"unknown telemetry source {record['source']!r}")
    if not isinstance(record["host"], str) or not record["host"]:
        raise ValueError("host must be a nonempty string")
    if not isinstance(record["event_type"], str) or not record["event_type"]:
        raise ValueError("event_type must be a nonempty string")
    if not isinstance(record["fields"], Mapping):
        raise ValueError("fields must be a mapping")
    return dict(record)


def parse_proxy_log_line(line: str) -> dict:
    """Parse one JSONL access-log row from ``environment.lab.proxy``."""
    data = json.loads(line)
    if not isinstance(data, dict):
        raise ValueError("proxy log line must be a JSON object")
    if "timestamp" not in data or "path" not in data or "status" not in data:
        raise ValueError("proxy log line missing timestamp/path/status")
    fields = {
        k: v for k, v in data.items()
        if k not in ("timestamp", "event", "client_ip", "method", "path", "status",
                     "duration_ms", "upstream_status")
    }
    fields.update({
        "client_ip": data.get("client_ip", "unknown"),
        "method": data.get("method", "GET"),
        "path": data.get("path", "/"),
        "status": int(data["status"]),
        "duration_ms": data.get("duration_ms"),
        "upstream_status": data.get("upstream_status"),
    })
    return make_record(timestamp=data["timestamp"], source="proxy_access",
                       event_type="http_access", fields=fields)


def parse_juice_shop_log_line(line: str, *, timestamp: str | None = None) -> dict:
    """Parse a Docker JSON log line or a plain Juice Shop stdout line."""
    text = line.strip()
    if not text:
        raise ValueError("empty log line")
    ts = timestamp
    message = text
    stream = "stdout"
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        data = None
    if isinstance(data, dict) and ("log" in data or "message" in data):
        message = str(data.get("log", data.get("message", ""))).rstrip("\n")
        stream = str(data.get("stream", "stdout"))
        if data.get("time"):
            ts = str(data["time"])
    elif isinstance(data, dict):
        # A plain structured application log line.
        message = json.dumps(data, sort_keys=True)
        if data.get("timestamp") or data.get("time"):
            ts = str(data.get("timestamp", data.get("time")))
    if ts is None:
        raise ValueError("log line has no timestamp; pass timestamp= explicitly")
    level = "info"
    lowered = message.lower()
    for candidate in ("error", "warn", "debug", "info"):
        if lowered.startswith(candidate) or f" {candidate}:" in lowered[:40]:
            level = candidate
            break
    return make_record(timestamp=ts, source="juice_shop_log",
                       event_type="application_log",
                       fields={"level": level, "stream": stream,
                               "message": message[:2000]})


def parse_ebpf_event(event: Mapping[str, Any] | str) -> dict:
    """Normalize a JSON eBPF collector event (connect/exec/open) to D8 shape."""
    data = json.loads(event) if isinstance(event, str) else dict(event)
    if not isinstance(data, dict):
        raise ValueError("eBPF event must be a mapping")
    kind = data.get("type") or data.get("event")
    if kind not in ("connect", "exec", "open"):
        raise ValueError(f"unsupported eBPF event type {kind!r}")
    ts = data.get("timestamp")
    if ts is None and data.get("ts_ns") is not None:
        ts = datetime.fromtimestamp(int(data["ts_ns"]) / 1e9,
                                    tz=timezone.utc).isoformat()
    if ts is None and data.get("ts") is not None:
        value = data["ts"]
        if isinstance(value, (int, float)):
            ts = datetime.fromtimestamp(value, tz=timezone.utc).isoformat()
        else:
            ts = str(value)
    if ts is None:
        raise ValueError("eBPF event needs timestamp/ts/ts_ns")
    fields = {k: v for k, v in data.items()
              if k not in ("type", "event", "timestamp", "ts", "ts_ns")}
    return make_record(timestamp=str(ts), source="ebpf",
                       event_type=f"ebpf_{kind}", fields=fields)


def flow_records_from_outcomes(outcomes: Iterable[Mapping[str, Any]]) -> list[dict]:
    """Derive request-level telemetry from D6 outcome dicts/records."""
    records: list[dict] = []
    for outcome in outcomes:
        ts = str(outcome.get("timestamp") or utc_now_iso())
        requests = outcome.get("requests") or []
        responses = outcome.get("responses") or []
        for i, response in enumerate(responses):
            request = requests[i] if i < len(requests) and isinstance(
                requests[i], Mapping) else {}
            fields = {
                "attack_id": outcome.get("attack_id"),
                "action": outcome.get("action"),
                "method": request.get("method", request.get("request_method")),
                "path": request.get("path", response.get("path")),
                "status": response.get("status"),
                "body_len": response.get("body_len"),
                "elapsed_ms": response.get("elapsed_ms"),
            }
            records.append(make_record(
                timestamp=ts, source="http_probe", event_type="http_request",
                fields=fields))
    return records


def load_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(validate_record(json.loads(line)))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return rows


def write_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            checked = validate_record(record)
            handle.write(json.dumps(checked, sort_keys=True) + "\n")
            count += 1
    return count
