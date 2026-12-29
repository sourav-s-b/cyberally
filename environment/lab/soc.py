"""Correlate network-tier and application-tier defense events into incidents.

Both defenders emit ``lab-defense-event-v1`` JSONL records with a shared client
IP and linked ``source_event_id`` fields for cross-tier signals.  This module
merges the streams into a read-only SOC incident report; it does not perform
enforcement or assume access to the containers.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Mapping

try:
    from .defense_events import validate_event
except ImportError:  # flat Docker image / script execution
    from defense_events import validate_event

SCHEMA_VERSION = "lab-soc-report-v1"
CONTAINMENT_ACTIONS = frozenset({
    "block_ip", "throttle", "block_request", "revoke_session", "restart",
    "pause",
})


def _parse_ts(value: str) -> datetime:
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        raise ValueError("defense event timestamp must include a timezone")
    return parsed.astimezone(timezone.utc)


def load_defense_events(paths: Iterable[str | Path]) -> list[dict]:
    events = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            events.append(validate_event(json.loads(line)))
    events.sort(key=lambda row: (_parse_ts(row["timestamp"]), row["event_id"]))
    return events


def correlate_events(events: Iterable[Mapping], *,
                     window_s: float = 60.0) -> dict:
    valid = sorted(
        (validate_event(event) for event in events),
        key=lambda row: (_parse_ts(row["timestamp"]), row["event_id"]),
    )
    window = timedelta(seconds=float(window_s))
    clusters: list[list[dict]] = []
    open_by_ip: dict[str, tuple[datetime, list[dict]]] = {}
    for event in valid:
        ip = str(event.get("client_ip") or "unknown")
        ts = _parse_ts(event["timestamp"])
        current = open_by_ip.get(ip)
        if current is None or ts - current[0] > window:
            cluster: list[dict] = []
            clusters.append(cluster)
            open_by_ip[ip] = (ts, cluster)
        else:
            cluster = current[1]
        cluster.append(event)
        open_by_ip[ip] = (ts, cluster)

    incidents = []
    for cluster in clusters:
        first = cluster[0]
        layers = sorted({str(e["layer"]) for e in cluster})
        rules = sorted({str(e["rule"]) for e in cluster if e.get("rule")})
        actions = []
        for event in cluster:
            action = event.get("action")
            if not action:
                continue
            actions.append({
                "event_id": event["event_id"],
                "layer": event["layer"],
                "component": event["component"],
                "action": action,
                "target": event.get("client_ip"),
                "executed": bool(event.get("executed")),
                "rule": event.get("rule"),
            })
        detections = [e for e in cluster if e["event_type"] == "detection"]
        signals = [e for e in cluster if e["event_type"] == "signal"]
        contained = any(
            a["action"] in CONTAINMENT_ACTIONS and a["executed"]
            for a in actions
        )
        if contained:
            status = "contained"
        elif detections:
            status = "detected"
        else:
            status = "observed"
        incidents.append({
            "incident_id": f"inc-{first['event_id']}",
            "client_ip": str(first.get("client_ip") or "unknown"),
            "status": status,
            "first_seen": cluster[0]["timestamp"],
            "last_seen": cluster[-1]["timestamp"],
            "layers": layers,
            "rules": rules,
            "actions": actions,
            "signal_count": len(signals),
            "cross_layer": len(layers) > 1,
            "event_count": len(cluster),
            "events": cluster,
        })

    summary = {
        "schema_version": SCHEMA_VERSION,
        "events": len(valid),
        "incidents": len(incidents),
        "contained_incidents": sum(
            1 for inc in incidents if inc["status"] == "contained"),
        "cross_layer_incidents": sum(
            1 for inc in incidents if inc["cross_layer"]),
        "by_layer": {
            layer: sum(1 for e in valid if e["layer"] == layer)
            for layer in sorted({e["layer"] for e in valid})
        },
        "by_event_type": {
            kind: sum(1 for e in valid if e["event_type"] == kind)
            for kind in sorted({e["event_type"] for e in valid})
        },
        "containment_actions": [
            {
                "event_id": a["event_id"],
                "layer": a["layer"],
                "action": a["action"],
                "target": a["target"],
                "rule": a["rule"],
            }
            for a in (action for inc in incidents for action in inc["actions"])
            if a["action"] in CONTAINMENT_ACTIONS and a["executed"]
        ],
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "summary": summary,
        "incidents": incidents,
        "events": valid,
    }


def report_from_files(network_log: str | Path | None = None,
                      app_log: str | Path | None = None, *,
                      window_s: float = 60.0) -> dict:
    paths = [path for path in (network_log, app_log) if path]
    return correlate_events(load_defense_events(paths), window_s=window_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network-log", default="runs/lab_logs/network_events.jsonl")
    parser.add_argument("--app-log", default="runs/lab_logs/app_events.jsonl")
    parser.add_argument("--window-s", type=float, default=60.0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args(argv)
    report = report_from_files(
        args.network_log, args.app_log, window_s=args.window_s)
    if args.out:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
    payload = report["summary"] if args.summary_only else report
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
