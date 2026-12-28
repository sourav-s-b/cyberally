"""SIEM NDJSON exporter: converts a collected telemetry.jsonl to Elasticsearch/Splunk NDJSON.

Reads the output of blue_collect_telemetry.py and writes a SIEM-ingestible
NDJSON file with event classification, enrichment, and an index-bulk header
suitable for Elasticsearch _bulk API.

Usage:
    python siem_export_ndjson.py --input results/telemetry_run/telemetry.jsonl \
        --output results/telemetry_run/siem_export.ndjson \
        --index cyberally-blue-telemetry

Output format (per record pair):
    {"index": {"_index": "<index>", "_id": "<sha256-of-event>"}}
    {<enriched event document>}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_BLUE = _ROOT / "blue"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from blue.core.telemetry import TELEMETRY_VERSION

EXPORT_VERSION = "siem-ndjson-export-v1"

# Risk classification per event type (Blue-visible heuristics only)
RISK_MAP = {
    "ProcEvent": {
        "default": "low",
        "unknown_comm": "medium",
    },
    "ConnEvent": {
        "internal": "low",
        "external_unknown": "high",
        "external_known": "medium",
    },
    "FileEvent": {
        "known": "low",
        "unknown": "medium",
        "high_density": "high",  # density > 0.8
    },
    "AuthEvent": {
        "default": "low",
        "root_session": "high",
        "unknown_agent": "medium",
    },
}


def _classify_risk(record: dict) -> tuple[str, list[str]]:
    """Return (risk_level, [tags]) based purely on Blue-visible fields."""
    rtype = record.get("type", "")
    tags = []
    risk = "info"

    if rtype == "ProcEvent":
        risk = "low"
        if not record.get("comm"):
            risk = "medium"
            tags.append("unknown-process")

    elif rtype == "ConnEvent":
        if record.get("external") and not record.get("external_known"):
            risk = "high"
            tags.append("external-unknown-connection")
        elif record.get("external"):
            risk = "medium"
            tags.append("external-known-connection")
        else:
            risk = "low"

    elif rtype == "FileEvent":
        density = float(record.get("density", 0.0))
        if density > 0.8:
            risk = "high"
            tags.append("high-density-file")
        elif not record.get("known"):
            risk = "medium"
            tags.append("unknown-file")
        else:
            risk = "low"

    elif rtype == "AuthEvent":
        if record.get("user") == "root":
            risk = "high"
            tags.append("root-session")
        elif not record.get("agent"):
            risk = "medium"
            tags.append("unknown-agent")
        else:
            risk = "low"

    return risk, tags


def _make_doc_id(record: dict, episode_id: str, seq: int) -> str:
    """Deterministic document ID from content hash."""
    raw = json.dumps({"ep": episode_id, "seq": seq, **record}, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def bulk_lines(events, index="cyberally-blue-telemetry"):
    """Yield Elasticsearch Bulk NDJSON lines, including a trailing newline."""
    for row in events:
        yield json.dumps({"index": {"_index": index, "_id": row["event_id"]}}) + "\n"
        yield json.dumps(row, allow_nan=False) + "\n"


def export_telemetry_to_ndjson(input_path, output_path, index="cyberally-blue-telemetry"):
    """Validate simulator snapshots and export unique observed rows."""
    from loop_eval.soc import telemetry_events

    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output must differ")
    # Collection episode IDs such as seed-42 are only unique within an artifact.
    namespace = hashlib.file_digest if hasattr(hashlib, "file_digest") else None
    with input_path.open("rb") as source:
        if namespace:
            artifact = namespace(source, "sha256").hexdigest()
        else:
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(65536), b""):
                digest.update(chunk)
            artifact = digest.hexdigest()
    seen = set()
    risk_counts = dict.fromkeys(("low", "medium", "high", "info"), 0)
    with input_path.open(encoding="utf-8") as source, output_path.open("w", encoding="utf-8") as output:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                snapshot = json.loads(line)
                episode_id = f"{artifact}:{snapshot['episode_id']}"
                for row in telemetry_events(snapshot, episode_id=episode_id):
                    if row["event_id"] in seen:
                        continue
                    seen.add(row["event_id"])
                    risk_counts[row["evidence"]["risk_level"]] += 1
                    output.writelines(bulk_lines([row], index))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid telemetry snapshot at line {number}: {exc}") from exc
    return dict(export_version=EXPORT_VERSION, input=str(input_path),
                output=str(output_path), index=index, total_documents=len(seen),
                risk_distribution=risk_counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Path to telemetry.jsonl from blue_collect_telemetry.py")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output NDJSON file path")
    parser.add_argument("--index", default="cyberally-blue-telemetry",
                        help="Elasticsearch index name")
    args = parser.parse_args()

    stats = export_telemetry_to_ndjson(args.input, args.output, args.index)

    print(f"Exported {stats['total_documents']} documents to {args.output}")
    print(f"Risk distribution: {stats['risk_distribution']}")
