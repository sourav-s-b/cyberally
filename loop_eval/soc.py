"""Blue-visible SOC events, correlation and local SIEM storage."""
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import sqlite3
from uuid import uuid4

from blue.core.telemetry import record_from_dict, record_to_dict
from loop_eval.siem_export_ndjson import _classify_risk

VERSION = "cyberally-soc-v1"
REMEDIATION = {"Remove", "Restore"}
INCIDENT_EVENTS = {"detection", "investigation", "remediation",
                   "verification", "clearance", "containment"}
EVENT_TYPES = INCIDENT_EVENTS | {"observation", "decision", "technique_signal"}
FILTERS = {"episode_id", "host", "agent", "event_type", "status"}


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def event(episode_id, tick, agent, host, event_type, outcome, *,
          action=None, evidence=None, timestamp=None):
    for value in (episode_id, agent):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("episode and agent identifiers are required")
    if host is not None and (not isinstance(host, str) or not host.strip()):
        raise ValueError("invalid host identifier")
    if type(tick) is not int or tick < 0 or event_type not in EVENT_TYPES:
        raise ValueError("invalid simulator tick or event type")
    if event_type in INCIDENT_EVENTS | {"observation"} and host is None:
        raise ValueError("host required for host-scoped event")
    if not isinstance(outcome, str) or not outcome:
        raise ValueError("outcome is required")
    if evidence is not None and not isinstance(evidence, dict):
        raise ValueError("evidence must be an object")
    evidence = {} if evidence is None else evidence
    if timestamp is not None:
        parsed = datetime.fromisoformat(timestamp)
        if parsed.tzinfo is None:
            raise ValueError("timestamp must include timezone")
    row = dict(schema_version=VERSION, origin="simulated", episode_id=episode_id,
               tick=tick, time_unit="sim_tick", agent=agent, host=host,
               event_type=event_type, outcome=outcome, action=action,
               evidence=evidence)
    row["event_id"] = hashlib.sha256(encode(row).encode()).hexdigest()
    row["recorded_at"] = timestamp
    return row


def telemetry_events(snapshot, *, episode_id=None):
    processes = {}
    connections = defaultdict(dict)
    episode_id = episode_id or snapshot["episode_id"]
    agent = snapshot["agent_id"]
    for raw in snapshot["telemetry"]:
        row = record_to_dict(record_from_dict(raw))
        if row["ts"] > snapshot["step"]:
            raise ValueError("observation tick is after snapshot tick")
        risk, tags = _classify_risk(row)
        normalized = event(episode_id, row["ts"], agent, row["host"], "observation",
                           row["type"], evidence={"observation": row, "risk_level": risk,
                                                  "tags": tags})
        yield normalized
        pid = row.get("pid")
        if pid is None:
            continue
        key = row["host"], row["ts"], pid
        if row["type"] == "ProcEvent" and (row["comm"] or "").lower() in {"nmap", "nmap.exe"}:
            processes[key] = normalized["event_id"]
        if row["type"] == "ConnEvent" and row["daddr"] and row["dport"]:
            connections[key][row["daddr"], row["dport"]] = normalized["event_id"]
    # Corroborate a known scanner image with multiple ports for that same
    # host, observation tick and PID. ATT&CK signal, with no actor attribution.
    for key, process_id in sorted(processes.items()):
        host, tick, _ = key
        peers = defaultdict(set)
        for address, port in connections[key]:
            peers[address].add(port)
        if any(len(ports) >= 3 for ports in peers.values()):
            ids = sorted(connections[key][address, port] for address, ports in peers.items()
                         if len(ports) >= 3 for port in ports)
            yield event(episode_id, tick, agent, host, "technique_signal", "suspected",
                        evidence={"technique_id": "T1046", "rule": "scanner-multiport-v1",
                                  "event_ids": [process_id, *ids], "risk_level": "info"})


class Collector:
    """Observe the wrapper without changing selected actions or simulator state."""

    def __init__(self, episode_id=None):
        self.episode_id = episode_id or uuid4().hex
        self.requests = {}

    def before_step(self, env, actions, decoded):
        self.active = dict(env._awaiting)
        self.previous = {}
        self.decisions = []
        for agent, (action, host) in decoded.items():
            index = actions[agent]
            mask = env._mask_agent(agent)
            valid = 0 <= index < len(mask) and bool(mask[index])
            if host and valid and agent not in self.active:
                self.active[agent] = (host, action)
                tracker = env.trackers[agent]
                self.requests[agent] = event(
                    self.episode_id, env._tick, agent, host, "decision", "issued",
                    action=action, evidence={"belief": tracker.state[host]})
                self.decisions.append(self.requests[agent])
            elif host and not valid:
                self.decisions.append(event(self.episode_id, env._tick, agent, host,
                                            "decision", "masked", action=action))
        for agent, (host, _) in self.active.items():
            self.previous[agent] = env.trackers[agent].state[host]

    def observations(self, env, agents, timestamp, *, fresh_only=False):
        for agent_id, agent in enumerate(agents):
            block = env.get_telemetry(agent_id)
            if fresh_only:
                block["telemetry"] = [row for row in block["telemetry"]
                                      if row["ts"] == env._tick]
            for row in telemetry_events({**block, "episode_id": self.episode_id,
                                         "agent_id": agent, "step": env._tick}):
                row["recorded_at"] = timestamp
                yield row

    def after_step(self, env, agents):
        stamp = datetime.now(timezone.utc).isoformat()
        rows = list(self.observations(env, agents, stamp, fresh_only=True))
        for row in self.decisions:
            row["recorded_at"] = stamp
            rows.append(row)
        tick = env._tick
        for agent, (host, action) in self.active.items():
            if agent in env._awaiting:
                continue
            tracker = env.trackers[agent]
            result = tracker.last_result.get(host)
            if result not in ((action, "TRUE"), (action, "FALSE")):
                continue
            outcome = "succeeded" if result[1] == "TRUE" else "failed"
            request = self.requests.pop(agent, None)
            evidence = {"belief": tracker.state[host]}
            if request:
                evidence["decision_event_id"] = request["event_id"]
            kind = "remediation" if action in REMEDIATION else "investigation"
            completion = event(self.episode_id, tick, agent, host, kind, outcome,
                               action=action, evidence=evidence, timestamp=stamp)
            rows.append(completion)
            if action != "Analyse" or outcome != "succeeded":
                continue
            before, after = self.previous[agent], tracker.state[host]
            if after == "CONFIRMED" and before != after:
                rows.append(event(self.episode_id, tick, agent, host, "detection",
                                  "indicator_observed", action=action, timestamp=stamp,
                                  evidence={"investigation_event_id": completion["event_id"],
                                            "observation_event_ids": sorted({
                                                r["event_id"] for r in rows
                                                if r["event_type"] == "observation"
                                                and r["agent"] == agent and r["host"] == host
                                                and r["outcome"] == "FileEvent"
                                                and not r["evidence"]["observation"]["known"]
                                            })}))
            if before == "VERIFY":
                result = {"CONFIRMED": "indicator_observed",
                          "UNKNOWN": "no_current_indicator"}.get(after, "inconclusive")
                rows.append(event(self.episode_id, tick, agent, host, "verification",
                                  result, action=action, timestamp=stamp,
                                  evidence={"investigation_event_id": completion["event_id"]}))
        return rows


ORDER = {"detection": 1, "investigation": 2, "remediation": 3,
         "verification": 4, "containment": 5, "clearance": 6}


def correlate(events):
    """Correlate by episode and host, reopening with a new ID after clearance."""
    incidents = []
    active = {}
    for row in sorted(events, key=lambda e: (e["tick"], ORDER.get(e["event_type"], 0),
                                             e["event_id"])):
        kind = row["event_type"]
        if kind not in INCIDENT_EVENTS:
            continue
        key = row["episode_id"], row["host"]
        current = active.get(key)
        if current is None:
            if kind not in {"detection", "remediation"}:
                continue
            current = dict(incident_id=row["event_id"], episode_id=key[0], host=key[1],
                           opened_tick=row["tick"], status="open", history=[],
                           failed_responses=0, contained=False)
            incidents.append(current)
            active[key] = current
        current["history"].append(row)
        if kind == "remediation":
            failed = row["outcome"] == "failed"
            current["failed_responses"] += int(failed)
            current["status"] = "response_failed" if failed else "awaiting_verification"
        elif kind == "verification":
            current["status"] = ("open" if row["outcome"] == "indicator_observed"
                                 else "awaiting_verification")
        elif kind == "containment" and row["outcome"] == "verified":
            current["contained"] = True
        elif kind == "clearance" and row["outcome"] == "verified":
            current["status"] = "cleared"
            del active[key]
    return incidents


class Store:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS soc_events (
                    event_id TEXT PRIMARY KEY, episode_id TEXT NOT NULL, host TEXT,
                    agent TEXT NOT NULL, event_type TEXT NOT NULL,
                    tick INTEGER NOT NULL, document TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS soc_event_lookup
                ON soc_events(episode_id, host, tick);
                CREATE TABLE IF NOT EXISTS soc_incidents (
                    incident_id TEXT PRIMARY KEY, episode_id TEXT NOT NULL,
                    host TEXT NOT NULL, status TEXT NOT NULL, document TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS soc_incident_lookup
                ON soc_incidents(episode_id, host, status);
            """)

    def ingest(self, events):
        affected = set()
        inserted = 0
        with closing(sqlite3.connect(self.path)) as db, db:
            for row in events:
                normalized = event(row["episode_id"], row["tick"], row["agent"],
                                   row["host"], row["event_type"], row["outcome"],
                                   action=row["action"], evidence=row["evidence"],
                                   timestamp=row["recorded_at"])
                if normalized != row:
                    raise ValueError("invalid event ID, schema, or unsupported fields")
                result = db.execute(
                    "INSERT OR IGNORE INTO soc_events VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (row["event_id"], row["episode_id"], row["host"], row["agent"],
                     row["event_type"], row["tick"], encode(row)))
                inserted += result.rowcount
                if result.rowcount and row["event_type"] in INCIDENT_EVENTS:
                    affected.add((row["episode_id"], row["host"]))
            for key in affected:
                records = db.execute(
                    "SELECT document FROM soc_events WHERE episode_id=? AND host=? "
                    "AND event_type NOT IN ('decision', 'observation', 'technique_signal')", key)
                incidents = correlate(json.loads(row[0]) for row in records)
                db.execute("DELETE FROM soc_incidents WHERE episode_id=? AND host=?", key)
                db.executemany("INSERT INTO soc_incidents VALUES (?, ?, ?, ?, ?)",
                               [(i["incident_id"], *key, i["status"], encode(i))
                                for i in incidents])
        return inserted

    def search(self, *, incidents=False, limit=250, **filters):
        if not filters.keys() <= FILTERS or type(limit) is not int or limit < 1:
            raise ValueError("invalid SIEM filter or limit")
        # Build predicates from the fixed column allowlist. All values are bound.
        table = "soc_incidents" if incidents else "soc_events"
        direct = {"episode_id", "host", "status"} if incidents else FILTERS - {"status"}
        clauses = [f"entry.{key}=?" for key in filters if key in direct]
        values = [value for key, value in filters.items() if key in direct]
        if incidents:
            for key in ("agent", "event_type"):
                if key in filters:
                    clauses.append(f"EXISTS (SELECT 1 FROM json_each(entry.document,'$.history') h "
                                   f"WHERE json_extract(h.value,'$.{key}')=?)")
                    values.append(filters[key])
            order = "rowid DESC"
        else:
            if "status" in filters:
                clauses.append("EXISTS (SELECT 1 FROM soc_incidents i, "
                               "json_each(i.document,'$.history') h WHERE "
                               "i.episode_id=entry.episode_id AND i.host=entry.host AND "
                               "i.status=? AND json_extract(h.value,'$.event_id')=entry.event_id)")
                values.append(filters["status"])
            order = "tick DESC, event_id"
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with closing(sqlite3.connect(self.path)) as db:
            results = db.execute(f"SELECT document FROM {table} entry{where} ORDER BY {order} LIMIT ?",
                                 (*values, limit))
            return [json.loads(row[0]) for row in results]

    def evidence(self, incident):
        ids = set()
        for row in incident["history"]:
            decision = row["evidence"].get("decision_event_id")
            if decision:
                ids.add(decision)
            ids.update(row["evidence"].get("observation_event_ids", []))
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT document FROM soc_events WHERE episode_id=? AND host=? "
                              "AND event_id IN (SELECT value FROM json_each(?))",
                              (incident["episode_id"], incident["host"], encode(sorted(ids))))
            return [json.loads(row[0]) for row in rows]

    def incident(self, incident_id):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT document FROM soc_incidents WHERE incident_id=?",
                             (incident_id,)).fetchone()
            return json.loads(row[0]) if row else None
