"""Synthetic SOC fixtures and one live, local dashboard integration test."""
from collections import Counter
import json
import time
from threading import Thread
from urllib.request import urlopen

import pytest

from loop_eval.soc import Store, event, telemetry_events
from loop_eval.soc_auditor import report
from loop_eval.soc_metrics import Evaluation


def record(tick, kind, outcome, **kwargs):
    return event("fixture", tick, "blue_agent_0", "sim-host", kind, outcome, **kwargs)


def test_siem_replay_filter_failed_and_unresolved(tmp_path):
    db = tmp_path / "soc.sqlite3"
    store = Store(db)
    detection = record(1, "detection", "indicator_observed")
    failed = record(2, "remediation", "failed", action="Remove")
    success = record(3, "remediation", "succeeded", action="Restore")
    verification = record(4, "verification", "no_current_indicator", action="Analyse")
    assert store.ingest([verification, success, failed, detection, detection]) == 4
    assert Store(db).ingest([detection]) == 0
    assert Store(db).search(status="awaiting_verification", event_type="remediation") == [
        success, failed,
    ]
    incident = store.search(incidents=True, agent="blue_agent_0", host="sim-host")[0]
    assert incident["history"] == [detection, failed, success, verification]
    assert incident["failed_responses"] == 1
    invalid = {**record(5, "clearance", "verified"), "event_id": "bad"}
    with pytest.raises(ValueError):
        store.ingest([record(5, "containment", "verified"), invalid])
    assert store.incident(incident["incident_id"]) == incident


def test_snapshot_duplicate_and_attck_corroboration():
    process = {"type": "ProcEvent", "ts": 1, "host": "h", "origin": "simulated",
               "pid": 3, "ppid": None, "comm": "nmap"}
    connection = {"type": "ConnEvent", "ts": 1, "host": "h", "origin": "simulated",
                  "pid": 3, "daddr": "192.0.2.2", "external": False, "external_known": True}
    snapshot = {"episode_id": "fixture", "step": 2, "agent_id": "blue_agent_0",
                "telemetry": [process, *[{**connection, "dport": p} for p in (22, 80, 443)]]}
    events = list(telemetry_events(snapshot))
    assert events[-1]["evidence"]["technique_id"] == "T1046"
    assert events[-1]["outcome"] == "suspected"
    assert events == list(telemetry_events({**snapshot, "step": 3}))
    assert Counter(e["event_type"] for e in telemetry_events(
        {**snapshot, "telemetry": [process, *snapshot["telemetry"][1:3]]}
    )) == {"observation": 3}


def test_metrics_missing_data_censoring_and_denominators():
    evaluation = Evaluation()
    evaluation.observe(0, {"sim-host", "other"}, set(), [])
    assert evaluation.summary([])["detection_rate"] is None
    evaluation.observe(1, {"sim-host", "other"}, {"sim-host"}, [])
    evaluation.observe(2, {"sim-host", "other"}, {"sim-host"},
                       [record(2, "detection", "indicator_observed")])
    evaluation.observe(3, {"sim-host", "other"}, set(), [])
    metrics = evaluation.summary([])
    assert metrics["mttd_ticks"] == metrics["mttr_ticks"] == 1
    assert metrics["detection_rate"] == 1
    assert metrics["clean_host_ticks"] == 6
    assert metrics["containment_rate"] is metrics["remediation_success_rate"] is None


def test_explicit_clearance_closes_and_a_new_detection_reopens(tmp_path):
    store = Store(tmp_path / "soc.sqlite3")
    attempt = record(2, "remediation", "succeeded", action="Restore")
    store.ingest([record(1, "detection", "indicator_observed"), attempt,
                  record(3, "containment", "verified"),
                  record(4, "clearance", "verified",
                         evidence={"remediation_event_id": attempt["event_id"]}),
                  record(5, "detection", "indicator_observed")])
    incidents = store.search(incidents=True)
    assert {i["status"] for i in incidents} == {"cleared", "open"}
    assessment = Evaluation().summary(incidents)
    assert assessment["containment_rate"] == assessment["remediation_success_rate"] == 1
    assert assessment["containment_assessments"] == assessment["remediation_assessments"] == 1


def test_auditor_accepts_evidence_ids_and_rejects_invented_claims(tmp_path):
    store = Store(tmp_path / "soc.sqlite3")
    request = record(1, "decision", "issued", action="Remove", evidence={"belief": "CONFIRMED"})
    failed = record(2, "remediation", "failed", action="Remove",
                    evidence={"decision_event_id": request["event_id"]})
    store.ingest([request, failed])
    incident = store.incident(failed["event_id"])
    result = report(incident, [request], rank=lambda _: {"fact_ids": [failed["event_id"]]})
    assert result["auditor_status"] == "ollama_selected"
    assert result["highlights"][0]["event_ids"] == [failed["event_id"], request["event_id"]]
    assert "CONFIRMED" in result["highlights"][0]["text"]
    for answer in ({"fact_ids": ["invented"]}, {"claim": "Host is clean"}):
        rejected = report(incident, rank=lambda _: answer)
        assert rejected["auditor_status"] == "ollama_output_rejected"
        assert rejected["highlights"] == []
        assert rejected["status"] == "response_failed"


def test_live_dashboard_persists_and_exports_siem(tmp_path, monkeypatch):
    from blue import dashboard_server as server

    monkeypatch.setenv("CYBERALLY_SIEM_DB", str(tmp_path / "live.sqlite3"))
    dashboard = server.Dashboard()
    monkeypatch.setattr(server, "dashboard", dashboard)
    state = dashboard.start({"seed": 42, "steps": 8, "speed": 8})
    episode_id = state["soc_episode_id"]
    worker = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    thread = Thread(target=worker.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{worker.server_port}"
    try:
        deadline = time.monotonic() + 15
        while dashboard.state()["status"] == "running" and time.monotonic() < deadline:
            time.sleep(0.05)
        assert dashboard.state()["status"] == "complete", dashboard.state().get("error")
        with urlopen(f"{base}/api/soc?episode_id={episode_id}", timeout=5) as response:
            payload = json.load(response)
        assert payload["events"]
        assert payload["evaluation_only"]["time_unit"] == "sim_tick"
        with urlopen(f"{base}/api/soc/export?episode_id={episode_id}", timeout=5) as response:
            lines = [json.loads(line) for line in response]
        assert lines[0]["index"]["_id"] == lines[1]["event_id"]
        ids = [row["event_id"] for row in lines[1::2]]
        assert len(ids) == len(set(ids))
        assert {"decision", "investigation", "observation"} <= {row["event_type"] for row in lines[1::2]}
    finally:
        worker.shutdown()
        worker.server_close()
        thread.join()
