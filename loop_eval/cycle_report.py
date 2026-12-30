"""Combine a closed-loop cycle's gate decisions with per-episode XAI.

The closed-loop driver already records paired gate statistics per suite. The
architecture evaluator now also emits factual per-episode XAI and SIEM NDJSON
for the learned actor on every evaluated seed. This module joins the two into a
single machine-readable ``cycle_report.json`` so a cycle has one artifact that
contains: the frozen generation, per-candidate gate decisions, the per-suite
paired statistics, the recorded XAI episode summaries, and pointers to the SIEM
NDJSON rows.

The join is pure: it only reorganises recorded facts and never invents scores,
rationales or clearance claims.
"""
from __future__ import annotations

import json
from pathlib import Path

SCHEMA_VERSION = "cyberally-cycle-report-v1"
SUITES = ("new", "old", "retention")
REDS = ("discovery", "finite")


def _suite_entry(report: dict, plan: dict, suite: str) -> dict:
    seeds = list(plan.get(suite, []))
    episodes: dict[str, dict] = {}
    siem: dict[str, str | None] = {}
    missing: list[str] = []
    xai = report.get("xai") or {}
    xai_siem = report.get("xai_siem") or {}
    for red in REDS:
        red_xai = xai.get(red) or {}
        red_siem = xai_siem.get(red) or {}
        for seed in seeds:
            key = f"{red}:{seed}"
            episode = red_xai.get(str(seed))
            if episode is None:
                missing.append(key)
            else:
                episodes[key] = episode
            siem[key] = red_siem.get(str(seed))
    return {
        "seeds": seeds,
        "xai_episodes": episodes,
        "siem_ndjson": siem,
        "missing_xai": missing,
    }


def build_cycle_report(manifest: dict, eval_reports: dict[str, dict]) -> dict:
    """Join gate decisions from ``manifest`` with eval ``xai`` blocks."""
    generation = manifest.get("generation") or {}
    plan = generation.get("seed_plan") or {}
    report = {
        "schema_version": SCHEMA_VERSION,
        "cycle_id": manifest.get("cycle_id"),
        "status": manifest.get("status"),
        "generation": generation,
        "gate": manifest.get("gate"),
        "promoted": manifest.get("promoted"),
        "candidates": [],
    }
    for decision in manifest.get("decisions", []):
        cid = decision.get("candidate_id")
        candidate_report = eval_reports.get(cid) or {}
        suites = {
            suite: _suite_entry(candidate_report, plan, suite)
            for suite in SUITES
        }
        report["candidates"].append({
            "candidate_id": cid,
            "arch": decision.get("arch"),
            "training_rng": decision.get("training_rng"),
            "params": decision.get("params"),
            "llm": decision.get("llm"),
            "decision": decision.get("decision"),
            "rationale": decision.get("rationale"),
            "actor_sha256": decision.get("actor_sha256"),
            "stats": {suite: decision.get(suite) for suite in SUITES},
            "suites": suites,
        })
    return report


def write_cycle_report(path: str | Path, report: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    return path
