"""Combining gate decisions with recorded XAI must not invent anything."""
from __future__ import annotations

import json
from pathlib import Path

from loop_eval.cycle_report import SCHEMA_VERSION, build_cycle_report, write_cycle_report

REDS = ("discovery", "finite")


def _episode(seed: int, red: str) -> dict:
    return {
        "kind": "per_episode",
        "xai_version": "cyberally-xai-v1",
        "episode_id": f"cage4-seed{seed}",
        "narrative": f"recorded episode for {red} seed {seed}",
        "seed": seed,
        "confidence": "factual_recorded_only",
        "limitations": [],
    }


def _eval_report(seeds: list[int]) -> dict:
    xai = {red: {} for red in REDS}
    xai_siem = {red: {} for red in REDS}
    for red in REDS:
        for seed in seeds:
            xai[red][str(seed)] = _episode(seed, red)
            xai_siem[red][str(seed)] = f"/tmp/{red}_{seed}.ndjson"
    return {"xai": xai, "xai_siem": xai_siem}


def _plan() -> dict:
    return {"train": [1], "new": [2, 3], "old": [4, 5], "retention": [6, 7]}


def _manifest() -> dict:
    return {
        "schema_version": "cyberally-closed-loop-v1",
        "cycle_id": "c1",
        "status": "rejected",
        "generation": {"pool_id": "p", "generation": 1, "seed_plan": _plan()},
        "gate": {"min_new_lower_bound": 0.0, "max_regression": 10.0},
        "promoted": None,
        "decisions": [{
            "candidate_id": "cand-rng0",
            "arch": "fixed",
            "training_rng": 0,
            "decision": "reject",
            "rationale": "new-suite lower bound",
            "actor_sha256": "abc",
            "new": {"mean": 1.0, "bootstrap_95": [-1.0, 3.0]},
            "old": {"mean": -2.0},
            "retention": {"mean": -3.0},
        }],
    }


def test_build_cycle_report_joins_gate_and_xai():
    eval_seeds = [2, 3, 4, 5, 6, 7]  # new + old + retention
    report = build_cycle_report(_manifest(), {"cand-rng0": _eval_report(eval_seeds)})
    assert report["schema_version"] == SCHEMA_VERSION
    assert report["cycle_id"] == "c1"
    assert report["status"] == "rejected"
    assert len(report["candidates"]) == 1
    cand = report["candidates"][0]
    assert cand["candidate_id"] == "cand-rng0"
    assert cand["decision"] == "reject"
    assert cand["stats"]["new"]["mean"] == 1.0
    for suite, seeds in (("new", [2, 3]), ("old", [4, 5]), ("retention", [6, 7])):
        s = cand["suites"][suite]
        assert s["seeds"] == seeds
        assert s["missing_xai"] == []
        for red in REDS:
            for seed in seeds:
                key = f"{red}:{seed}"
                assert s["xai_episodes"][key]["seed"] == seed
                assert s["siem_ndjson"][key].endswith(f"{red}_{seed}.ndjson")
    # train suite is not part of XAI output; nothing invented for it
    assert set(cand["suites"]) == {"new", "old", "retention"}


def test_build_cycle_report_marks_missing_xai():
    report = build_cycle_report(_manifest(), {"cand-rng0": {}})
    cand = report["candidates"][0]
    for suite in ("new", "old", "retention"):
        s = cand["suites"][suite]
        assert s["xai_episodes"] == {}
        assert all(v is None for v in s["siem_ndjson"].values())
        assert s["missing_xai"], suite
        assert len(s["missing_xai"]) == 2 * len(s["seeds"])
    assert "discovery:2" in cand["suites"]["new"]["missing_xai"]
    assert "finite:5" in cand["suites"]["old"]["missing_xai"]
    assert "discovery:6" in cand["suites"]["retention"]["missing_xai"]


def test_build_cycle_report_no_fabrication_when_no_eval_report():
    report = build_cycle_report(_manifest(), {})
    cand = report["candidates"][0]
    assert cand["suites"]["new"]["xai_episodes"] == {}
    assert cand["stats"]["new"]["mean"] == 1.0
    assert cand["rationale"] == "new-suite lower bound"
    assert cand["actor_sha256"] == "abc"


def test_write_cycle_report_roundtrip(tmp_path: Path):
    report = build_cycle_report(_manifest(), {"cand-rng0": _eval_report([2, 3, 4, 5, 6, 7])})
    out = tmp_path / "cycle_report.json"
    written = write_cycle_report(out, report)
    assert written == out
    loaded = json.loads(out.read_text())
    assert loaded["schema_version"] == SCHEMA_VERSION
    assert loaded["candidates"][0]["suites"]["new"]["xai_episodes"]["discovery:2"]
