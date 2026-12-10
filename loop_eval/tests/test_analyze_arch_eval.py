"""Tests for the paired held-out architecture-eval analysis."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from loop_eval import analyze_arch_eval as an


def _write_report(base: Path, arm: str, rng: int, deltas: dict) -> None:
    (base / "evaluations").mkdir(parents=True, exist_ok=True)
    seeds = list(deltas)
    report = {"claim": "pilot descriptive only",
              "eval_seeds": seeds, "results":
              {"discovery": {"strict_lancer": {}, "learned": {}, "untrained": {}},
               "finite": {"strict_lancer": {}, "learned": {}, "untrained": {}}}}
    for red in ("discovery", "finite"):
        for s in seeds:
            # learned = 0, lancer = -delta, untrained = 0
            report["results"][red]["learned"][str(s)] = {"return": 0}
            report["results"][red]["untrained"][str(s)] = {"return": 0}
            report["results"][red]["strict_lancer"][str(s)] = {
                "return": -deltas[s][red]}
    (base / "evaluations" / f"{arm}_s{rng}.json").write_text(
        json.dumps(report))


def test_single_rng_analysis_is_labelled_descriptive(tmp_path):
    deltas = {8417: {"discovery": 5, "finite": -5},
              8418: {"discovery": 5, "finite": -5}}
    for arm in ("set", "fixed", "hybrid"):
        _write_report(tmp_path, arm, 0, deltas)
    rep = an.analyze(tmp_path, reps=200)
    assert "single-training-RNG" in rep["claim"]
    assert rep["training_rngs"] == [0]
    cmp = rep["comparisons"]["fixed_minus_lancer"]
    assert cmp["by_red"]["discovery"]["mean"] == pytest.approx(5.0)
    assert cmp["by_red"]["finite"]["mean"] == pytest.approx(-5.0)
    assert cmp["macro_mean"] == pytest.approx(0.0)


def test_multi_rng_analysis_pools_pairs(tmp_path):
    for rng in (0, 1):
        deltas = {8417: {"discovery": 4, "finite": 2},
                  8418: {"discovery": 4, "finite": 2}}
        for arm in ("set", "fixed", "hybrid"):
            _write_report(tmp_path, arm, rng, deltas)
    rep = an.analyze(tmp_path, reps=200)
    assert "multi-training-RNG" in rep["claim"]
    assert rep["training_rngs"] == [0, 1]
    assert rep["comparisons"]["hybrid_minus_set"]["by_red"]["discovery"]["n"] == 4
