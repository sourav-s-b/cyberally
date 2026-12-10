"""Unit tests for the versioned closed-loop retraining driver (no torch)."""
from __future__ import annotations

import json

import pytest

from loop_eval import closed_loop as cl


def _plan(**over):
    base = dict(train=(8465, 8466), new_eval=(8417, 8418),
                old_eval=(8419, 8420), retention=(8421, 8422))
    base.update(over)
    return cl.SeedPlan(**base)


def _report(new_learned, old_learned, ret_learned, *, control=0):
    """Build a minimal architecture-eval report for both Red regimes."""
    seeds = {"new": (8417, 8418), "old": (8419, 8420), "retention": (8421, 8422)}
    learned = {"new": new_learned, "old": old_learned, "retention": ret_learned}
    report = {"results": {"discovery": {"strict_lancer": {}, "learned": {}},
                          "finite": {"strict_lancer": {}, "learned": {}}}}
    for red in ("discovery", "finite"):
        for suite, seeds_tuple in seeds.items():
            for seed, value in zip(seeds_tuple, learned[suite]):
                report["results"][red]["strict_lancer"][str(seed)] = {
                    "return": control}
                report["results"][red]["learned"][str(seed)] = {"return": value}
    return report


def test_seed_plan_accepts_disjoint_unprotected():
    cl.validate_seed_plan(_plan())


def test_seed_plan_rejects_overlap():
    with pytest.raises(ValueError, match="disjoint"):
        cl.validate_seed_plan(_plan(retention=(8418, 8422)))


def test_seed_plan_rejects_protected_block():
    with pytest.raises(ValueError, match="protected"):
        cl.validate_seed_plan(_plan(new_eval=(8100, 8418)))


def test_seed_plan_rejects_empty_suite():
    with pytest.raises(ValueError, match="empty"):
        cl.validate_seed_plan(_plan(old_eval=()))


def test_build_generation_is_versioned_and_deterministic(monkeypatch):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    a = cl.build_generation("pool", 2, ("discovery", "finite"), _plan(),
                            parent_generation=1)
    b = cl.build_generation("pool", 2, ("discovery", "finite"), _plan(),
                            parent_generation=1)
    assert a == b
    assert a["schema_version"] == cl.SCHEMA_VERSION
    assert a["generation"] == 2 and a["parent_generation"] == 1
    assert a["seed_plan"]["new"] == [8417, 8418]
    assert a["source_commit"] == "deadbeef"


def test_generate_candidates_one_per_rng(monkeypatch):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    gen = cl.build_generation("pool", 1, ("discovery", "finite"), _plan())
    cands = cl.generate_candidates(gen, "fixed", (0, 1), "out")
    assert [c["training_rng"] for c in cands] == [0, 1]
    assert len({c["candidate_id"] for c in cands}) == 2
    assert all(c["out_dir"].endswith(c["candidate_id"]) for c in cands)
    assert cands[0]["train_seeds"] == [8465, 8466]


def test_generate_candidates_rejects_bad_arch(monkeypatch):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    gen = cl.build_generation("pool", 1, ("discovery", "finite"), _plan())
    with pytest.raises(ValueError, match="arch"):
        cl.generate_candidates(gen, "bogus", (0,), "out")


def test_paired_stats_positive_when_learned_beats_control():
    rep = _report([5, 5], [5, 5], [5, 5])
    stats = cl.paired_suite_stats(rep, (8417, 8418), cl.GateThresholds())
    assert stats["mean"] == pytest.approx(5.0)
    assert stats["win_fraction"] == 1.0
    assert stats["bootstrap_95"][0] > 0


def test_promotion_rejects_when_lower_bound_not_positive():
    rep = _report([6, -6], [0, 1], [0, 1])
    t = cl.GateThresholds()
    new = cl.paired_suite_stats(rep, (8417, 8418), t)
    old = cl.paired_suite_stats(rep, (8419, 8420), t)
    ret = cl.paired_suite_stats(rep, (8421, 8422), t)
    assert cl.promotion_decision(new, old, ret, t)["decision"] == "reject"


def test_promotion_promotes_on_clear_new_gain_with_retention():
    rep = _report([8, 8], [1, 1], [1, 1])
    t = cl.GateThresholds()
    new = cl.paired_suite_stats(rep, (8417, 8418), t)
    old = cl.paired_suite_stats(rep, (8419, 8420), t)
    ret = cl.paired_suite_stats(rep, (8421, 8422), t)
    out = cl.promotion_decision(new, old, ret, t)
    assert out["decision"] == "promote"
    assert "passes" in out["rationale"]


def test_promotion_rejects_on_retention_regression():
    rep = _report([8, 8], [1, 1], [-50, -50])
    t = cl.GateThresholds()
    new = cl.paired_suite_stats(rep, (8417, 8418), t)
    old = cl.paired_suite_stats(rep, (8419, 8420), t)
    ret = cl.paired_suite_stats(rep, (8421, 8422), t)
    out = cl.promotion_decision(new, old, ret, t)
    assert out["decision"] == "reject"
    assert "retention" in out["rationale"]


def test_run_cycle_promotes_best_passing_candidate(monkeypatch, tmp_path):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    gen = cl.build_generation("pool", 1, ("discovery", "finite"), _plan())
    calls = []

    def fake_eval(cand, generation, thresholds, **kw):
        calls.append(cand["candidate_id"])
        mean = 5.0 if cand["training_rng"] == 0 else 9.0
        return {"decision": "promote", "arch": cand["arch"],
                "training_rng": cand["training_rng"],
                "new": {"mean": mean}, "old": {"mean": 1.0},
                "retention": {"mean": 1.0}, "actor_sha256": "h"}

    monkeypatch.setattr(cl, "evaluate_candidate", fake_eval)
    manifest = cl.run_cycle("cyc", gen, "fixed", (0, 1), cl.GateThresholds(),
                            scorer="s.pkl", steps=10, threads=1, iters=1,
                            eps_per_iter=2, manifest_dir=tmp_path)
    assert manifest["status"] == "promoted"
    assert manifest["promoted"]["new_suite_mean"] == 9.0
    assert len(manifest["decisions"]) == 2
    assert len(calls) == 2
    saved = json.loads((tmp_path / "cyc" / "cycle_manifest.json").read_text())
    assert saved["promoted"]["candidate_id"].endswith("rng1")
    assert saved["generation"]["source_commit"] == "deadbeef"


def test_run_cycle_rejects_when_no_candidate_passes(monkeypatch, tmp_path):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    gen = cl.build_generation("pool", 1, ("discovery", "finite"), _plan())

    def fake_eval(cand, generation, thresholds, **kw):
        return {"decision": "reject", "arch": cand["arch"],
                "training_rng": cand["training_rng"],
                "new": {"mean": -3.0}, "old": {"mean": 0.0},
                "retention": {"mean": 0.0}, "actor_sha256": "h"}

    monkeypatch.setattr(cl, "evaluate_candidate", fake_eval)
    manifest = cl.run_cycle("cyc", gen, "fixed", (0,), cl.GateThresholds(),
                            scorer="s.pkl", steps=10, threads=1, iters=1,
                            eps_per_iter=2, manifest_dir=tmp_path)
    assert manifest["status"] == "rejected"
    assert manifest["promoted"] is None
