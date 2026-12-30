"""Unit tests for the versioned closed-loop retraining driver (no torch)."""
from __future__ import annotations

import json

import pytest

from loop_eval import closed_loop as cl


def _compact_plan():
    """Production-shaped seed block (8201-8210, span 10, inside safe window)."""
    return cl.SeedPlan(train=(8201, 8202, 8203, 8204),
                       new_eval=(8205, 8206), old_eval=(8207, 8208),
                       retention=(8209, 8210))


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


def test_build_generation_records_attacker_spec(monkeypatch):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    gen = cl.build_generation(
        "pool", 1, ("discovery", "finite"), _plan(),
        attacker_kind="llm", attacker_pool_path="pool.json",
        llm_models=["qwen2.5:3b"])
    assert gen["attacker_kind"] == "llm"
    assert gen["attacker_spec"]["kind"] == "llm"
    assert gen["attacker_spec"]["pool_path"] == "pool.json"
    assert gen["attacker_spec"]["llm_models"] == ["qwen2.5:3b"]


def test_build_generation_rejects_bad_attacker_kind(monkeypatch):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    with pytest.raises(ValueError, match="attacker_kind"):
        cl.build_generation("pool", 1, ("discovery", "finite"), _plan(), attacker_kind="bogus")


def test_generate_candidates_carries_init_model_dir(monkeypatch):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    gen = cl.build_generation("pool", 2, ("discovery", "finite"), _plan(), parent_generation=1)
    cands = cl.generate_candidates(gen, "fixed", (0,), "out", init_model_dir="prev/model")
    assert cands[0]["init_model_dir"] == "prev/model"


def test_offset_plan_is_disjoint_and_deterministic():
    base = _compact_plan()
    p1 = cl._offset_plan(base, 1)
    p2 = cl._offset_plan(base, 2)
    assert p1 == base
    assert p2.train == (8211, 8212, 8213, 8214)
    assert p2.new_eval == (8215, 8216)
    # no overlap across generations for this base
    flat1 = {s for suite in p1.suites().values() for s in suite}
    flat2 = {s for suite in p2.suites().values() for s in suite}
    assert flat1.isdisjoint(flat2)


def test_offset_plan_keeps_train_seeds_disjoint_from_earlier_eval():
    base = _compact_plan()
    blocks = [cl._offset_plan(base, g, hold_generations=2)
              for g in range(1, 5)]
    # gen1/gen2 share the base block (hold 2); gen3/gen4 share the next block.
    assert blocks[0] == blocks[1] == base
    assert blocks[2] == blocks[3]
    assert blocks[2].train == (8211, 8212, 8213, 8214)
    earlier_eval = (set(base.new_eval) | set(base.old_eval)
                    | set(base.retention))
    assert set(blocks[2].train).isdisjoint(earlier_eval)
    flat0 = {s for suite in blocks[0].suites().values() for s in suite}
    flat2 = {s for suite in blocks[2].suites().values() for s in suite}
    assert flat0.isdisjoint(flat2)


def test_run_evolution_three_generations_carries_promoted(monkeypatch, tmp_path):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    seen = []

    def fake_run_cycle(*, cycle_id, generation, init_model_dir=None, **kw):
        seen.append({"cycle_id": cycle_id, "gen": generation["generation"], "init": init_model_dir})
        promoted = {"candidate_id": f"{cycle_id}-cand", "new_suite_mean": 1.0}
        # create fake candidate dir so carry-forward path is real-ish
        cand_dir = tmp_path / cycle_id / f"{cycle_id}-cand"
        cand_dir.mkdir(parents=True, exist_ok=True)
        (cand_dir / "actor.th").write_bytes(b"x")
        return {"status": "promoted", "promoted": promoted, "generation": generation}

    monkeypatch.setattr(cl, "run_cycle", fake_run_cycle)
    evo = cl.run_evolution(
        cycle_prefix="demo", pool_id="pool", generations=3,
        base_plan=_compact_plan(),
        arch="fixed", training_rngs=(0,), thresholds=cl.GateThresholds(),
        scorer="s.pkl", steps=200, threads=1, iters=50, eps_per_iter=8,
        manifest_dir=tmp_path, dry_run=True)

    assert evo["status"] == "complete"
    assert len(evo["rounds"]) == 3
    assert [r["generation"] for r in evo["rounds"]] == [1, 2, 3]
    # gen1 had no init, gen2 got gen1 promoted, gen3 got gen2 promoted
    assert seen[0]["init"] is None
    assert seen[1]["init"].endswith("demo-g1/demo-g1-cand")
    assert seen[2]["init"].endswith("demo-g2/demo-g2-cand")
    assert evo["final_promoted"].endswith("demo-g3/demo-g3-cand")
    saved = json.loads((tmp_path / "demo_evolution.json").read_text())
    assert saved["status"] == "complete"
    assert len(saved["rounds"]) == 3


def test_run_evolution_stops_on_reject_when_requested(monkeypatch, tmp_path):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    calls = []

    def fake_run_cycle(*, cycle_id, generation, init_model_dir=None, **kw):
        calls.append(generation["generation"])
        return {"status": "rejected", "promoted": None, "generation": generation}

    monkeypatch.setattr(cl, "run_cycle", fake_run_cycle)
    evo = cl.run_evolution(
        cycle_prefix="demo", pool_id="pool", generations=3, base_plan=_plan(),
        arch="fixed", training_rngs=(0,), thresholds=cl.GateThresholds(),
        scorer="s.pkl", steps=10, threads=1, iters=1, eps_per_iter=2,
        manifest_dir=tmp_path, stop_on_reject=True, dry_run=True)
    assert evo["status"] == "stopped_on_reject"
    assert calls == [1]
    assert len(evo["rounds"]) == 1


def test_run_evolution_carries_forward_last_promoted_on_reject(monkeypatch, tmp_path):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    seen = []

    def fake_run_cycle(*, cycle_id, generation, init_model_dir=None, **kw):
        seen.append(init_model_dir)
        gen = generation["generation"]
        if gen == 1:
            cand_dir = tmp_path / cycle_id / f"{cycle_id}-cand"
            cand_dir.mkdir(parents=True, exist_ok=True)
            return {"status": "promoted", "promoted": {"candidate_id": f"{cycle_id}-cand", "new_suite_mean": 1.0}}
        return {"status": "rejected", "promoted": None}

    monkeypatch.setattr(cl, "run_cycle", fake_run_cycle)
    evo = cl.run_evolution(
        cycle_prefix="demo", pool_id="pool", generations=3,
        base_plan=_compact_plan(),
        arch="fixed", training_rngs=(0,), thresholds=cl.GateThresholds(),
        scorer="s.pkl", steps=200, threads=1, iters=50, eps_per_iter=8,
        manifest_dir=tmp_path, dry_run=True)
    assert evo["status"] == "complete"
    assert seen[0] is None
    assert seen[1].endswith("demo-g1/demo-g1-cand")  # promoted g1 carried
    assert seen[2].endswith("demo-g1/demo-g1-cand")  # g2 rejected, still carry g1


def test_run_cycle_dry_run_writes_manifest_without_commands(monkeypatch, tmp_path):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    gen = cl.build_generation("pool", 1, ("discovery", "finite"), _plan())
    # no monkeypatch of evaluate_candidate: dry_run should avoid subprocess and still write
    # but evaluate_candidate will try to read eval.json; dry_run path creates placeholder.
    manifest = cl.run_cycle(
        "cyc", gen, "fixed", (0,), cl.GateThresholds(),
        scorer="s.pkl", steps=10, threads=1, iters=1, eps_per_iter=2,
        manifest_dir=tmp_path, dry_run=True)
    assert manifest["dry_run"] is True
    assert manifest["status"] in ("promoted", "rejected")
    assert (tmp_path / "cyc" / "cycle_manifest.json").exists()
    assert (tmp_path / "cyc" / "cycle_report.json").exists()


def test_arch_cmd_includes_init_model_dir(monkeypatch):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    gen = cl.build_generation("pool", 2, ("discovery", "finite"), _plan(), parent_generation=1)
    cand = cl.generate_candidates(gen, "fixed", (0,), "out", init_model_dir="prev/model")[0]
    cmd = cl._arch_cmd("train", cand, gen, scorer="s.pkl", steps=10, threads=1,
                       iters=1, eps_per_iter=2, experiment_tag="t")
    assert "--init-model-dir" in cmd
    assert cmd[cmd.index("--init-model-dir") + 1] == "prev/model"
    eval_cmd = cl._arch_cmd("eval", cand, gen, scorer="s.pkl", steps=10, threads=1,
                            iters=1, eps_per_iter=2, experiment_tag="t")
    assert "--init-model-dir" not in eval_cmd


def test_main_evolve_dry_run_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    rc = cl.main([
        "evolve", "--cycle-prefix", "demo", "--generations", "2",
        "--manifest-dir", str(tmp_path), "--dry-run",
        "--train-seeds", "8201", "8202", "8203", "8204",
        "--new-eval-seeds", "8205", "8206",
        "--old-eval-seeds", "8207", "8208",
        "--retention-seeds", "8209", "8210",
        "--steps", "200", "--iters", "50", "--eps-per-iter", "8",
        "--attacker-kind", "llm", "--llm-models", "qwen2.5:3b",
    ])
    assert rc == 0
    evo = json.loads((tmp_path / "demo_evolution.json").read_text())
    assert evo["status"] == "complete"
    assert len(evo["rounds"]) == 2
    assert evo["attacker_kind"] == "llm"
    assert evo["rounds"][0]["manifest_path"].endswith("demo-g1/cycle_manifest.json")
    g1 = json.loads((tmp_path / "demo-g1" / "cycle_manifest.json").read_text())
    assert g1["generation"]["attacker_kind"] == "llm"
    assert g1["generation"]["attacker_spec"]["llm_models"] == ["qwen2.5:3b"]


def test_source_commit_fallback_without_git(monkeypatch):
    import subprocess
    def boom(*a, **k):
        raise subprocess.CalledProcessError(128, ["git"])
    monkeypatch.setattr(cl.subprocess, "check_output", boom)
    monkeypatch.setenv("CYBERALLY_SOURCE_COMMIT", "envsha")
    assert cl.source_commit() == "envsha"
    monkeypatch.delenv("CYBERALLY_SOURCE_COMMIT", raising=False)
    assert cl.source_commit() == "unknown"


def test_paired_stats_include_per_red_breakdowns():
    rep = _report([5, 5], [5, 5], [5, 5])
    stats = cl.paired_suite_stats(rep, (8417, 8418),
                                  cl.GateThresholds(bootstrap_reps=200))
    assert stats["n_pairs"] == 4
    assert set(stats["by_red"]) == {"discovery", "finite"}
    for red in ("discovery", "finite"):
        assert stats["by_red"][red]["n_pairs"] == 2
        assert stats["by_red"][red]["mean"] == pytest.approx(5.0)
        assert len(stats["by_red"][red]["deltas"]) == 2


def test_credible_retention_gate_requires_significant_and_large_regression():
    new = {"mean": 8.0, "bootstrap_95": [1.0, 15.0]}
    old = {"mean": 0.0, "bootstrap_95": [-5.0, 5.0]}
    uncertain_ret = {"mean": -19.25, "bootstrap_95": [-36.0, 4.75]}
    credible_ret = {"mean": -19.25, "bootstrap_95": [-36.0, -2.0]}

    mean_t = cl.GateThresholds(retention_gate="mean")
    credible_t = cl.GateThresholds(retention_gate="credible")
    assert cl.promotion_decision(
        new, old, uncertain_ret, mean_t)["decision"] == "reject"
    # Point mean is below -10 but the CI still overlaps none of the gain:
    # only practical + statistical evidence rejects under 'credible'.
    assert cl.promotion_decision(
        new, old, uncertain_ret, credible_t)["decision"] == "promote"
    rejected = cl.promotion_decision(
        new, old, credible_ret, credible_t)
    assert rejected["decision"] == "reject"
    assert "credible retention regression" in rejected["rationale"]
    # A small but statistically certain regression is not practically large.
    small_ret = {"mean": -5.0, "bootstrap_95": [-6.0, -4.0]}
    assert cl.promotion_decision(
        new, old, small_ret, credible_t)["decision"] == "promote"


def test_gate_thresholds_reject_unknown_retention_gate():
    with pytest.raises(ValueError, match="retention_gate"):
        cl.GateThresholds(retention_gate="bogus")


def test_offset_plan_auto_span_and_evolution_threading(monkeypatch, tmp_path):
    base = _compact_plan()
    plan2 = cl._offset_plan(base, 2)
    assert plan2.train == (8211, 8212, 8213, 8214)
    assert plan2.new_eval == (8215, 8216)
    cl.validate_seed_plan(plan2)

    seen = []
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")

    def fake_run_cycle(*, cycle_id, generation, **kw):
        seen.append(generation["seed_plan"])
        return {"status": "rejected", "promoted": None,
                "generation": generation}

    monkeypatch.setattr(cl, "run_cycle", fake_run_cycle)
    cl.run_evolution(
        cycle_prefix="demo", pool_id="pool", generations=2,
        base_plan=base, arch="fixed", training_rngs=(0,),
        thresholds=cl.GateThresholds(), scorer="s.pkl", steps=200,
        threads=1, iters=50, eps_per_iter=8, manifest_dir=tmp_path,
        dry_run=True)
    assert seen[0]["train"] == [8201, 8202, 8203, 8204]
    assert seen[1]["train"] == [8211, 8212, 8213, 8214]


def test_offset_plan_can_hold_seed_block_for_multiple_generations():
    base = _compact_plan()
    p1 = cl._offset_plan(base, 1, hold_generations=2)
    p2 = cl._offset_plan(base, 2, hold_generations=2)
    p3 = cl._offset_plan(base, 3, hold_generations=2)
    p4 = cl._offset_plan(base, 4, hold_generations=2)
    p5 = cl._offset_plan(base, 5, hold_generations=2)
    assert p1 == p2 == base
    assert p3 == p4
    assert p3.train == (8211, 8212, 8213, 8214)
    assert p5.train == (8221, 8222, 8223, 8224)
    with pytest.raises(ValueError, match="hold_generations"):
        cl._offset_plan(base, 1, hold_generations=0)


def test_arch_cmd_uses_fixed_horizon_for_all_candidates(monkeypatch):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    gen = cl.build_generation("pool", 1, ("discovery", "finite"), _plan())
    cand = cl.generate_candidates(gen, "fixed", (0,), "out")[0]
    cand["steps"] = 20
    cmd = cl._arch_cmd("train", cand, gen, scorer="s.pkl", steps=200,
                       threads=1, iters=50, eps_per_iter=8,
                       experiment_tag="t")
    assert cmd[cmd.index("--steps") + 1] == "200"
    eval_cmd = cl._arch_cmd("eval", cand, gen, scorer="s.pkl", steps=200,
                            threads=1, iters=50, eps_per_iter=8,
                            experiment_tag="t")
    assert eval_cmd[eval_cmd.index("--steps") + 1] == "200"


def test_arch_cmd_includes_device(monkeypatch):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    gen = cl.build_generation("pool", 1, ("discovery", "finite"), _plan())
    cand = cl.generate_candidates(gen, "fixed", (0,), "out")[0]
    cmd = cl._arch_cmd("train", cand, gen, scorer="s.pkl", steps=10,
                       threads=1, iters=1, eps_per_iter=2,
                       experiment_tag="t", device="cuda")
    assert cmd[cmd.index("--device") + 1] == "cuda"
    with pytest.raises(ValueError, match="device"):
        cl._arch_cmd("eval", cand, gen, scorer="s.pkl", steps=10,
                     threads=1, iters=1, eps_per_iter=2,
                     experiment_tag="t", device="tpu")


def test_run_evolution_threads_device_and_seed_hold(monkeypatch, tmp_path):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    seen = []

    def fake_run_cycle(*, cycle_id, generation, device="cpu", **kw):
        seen.append((generation["generation"],
                     generation["seed_plan"]["train"], device))
        return {"status": "rejected", "promoted": None,
                "generation": generation}

    monkeypatch.setattr(cl, "run_cycle", fake_run_cycle)
    evo = cl.run_evolution(
        cycle_prefix="demo", pool_id="pool", generations=4,
        base_plan=_compact_plan(), arch="fixed", training_rngs=(0,),
        thresholds=cl.GateThresholds(), scorer="s.pkl", steps=200,
        threads=1, iters=50, eps_per_iter=8, manifest_dir=tmp_path,
        seed_hold_generations=2, device="cuda", dry_run=True)
    assert [x[0] for x in seen] == [1, 2, 3, 4]
    assert seen[0][1] == seen[1][1]
    assert seen[2][1] == seen[3][1]
    assert seen[2][1][0] == seen[0][1][0] + 10
    assert all(x[2] == "cuda" for x in seen)
    assert evo["seed_hold_generations"] == 2
    assert evo["device"] == "cuda"
