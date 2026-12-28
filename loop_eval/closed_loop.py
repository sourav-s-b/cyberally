"""Versioned closed-loop adversarial retraining for CAGE4 Blue.

A *cycle* freezes a scenario-pool generation, trains Blue against that pool with
the strict Lancer coverage guard active, evaluates the retrained actor on fresh
new / old / retention held-out suites, and promotes or rejects it against the
Lancer+guard control with a predeclared paired gate. Everything is recorded in a
manifest: pool version, seed blocks, source commit, artifact hashes and the
decision. Training return alone is never treated as improvement.

The driver reuses the tested ``blue.training.architecture_compare`` train/eval
CLIs; it does not reimplement PPO. Pure planning/gating functions are importable
and unit-tested without torch.

Usage:
    python -m loop_eval.closed_loop plan  --cycle-id demo --generation 1
    python -m loop_eval.closed_loop run   --cycle-id demo --generation 1 \
        --train-seeds 8465 8466 8467 8468 --new-eval-seeds 8417 8418 \
        --old-eval-seeds 8419 8420 --retention-seeds 8421 8422 \
        --iters 6 --eps-per-iter 4 --steps 400
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from loop_eval.cycle_report import build_cycle_report, write_cycle_report

SCHEMA_VERSION = "cyberally-closed-loop-v1"

# Off-limits blocks, mirrored from the project seed ledger. A closed-loop cycle
# must never train on or evaluate with these.
PROTECTED_BLOCKS = (
    ("7809-8200 final evaluation block", 7809, 8200),
    ("8501+ reserved", 8501, 9999),
    ("8301-8400 finite Red", 8301, 8400),
    ("7801-7808 spent for decisions", 7801, 7808),
)

ARCH_ARMS = ("set", "fixed", "hybrid")
RED_REGIMES = ("discovery", "finite")
CONTROL_POLICY = "strict_lancer"
LEARNED_POLICY = "learned"


@dataclass(frozen=True)
class SeedPlan:
    """Four disjoint suites; the unit of a generation's seed allocation."""

    train: tuple[int, ...]
    new_eval: tuple[int, ...]
    old_eval: tuple[int, ...]
    retention: tuple[int, ...]

    def suites(self) -> dict[str, tuple[int, ...]]:
        return {"train": self.train, "new": self.new_eval,
                "old": self.old_eval, "retention": self.retention}


@dataclass(frozen=True)
class GateThresholds:
    """Predeclared promotion gate. All values are native-return points."""

    min_new_lower_bound: float = 0.0
    max_regression: float = 10.0  # old/retention may not fall more than this
    bootstrap_reps: int = 10000
    bootstrap_seed: int = 20261025


def validate_seed_plan(plan: SeedPlan) -> None:
    suites = plan.suites()
    for name, seeds in suites.items():
        if not seeds:
            raise ValueError(f"seed suite {name!r} is empty")
        if any(type(s) is not int or s < 0 for s in seeds):
            raise ValueError(f"seed suite {name!r} must hold nonnegative ints")
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"seed suite {name!r} has duplicates")
    flat = [s for seeds in suites.values() for s in seeds]
    if len(set(flat)) != len(flat):
        raise ValueError("train/new/old/retention suites must be disjoint")
    for label, lo, hi in PROTECTED_BLOCKS:
        hit = [s for s in flat if lo <= s <= hi]
        if hit:
            raise ValueError(f"seed plan touches protected block {label}: {hit}")


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip()


def build_generation(pool_id: str, generation: int, red_regimes: tuple[str, ...],
                     plan: SeedPlan, parent_generation: int | None = None) -> dict:
    """Freeze one versioned scenario-pool generation (Red regimes + seed plan)."""
    validate_seed_plan(plan)
    if not red_regimes or any(r not in RED_REGIMES for r in red_regimes):
        raise ValueError(f"red_regimes must be nonempty subsets of {RED_REGIMES}")
    if generation < 1:
        raise ValueError("generation must be >= 1")
    return {
        "schema_version": SCHEMA_VERSION,
        "pool_id": pool_id,
        "generation": generation,
        "parent_generation": parent_generation,
        "red_regimes": list(red_regimes),
        "red_schedule": "alternating_discovery_finite_each_iteration",
        "seed_plan": {k: list(v) for k, v in plan.suites().items()},
        "source_commit": source_commit(),
    }


def generate_candidates(generation: dict, arch: str,
                        training_rngs: tuple[int, ...],
                        out_root: str | Path) -> list[dict]:
    """One candidate model per independent training RNG, same pool generation.

    Candidates differ only by model/training seed; the pool (Red opponent and
    suite allocation) is shared so comparisons stay paired.
    """
    if arch not in ARCH_ARMS:
        raise ValueError(f"arch must be one of {ARCH_ARMS}")
    if not training_rngs:
        raise ValueError("need at least one training RNG candidate")
    root = Path(out_root)
    plan = generation["seed_plan"]
    candidates = []
    for rng in training_rngs:
        cid = f"{generation['pool_id']}-g{generation['generation']}-{arch}-rng{rng}"
        candidates.append({
            "schema_version": SCHEMA_VERSION,
            "candidate_id": cid,
            "pool_id": generation["pool_id"],
            "generation": generation["generation"],
            "arch": arch,
            "training_rng": rng,
            "out_dir": str(root / cid),
            "eval_dir": str(root / cid / "eval"),
            "train_seeds": list(plan["train"]),
            "new_eval_seeds": list(plan["new"]),
            "old_eval_seeds": list(plan["old"]),
            "retention_seeds": list(plan["retention"]),
        })
    return candidates


def _deltas(report: dict, red: str, seeds: tuple[int, ...],
            policy: str, control: str) -> np.ndarray:
    table = report["results"][red]
    return np.asarray(
        [table[policy][str(s)]["return"] - table[control][str(s)]["return"]
         for s in seeds], dtype=np.float64)


def paired_suite_stats(report: dict, seeds: tuple[int, ...],
                       thresholds: GateThresholds,
                       policy: str = LEARNED_POLICY,
                       control: str = CONTROL_POLICY) -> dict:
    """Paired (policy - control) deltas for one suite, bootstrapped, per Red."""
    per_red = {red: _deltas(report, red, seeds, policy, control)
               for red in RED_REGIMES}
    pooled = np.concatenate([per_red["discovery"], per_red["finite"]])
    rng = np.random.default_rng(thresholds.bootstrap_seed)
    ix = rng.integers(0, len(pooled), size=(thresholds.bootstrap_reps, len(pooled)))
    means = pooled[ix].mean(axis=1)
    lo, hi = (float(v) for v in np.quantile(means, [0.025, 0.975]))
    return {
        "n_pairs": int(len(pooled)),
        "mean": float(pooled.mean()),
        "win_fraction": float((pooled > 0).mean()),
        "bootstrap_95": [lo, hi],
        "by_red_mean": {red: float(x.mean()) for red, x in per_red.items()},
    }


def promotion_decision(new: dict, old: dict, retention: dict,
                       thresholds: GateThresholds) -> dict:
    """Promote only on a positive new-suite lower bound with no regression."""
    reasons = []
    if new["bootstrap_95"][0] <= thresholds.min_new_lower_bound:
        reasons.append(
            f"new-suite lower bound {new['bootstrap_95'][0]:.2f} <= "
            f"{thresholds.min_new_lower_bound:.2f}")
    if old["mean"] < -thresholds.max_regression:
        reasons.append(
            f"old-suite regression {old['mean']:.2f} < -{thresholds.max_regression:.2f}")
    if retention["mean"] < -thresholds.max_regression:
        reasons.append(
            f"retention regression {retention['mean']:.2f} < "
            f"-{thresholds.max_regression:.2f}")
    promote = not reasons
    return {
        "decision": "promote" if promote else "reject",
        "rationale": ("passes predeclared paired gate" if promote
                      else "; ".join(reasons)),
        "thresholds": asdict(thresholds),
    }


def _python() -> str:
    return sys.executable


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def _arch_cmd(mode: str, cand: dict, generation: dict, *,
              scorer: str, steps: int, threads: int, iters: int,
              eps_per_iter: int, experiment_tag: str) -> list[str]:
    plan = generation["seed_plan"]
    base = [_python(), "-m", "blue.training.architecture_compare", mode,
            "--arch", cand["arch"], "--scorer", scorer,
            "--train-seeds", *map(str, plan["train"]),
            "--steps", str(steps), "--threads", str(threads)]
    if mode == "train":
        return base + ["--out", cand["out_dir"], "--seed",
                       str(cand["training_rng"]), "--iters", str(iters),
                       "--eps-per-iter", str(eps_per_iter),
                       "--eval-seeds", *map(str, plan["new"]),
                       "--experiment-tag", experiment_tag]
    union = plan["new"] + plan["old"] + plan["retention"]
    return base + ["--model-dir", cand["out_dir"],
                   "--out", str(Path(cand["eval_dir"]) / "eval.json"),
                   "--eval-seeds", *map(str, union)]


def evaluate_candidate(cand: dict, generation: dict, thresholds: GateThresholds,
                       *, scorer: str, steps: int, threads: int, iters: int,
                       eps_per_iter: int, experiment_tag: str) -> dict:
    """Train one candidate and gate it on new / old / retention suites."""
    _run(_arch_cmd("train", cand, generation, scorer=scorer, steps=steps,
                   threads=threads, iters=iters, eps_per_iter=eps_per_iter,
                   experiment_tag=experiment_tag))
    _run(_arch_cmd("eval", cand, generation, scorer=scorer, steps=steps,
                   threads=threads, iters=iters, eps_per_iter=eps_per_iter,
                   experiment_tag=experiment_tag))
    report = json.loads((Path(cand["eval_dir"]) / "eval.json").read_text())
    plan = generation["seed_plan"]
    new = paired_suite_stats(report, tuple(plan["new"]), thresholds)
    old = paired_suite_stats(report, tuple(plan["old"]), thresholds)
    retention = paired_suite_stats(report, tuple(plan["retention"]), thresholds)
    decision = promotion_decision(new, old, retention, thresholds)
    return {**decision, "arch": cand["arch"],
            "training_rng": cand["training_rng"],
            "new": new, "old": old, "retention": retention,
            "actor_sha256": sha256(Path(cand["out_dir"]) / "actor.th")}


def run_cycle(cycle_id: str, generation: dict, arch: str,
              training_rngs: tuple[int, ...], thresholds: GateThresholds,
              *, scorer: str, steps: int, threads: int, iters: int,
              eps_per_iter: int, manifest_dir: str | Path) -> dict:
    """Generate candidates, retrain, gate each, and record the cycle manifest."""
    out_root = Path(manifest_dir) / cycle_id
    candidates = generate_candidates(generation, arch, training_rngs, out_root)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "cycle_id": cycle_id,
        "generation": generation,
        "candidates": candidates,
        "gate": asdict(thresholds),
        "status": "running",
        "decisions": [],
        "promoted": None,
    }
    manifest_path = out_root / "cycle_manifest.json"
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    passed = []
    eval_reports: dict[str, dict] = {}
    for cand in candidates:
        result = evaluate_candidate(
            cand, generation, thresholds, scorer=scorer, steps=steps,
            threads=threads, iters=iters, eps_per_iter=eps_per_iter,
            experiment_tag=f"closed-loop:{cycle_id}")
        manifest["decisions"].append({"candidate_id": cand["candidate_id"],
                                      **result})
        eval_path = Path(cand["eval_dir"]) / "eval.json"
        eval_reports[cand["candidate_id"]] = (
            json.loads(eval_path.read_text()) if eval_path.exists() else {})
        if result["decision"] == "promote":
            passed.append((result["new"]["mean"], cand["candidate_id"]))
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    if passed:
        best_mean, best_id = max(passed)
        manifest["promoted"] = {"candidate_id": best_id,
                                "new_suite_mean": best_mean}
        manifest["status"] = "promoted"
    else:
        manifest["status"] = "rejected"
    combined = build_cycle_report(manifest, eval_reports)
    combined_path = write_cycle_report(out_root / "cycle_report.json", combined)
    manifest["cycle_report"] = str(combined_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _plan_from_args(args) -> SeedPlan:
    return SeedPlan(train=tuple(args.train_seeds),
                    new_eval=tuple(args.new_eval_seeds),
                    old_eval=tuple(args.old_eval_seeds),
                    retention=tuple(args.retention_seeds))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "run"))
    p.add_argument("--cycle-id", required=True)
    p.add_argument("--pool-id", default="blue-scenario-pool-closed-loop")
    p.add_argument("--generation", type=int, default=1)
    p.add_argument("--parent-generation", type=int, default=None)
    p.add_argument("--red-regimes", nargs="+", default=list(RED_REGIMES))
    p.add_argument("--arch", choices=ARCH_ARMS, default="fixed")
    p.add_argument("--training-rngs", type=int, nargs="+", default=[0])
    p.add_argument("--train-seeds", type=int, nargs="+",
                   default=[8465, 8466, 8467, 8468])
    p.add_argument("--new-eval-seeds", type=int, nargs="+", default=[8417, 8418])
    p.add_argument("--old-eval-seeds", type=int, nargs="+", default=[8419, 8420])
    p.add_argument("--retention-seeds", type=int, nargs="+", default=[8421, 8422])
    p.add_argument("--scorer", default="blue/results/event_time_rl/scorer.pkl")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--iters", type=int, default=6)
    p.add_argument("--eps-per-iter", type=int, default=4)
    p.add_argument("--min-new-lower-bound", type=float, default=0.0)
    p.add_argument("--max-regression", type=float, default=10.0)
    p.add_argument("--bootstrap-reps", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=20261025)
    p.add_argument("--manifest-dir", default="blue/results/closed_loop")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    plan = _plan_from_args(args)
    generation = build_generation(args.pool_id, args.generation,
                                  tuple(args.red_regimes), plan,
                                  args.parent_generation)
    thresholds = GateThresholds(
        min_new_lower_bound=args.min_new_lower_bound,
        max_regression=args.max_regression,
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_seed=args.bootstrap_seed)
    if args.mode == "plan":
        candidates = generate_candidates(
            generation, args.arch, tuple(args.training_rngs),
            Path(args.manifest_dir) / args.cycle_id)
        print(json.dumps({"generation": generation, "candidates": candidates,
                          "gate": asdict(thresholds)}, indent=2))
        return 0
    manifest = run_cycle(
        args.cycle_id, generation, args.arch, tuple(args.training_rngs),
        thresholds, scorer=args.scorer, steps=args.steps, threads=args.threads,
        iters=args.iters, eps_per_iter=args.eps_per_iter,
        manifest_dir=args.manifest_dir)
    print(json.dumps({"cycle_id": args.cycle_id, "status": manifest["status"],
                      "promoted": manifest["promoted"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
