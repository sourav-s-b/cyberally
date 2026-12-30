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
    python -m loop_eval.closed_loop evolve --cycle-prefix demo --generations 3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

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
ATTACKER_KINDS = ("scripted", "llm", "mixed")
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
    """Predeclared promotion gate. All values are native-return points.

    ``retention_gate`` selects how the retention suite rejects:
    ``mean`` (legacy) rejects whenever the point mean falls more than
    ``max_regression``; ``credible`` rejects only when the point mean is
    beyond ``max_regression`` AND the pooled bootstrap 95% upper bound is
    below zero (practical and statistical evidence of regression).
    """

    min_new_lower_bound: float = 0.0
    max_regression: float = 10.0  # old/retention may not fall more than this
    bootstrap_reps: int = 10000
    bootstrap_seed: int = 20261025
    retention_gate: str = "mean"

    def __post_init__(self) -> None:
        if self.retention_gate not in ("mean", "credible"):
            raise ValueError(
                "retention_gate must be 'mean' or 'credible', got "
                f"{self.retention_gate!r}")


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
    """Return git HEAD, or an explicit env override/fallback when no repo exists.

    Kaggle kernels run from a copied source tree without .git, so a hard git
    failure should not abort an otherwise valid run.
    """
    import os
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return os.environ.get("CYBERALLY_SOURCE_COMMIT", "unknown")


def build_generation(pool_id: str, generation: int, red_regimes: tuple[str, ...],
                     plan: SeedPlan, parent_generation: int | None = None,
                     *, attacker_kind: str = "scripted",
                     attacker_pool_path: str | None = None,
                     llm_models: tuple[str, ...] | list[str] = (),
                     attacker_spec: dict[str, Any] | None = None) -> dict:
    """Freeze one versioned scenario-pool generation (Red regimes + seed plan)."""
    validate_seed_plan(plan)
    if not red_regimes or any(r not in RED_REGIMES for r in red_regimes):
        raise ValueError(f"red_regimes must be nonempty subsets of {RED_REGIMES}")
    if generation < 1:
        raise ValueError("generation must be >= 1")
    if attacker_kind not in ATTACKER_KINDS:
        raise ValueError(f"attacker_kind must be one of {ATTACKER_KINDS}")
    spec = dict(attacker_spec or {})
    spec.setdefault("kind", attacker_kind)
    spec.setdefault("pool_path", attacker_pool_path)
    spec.setdefault("llm_models", list(llm_models))
    spec.setdefault("red_regimes", list(red_regimes))
    return {
        "schema_version": SCHEMA_VERSION,
        "pool_id": pool_id,
        "generation": generation,
        "parent_generation": parent_generation,
        "red_regimes": list(red_regimes),
        "red_schedule": "alternating_discovery_finite_each_iteration",
        "attacker_kind": attacker_kind,
        "attacker_spec": spec,
        "seed_plan": {k: list(v) for k, v in plan.suites().items()},
        "source_commit": source_commit(),
    }


def generate_candidates(generation: dict, arch: str,
                        training_rngs: tuple[int, ...],
                        out_root: str | Path,
                        *, init_model_dir: str | Path | None = None) -> list[dict]:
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
            "init_model_dir": None if init_model_dir is None else str(init_model_dir),
            "train_seeds": list(plan["train"]),
            "new_eval_seeds": list(plan["new"]),
            "old_eval_seeds": list(plan["old"]),
            "retention_seeds": list(plan["retention"]),
        })
    return candidates


_CANDIDATE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")


def prepare_explicit_candidates(candidates: list[dict], generation: dict,
                                out_root: str | Path,
                                init_model_dir: str | Path | None = None) -> list[dict]:
    """Normalize externally proposed candidates (e.g. validated LLM output).

    Candidate-controlled fields are limited to the bounded genome; output paths,
    seed suites and the carry-forward init path are assigned by the driver.
    """
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidate provider returned no candidates")
    root = Path(out_root)
    plan = generation["seed_plan"]
    normalized: list[dict] = []
    seen_ids: set[str] = set()
    for i, raw in enumerate(candidates):
        if not isinstance(raw, dict):
            raise ValueError("candidate must be an object")
        params = raw.get("params") if isinstance(raw.get("params"), dict) else {}
        arch = raw.get("arch", params.get("arch"))
        if arch not in ARCH_ARMS:
            raise ValueError(f"arch must be one of {ARCH_ARMS}")
        rng = raw.get("training_rng", params.get("training_rng"))
        if type(rng) is not int or rng < 0:
            raise ValueError("training_rng must be a nonnegative integer")
        cid = raw.get("candidate_id") or (
            f"{generation['pool_id']}-g{generation['generation']}-c{i:03d}")
        if (not isinstance(cid, str) or not _CANDIDATE_ID_RE.match(cid)
                or cid in seen_ids):
            raise ValueError(f"invalid or duplicate candidate_id: {cid!r}")
        seen_ids.add(cid)
        rec = {
            "schema_version": SCHEMA_VERSION,
            "candidate_id": cid,
            "pool_id": generation["pool_id"],
            "generation": generation["generation"],
            "arch": arch,
            "training_rng": rng,
            "out_dir": str(root / cid),
            "eval_dir": str(root / cid / "eval"),
            "init_model_dir": None if init_model_dir is None else str(init_model_dir),
            "train_seeds": list(plan["train"]),
            "new_eval_seeds": list(plan["new"]),
            "old_eval_seeds": list(plan["old"]),
            "retention_seeds": list(plan["retention"]),
        }
        for key in ("iters", "eps_per_iter", "steps"):
            value = raw.get(key, params.get(key))
            if value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"candidate {key} must be a positive integer")
            rec[key] = value
        for key in ("llm", "notes", "parent_id"):
            if key in raw:
                rec[key] = raw[key]
        normalized.append(rec)
    return normalized


def _candidate_int(cand: dict, key: str, default: int) -> int:
    value = cand.get(key, default)
    if type(value) is not int or value < 1:
        raise ValueError(f"candidate {key} must be a positive integer")
    return value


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
    by_red = {}
    for i, red in enumerate(RED_REGIMES):
        vals = per_red[red]
        if len(vals):
            rng_r = np.random.default_rng(thresholds.bootstrap_seed + i + 1)
            ix_r = rng_r.integers(0, len(vals),
                                  size=(thresholds.bootstrap_reps, len(vals)))
            means_r = vals[ix_r].mean(axis=1)
            lo_r, hi_r = (float(v) for v in
                          np.quantile(means_r, [0.025, 0.975]))
            win_r = float((vals > 0).mean())
        else:
            lo_r = hi_r = 0.0
            win_r = 0.0
        by_red[red] = {
            "n_pairs": int(len(vals)),
            "mean": float(vals.mean()) if len(vals) else 0.0,
            "win_fraction": win_r,
            "bootstrap_95": [lo_r, hi_r],
            "deltas": [float(v) for v in vals],
        }
    return {
        "n_pairs": int(len(pooled)),
        "mean": float(pooled.mean()),
        "win_fraction": float((pooled > 0).mean()),
        "bootstrap_95": [lo, hi],
        "by_red_mean": {red: float(x.mean()) for red, x in per_red.items()},
        "by_red": by_red,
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
    if thresholds.retention_gate == "mean":
        if retention["mean"] < -thresholds.max_regression:
            reasons.append(
                f"retention regression {retention['mean']:.2f} < "
                f"-{thresholds.max_regression:.2f}")
    else:
        ci = retention.get("bootstrap_95")
        if (retention["mean"] < -thresholds.max_regression
                and ci is not None and ci[1] < 0):
            reasons.append(
                f"credible retention regression {retention['mean']:.2f} < "
                f"-{thresholds.max_regression:.2f} with 95% upper bound "
                f"{ci[1]:.2f} < 0")
    promote = not reasons
    return {
        "decision": "promote" if promote else "reject",
        "rationale": ("passes predeclared paired gate" if promote
                      else "; ".join(reasons)),
        "thresholds": asdict(thresholds),
    }


def _python() -> str:
    return sys.executable


def _run(cmd: list[str], *, run_cmd: Callable[[list[str]], None] | None = None,
         dry_run: bool = False) -> None:
    print("+", " ".join(cmd), flush=True)
    if dry_run:
        return
    if run_cmd is not None:
        run_cmd(cmd)
        return
    subprocess.run(cmd, check=True)


def _arch_cmd(mode: str, cand: dict, generation: dict, *,
              scorer: str, steps: int, threads: int, iters: int,
              eps_per_iter: int, experiment_tag: str,
              device: str = "cpu") -> list[str]:
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'")
    plan = generation["seed_plan"]
    # The evaluation horizon is fixed for every candidate: use the shared
    # ``steps`` value, ignoring any per-candidate ``steps``.
    cand_iters = _candidate_int(cand, "iters", iters)
    cand_eps = _candidate_int(cand, "eps_per_iter", eps_per_iter)
    base = [_python(), "-m", "blue.training.architecture_compare", mode,
            "--arch", cand["arch"], "--scorer", scorer,
            "--train-seeds", *map(str, plan["train"]),
            "--steps", str(steps), "--threads", str(threads),
            "--device", device]
    if mode == "train":
        cmd = base + ["--out", cand["out_dir"], "--seed",
                      str(cand["training_rng"]), "--iters", str(cand_iters),
                      "--eps-per-iter", str(cand_eps),
                      "--eval-seeds", *map(str, plan["new"]),
                      "--experiment-tag", experiment_tag]
        init = cand.get("init_model_dir")
        if init:
            cmd += ["--init-model-dir", str(init)]
        return cmd
    union = plan["new"] + plan["old"] + plan["retention"]
    return base + ["--model-dir", cand["out_dir"],
                   "--out", str(Path(cand["eval_dir"]) / "eval.json"),
                   "--eval-seeds", *map(str, union)]


def evaluate_candidate(cand: dict, generation: dict, thresholds: GateThresholds,
                       *, scorer: str, steps: int, threads: int, iters: int,
                       eps_per_iter: int, experiment_tag: str,
                       device: str = "cpu",
                       run_cmd: Callable[[list[str]], None] | None = None,
                       dry_run: bool = False) -> dict:
    """Train one candidate and gate it on new / old / retention suites."""
    _run(_arch_cmd("train", cand, generation, scorer=scorer, steps=steps,
                   threads=threads, iters=iters, eps_per_iter=eps_per_iter,
                   experiment_tag=experiment_tag, device=device),
         run_cmd=run_cmd, dry_run=dry_run)
    _run(_arch_cmd("eval", cand, generation, scorer=scorer, steps=steps,
                   threads=threads, iters=iters, eps_per_iter=eps_per_iter,
                   experiment_tag=experiment_tag, device=device),
         run_cmd=run_cmd, dry_run=dry_run)
    eval_path = Path(cand["eval_dir"]) / "eval.json"
    if dry_run and not eval_path.exists():
        # Dry-run: emit a placeholder report so the manifest is structurally valid.
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        placeholder = {"results": {r: {CONTROL_POLICY: {}, LEARNED_POLICY: {}}
                                   for r in RED_REGIMES}}
        for red in RED_REGIMES:
            for suite in ("new", "old", "retention"):
                for seed in generation["seed_plan"][suite]:
                    placeholder["results"][red][CONTROL_POLICY][str(seed)] = {"return": 0.0}
                    placeholder["results"][red][LEARNED_POLICY][str(seed)] = {"return": 0.0}
        eval_path.write_text(json.dumps(placeholder, indent=2) + "\n")
        actor = Path(cand["out_dir"]) / "actor.th"
        actor.parent.mkdir(parents=True, exist_ok=True)
        if not actor.exists():
            actor.write_bytes(b"dry-run-placeholder")
    report = json.loads(eval_path.read_text())
    plan = generation["seed_plan"]
    new = paired_suite_stats(report, tuple(plan["new"]), thresholds)
    old = paired_suite_stats(report, tuple(plan["old"]), thresholds)
    retention = paired_suite_stats(report, tuple(plan["retention"]), thresholds)
    decision = promotion_decision(new, old, retention, thresholds)
    actor_path = Path(cand["out_dir"]) / "actor.th"
    return {**decision, "arch": cand["arch"],
            "training_rng": cand["training_rng"],
            "device": device,
            "params": {
                "iters": _candidate_int(cand, "iters", iters),
                "eps_per_iter": _candidate_int(cand, "eps_per_iter", eps_per_iter),
                "steps": _candidate_int(cand, "steps", steps),
            },
            "llm": cand.get("llm"),
            "new": new, "old": old, "retention": retention,
            "actor_sha256": sha256(actor_path) if actor_path.exists() else None}


def run_cycle(cycle_id: str, generation: dict, arch: str,
              training_rngs: tuple[int, ...], thresholds: GateThresholds,
              *, scorer: str, steps: int, threads: int, iters: int,
              eps_per_iter: int, manifest_dir: str | Path,
              init_model_dir: str | Path | None = None,
              run_cmd: Callable[[list[str]], None] | None = None,
              dry_run: bool = False,
              device: str = "cpu",
              candidates: list[dict] | None = None) -> dict:
    """Generate candidates, retrain, gate each, and record the cycle manifest."""
    out_root = Path(manifest_dir) / cycle_id
    if candidates is None:
        candidates = generate_candidates(generation, arch, training_rngs,
                                         out_root, init_model_dir=init_model_dir)
    else:
        candidates = prepare_explicit_candidates(
            candidates, generation, out_root, init_model_dir=init_model_dir)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "cycle_id": cycle_id,
        "generation": generation,
        "candidates": candidates,
        "gate": asdict(thresholds),
        "status": "running",
        "dry_run": bool(dry_run),
        "device": device,
        "init_model_dir": None if init_model_dir is None else str(init_model_dir),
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
            experiment_tag=f"closed-loop:{cycle_id}",
            device=device, run_cmd=run_cmd, dry_run=dry_run)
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


def plan_offset(base: SeedPlan, *, generation: int,
                hold_generations: int = 1) -> int:
    """Per-generation seed offset that keeps generations disjoint.

    The offset advances by the full span of the base plan (max seed - min seed
    + 1), so a shifted generation can never reuse a seed from the base plan or
    from any other generation's train/new/old/retention suites.
    """
    if generation < 1:
        raise ValueError("generation must be >= 1")
    if hold_generations < 1:
        raise ValueError("hold_generations must be >= 1")
    seeds = [s for suite in base.suites().values() for s in suite]
    if not seeds:
        raise ValueError("seed plan must not be empty")
    span = max(seeds) - min(seeds) + 1
    return ((generation - 1) // hold_generations) * span


def _offset_plan(base: SeedPlan, generation: int, *,
                 hold_generations: int = 1) -> SeedPlan:
    """Deterministically offset a base seed plan per generation.

    Keeps suites disjoint within generation and across generations: the offset
    is derived from the base plan span so no seed can be reused for a different
    suite or generation. With ``hold_generations > 1`` the same seed block is
    reused for that many consecutive generations before shifting, so a
    generation can consolidate learning on fixed training data before the data
    block changes. Raises if a shifted plan hits a protected block.
    """
    if generation < 1:
        raise ValueError("generation must be >= 1")
    if hold_generations < 1:
        raise ValueError("hold_generations must be >= 1")
    off = plan_offset(base, generation=generation,
                      hold_generations=hold_generations)
    def shift(xs: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(int(x) + off for x in xs)
    plan = SeedPlan(train=shift(base.train), new_eval=shift(base.new_eval),
                    old_eval=shift(base.old_eval), retention=shift(base.retention))
    validate_seed_plan(plan)
    return plan


def _compact_stats(stats: dict | None) -> dict | None:
    if not isinstance(stats, dict):
        return None
    keys = ("n_pairs", "mean", "median", "win_fraction", "bootstrap_95",
            "by_red_mean")
    return {k: stats.get(k) for k in keys if k in stats}


def _history_record(manifest: dict, generation_number: int) -> dict:
    entry = {
        "generation": generation_number,
        "cycle_id": manifest.get("cycle_id"),
        "status": manifest.get("status"),
        "promoted": manifest.get("promoted"),
        "candidates": [],
    }
    for decision in manifest.get("decisions", []) or []:
        entry["candidates"].append({
            "candidate_id": decision.get("candidate_id"),
            "arch": decision.get("arch"),
            "training_rng": decision.get("training_rng"),
            "params": decision.get("params"),
            "llm": decision.get("llm"),
            "decision": decision.get("decision"),
            "rationale": decision.get("rationale"),
            "new": _compact_stats(decision.get("new")),
            "old": _compact_stats(decision.get("old")),
            "retention": _compact_stats(decision.get("retention")),
        })
    return entry


def run_evolution(*, cycle_prefix: str, pool_id: str, generations: int,
                  base_plan: SeedPlan, arch: str,
                  training_rngs: tuple[int, ...], thresholds: GateThresholds,
                  scorer: str, steps: int, threads: int, iters: int,
                  eps_per_iter: int, manifest_dir: str | Path,
                  red_regimes: tuple[str, ...] = RED_REGIMES,
                  attacker_kind: str = "scripted",
                  attacker_pool_paths: dict[int, str] | None = None,
                  llm_models: tuple[str, ...] | list[str] = (),
                  init_model_dir: str | Path | None = None,
                  stop_on_reject: bool = False,
                  seed_hold_generations: int = 1,
                  device: str = "cpu",
                  candidate_provider: Callable[[dict, str | None, list[dict]], list[dict]] | None = None,
                  run_cmd: Callable[[list[str]], None] | None = None,
                  dry_run: bool = False) -> dict:
    """Run N closed-loop generations, carrying promoted checkpoints forward.

    Each generation freezes its own versioned pool/spec, runs the cycle, and
    records a manifest. If a generation promotes, its best candidate's out_dir
    becomes the init_model_dir for the next generation (fine-tune/evolution).
    If it rejects, the previous promoted checkpoint is carried forward unless
    there was none.
    """
    if generations < 1:
        raise ValueError("generations must be >= 1")
    root = Path(manifest_dir)
    root.mkdir(parents=True, exist_ok=True)
    evolution: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "cycle_prefix": cycle_prefix,
        "pool_id": pool_id,
        "arch": arch,
        "generations_requested": generations,
        "attacker_kind": attacker_kind,
        "llm_models": list(llm_models),
        "device": device,
        "seed_hold_generations": seed_hold_generations,
        "status": "running",
        "rounds": [],
        "final_promoted": None,
    }
    evo_path = root / f"{cycle_prefix}_evolution.json"
    current_init = None if init_model_dir is None else str(init_model_dir)
    last_promoted = current_init
    attacker_pool_paths = dict(attacker_pool_paths or {})
    history: list[dict] = []

    for gen in range(1, generations + 1):
        plan = _offset_plan(base_plan, gen,
                            hold_generations=seed_hold_generations)
        validate_seed_plan(plan)
        cycle_id = f"{cycle_prefix}-g{gen}"
        attacker_spec = {
            "kind": attacker_kind,
            "llm_models": list(llm_models),
            "pool_path": attacker_pool_paths.get(gen),
            "dynamic": attacker_kind in ("llm", "mixed"),
        }
        generation = build_generation(
            pool_id=pool_id, generation=gen, red_regimes=red_regimes, plan=plan,
            parent_generation=(gen - 1) if gen > 1 else None,
            attacker_kind=attacker_kind,
            attacker_pool_path=attacker_pool_paths.get(gen),
            llm_models=llm_models,
            attacker_spec=attacker_spec)
        explicit_candidates = None
        if candidate_provider is not None:
            explicit_candidates = candidate_provider(
                generation, current_init, list(history))
            if not isinstance(explicit_candidates, list) or not explicit_candidates:
                raise ValueError("candidate_provider returned no candidates")
        manifest = run_cycle(
            cycle_id=cycle_id, generation=generation, arch=arch,
            training_rngs=training_rngs, thresholds=thresholds,
            scorer=scorer, steps=steps, threads=threads, iters=iters,
            eps_per_iter=eps_per_iter, manifest_dir=root,
            init_model_dir=current_init, run_cmd=run_cmd, dry_run=dry_run,
            device=device, candidates=explicit_candidates)
        promoted = manifest.get("promoted")
        promoted_dir = None
        if promoted:
            # candidate out_dir is manifest_dir/cycle_id/<candidate_id>
            promoted_dir = str(root / cycle_id / promoted["candidate_id"])
            last_promoted = promoted_dir
            current_init = promoted_dir
        round_record = {
            "generation": gen,
            "cycle_id": cycle_id,
            "status": manifest.get("status"),
            "promoted": promoted,
            "promoted_model_dir": promoted_dir,
            "carried_forward_init_model_dir": current_init,
            "attacker_kind": attacker_kind,
            "attacker_pool_path": attacker_pool_paths.get(gen),
            "manifest_path": str(root / cycle_id / "cycle_manifest.json"),
        }
        evolution["rounds"].append(round_record)
        history.append(_history_record(manifest, gen))
        evolution["final_promoted"] = last_promoted
        evo_path.write_text(json.dumps(evolution, indent=2) + "\n")
        print(f"[evolution] generation={gen} status={manifest.get('status')} promoted={bool(promoted)} carry_forward={current_init}", flush=True)
        if stop_on_reject and not promoted:
            evolution["status"] = "stopped_on_reject"
            evo_path.write_text(json.dumps(evolution, indent=2) + "\n")
            return evolution

    evolution["status"] = "complete"
    evo_path.write_text(json.dumps(evolution, indent=2) + "\n")
    return evolution


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "run", "evolve"))
    p.add_argument("--cycle-id", default=None)
    p.add_argument("--cycle-prefix", default="evolution")
    p.add_argument("--generations", type=int, default=3)
    p.add_argument("--pool-id", default="blue-scenario-pool-closed-loop")
    p.add_argument("--generation", type=int, default=1)
    p.add_argument("--parent-generation", type=int, default=None)
    p.add_argument("--red-regimes", nargs="+", default=list(RED_REGIMES))
    p.add_argument("--attacker-kind", choices=ATTACKER_KINDS, default="scripted")
    p.add_argument("--attacker-pool", default=None,
                   help="Path to versioned LLM attacker pool JSON for the generation.")
    p.add_argument("--llm-models", nargs="+", default=[],
                   help="LLM model ids recorded for dynamic attacker generations.")
    p.add_argument("--init-model-dir", default=None,
                   help="Optional promoted checkpoint dir to fine-tune from.")
    p.add_argument("--arch", choices=ARCH_ARMS, default="fixed")
    p.add_argument("--training-rngs", type=int, nargs="+", default=[0])
    p.add_argument("--train-seeds", type=int, nargs="+",
                   default=[8465, 8466, 8467, 8468])
    p.add_argument("--new-eval-seeds", type=int, nargs="+", default=[8417, 8418])
    p.add_argument("--old-eval-seeds", type=int, nargs="+", default=[8419, 8420])
    p.add_argument("--retention-seeds", type=int, nargs="+", default=[8421, 8422])
    p.add_argument("--scorer", default="blue/results/event_time_rl/scorer.pkl")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--eps-per-iter", type=int, default=8)
    p.add_argument("--min-new-lower-bound", type=float, default=0.0)
    p.add_argument("--max-regression", type=float, default=10.0)
    p.add_argument("--retention-gate", choices=("mean", "credible"),
                   default="mean",
                   help="retention rejection rule: legacy point-mean or "
                        "practically+statistically credible regression")
    p.add_argument("--bootstrap-reps", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=20261025)
    p.add_argument("--seed-hold-generations", type=int, default=1,
                   help="Reuse the same seed block for this many generations "
                        "before shifting (default 1 = shift every generation); "
                        "the shift always spans the whole base plan so "
                        "train/eval seeds stay disjoint across generations")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                   help="Torch device for PPO updates (default cpu)")
    p.add_argument("--manifest-dir", default="blue/results/closed_loop")
    p.add_argument("--dry-run", action="store_true",
                   help="Plan/write manifests and command lines without running training/eval.")
    p.add_argument("--stop-on-reject", action="store_true",
                   help="For evolve: stop if a generation is rejected.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    plan = _plan_from_args(args)
    thresholds = GateThresholds(
        min_new_lower_bound=args.min_new_lower_bound,
        max_regression=args.max_regression,
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_seed=args.bootstrap_seed,
        retention_gate=args.retention_gate)
    if args.mode == "evolve":
        evo = run_evolution(
            cycle_prefix=args.cycle_prefix,
            pool_id=args.pool_id,
            generations=args.generations,
            base_plan=plan,
            arch=args.arch,
            training_rngs=tuple(args.training_rngs),
            thresholds=thresholds,
            scorer=args.scorer,
            steps=args.steps,
            threads=args.threads,
            iters=args.iters,
            eps_per_iter=args.eps_per_iter,
            manifest_dir=args.manifest_dir,
            red_regimes=tuple(args.red_regimes),
            attacker_kind=args.attacker_kind,
            attacker_pool_paths=({1: args.attacker_pool} if args.attacker_pool else {}),
            llm_models=tuple(args.llm_models),
            init_model_dir=args.init_model_dir,
            stop_on_reject=args.stop_on_reject,
            seed_hold_generations=args.seed_hold_generations,
            device=args.device,
            dry_run=args.dry_run)
        print(json.dumps({"status": evo["status"],
                          "generations": len(evo["rounds"]),
                          "final_promoted": evo["final_promoted"]}, indent=2))
        return 0

    cycle_id = args.cycle_id or f"{args.cycle_prefix}-g{args.generation}"
    generation = build_generation(
        args.pool_id, args.generation, tuple(args.red_regimes), plan,
        args.parent_generation,
        attacker_kind=args.attacker_kind,
        attacker_pool_path=args.attacker_pool,
        llm_models=tuple(args.llm_models))
    if args.mode == "plan":
        candidates = generate_candidates(
            generation, args.arch, tuple(args.training_rngs),
            Path(args.manifest_dir) / cycle_id,
            init_model_dir=args.init_model_dir)
        print(json.dumps({"generation": generation, "candidates": candidates,
                          "gate": asdict(thresholds)}, indent=2))
        return 0
    manifest = run_cycle(
        cycle_id, generation, args.arch, tuple(args.training_rngs),
        thresholds, scorer=args.scorer, steps=args.steps, threads=args.threads,
        iters=args.iters, eps_per_iter=args.eps_per_iter,
        manifest_dir=args.manifest_dir,
        init_model_dir=args.init_model_dir,
        device=args.device,
        dry_run=args.dry_run)
    print(json.dumps({"cycle_id": cycle_id, "status": manifest["status"],
                      "promoted": manifest["promoted"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
