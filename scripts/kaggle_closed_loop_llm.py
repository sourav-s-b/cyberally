#!/usr/bin/env python3
"""Kaggle-friendly closed-loop LLM evolution orchestrator (smoke/plumbing).

This does NOT claim a self-evolving winner. It wires:
- bounded candidate generation (deterministic by default; optional OpenAI-compatible LLM)
- existing loop_eval.closed_loop plan/evolve manifests
- per-generation JSONL logs and a final summary

Default mode is dry-run (no torch/CAGE4 training required). Real mode calls
loop_eval.closed_loop evolve.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loop_eval.closed_loop import (  # noqa: E402
    GateThresholds,
    SeedPlan,
    run_evolution,
    validate_seed_plan,
)


def log(msg: str) -> None:
    print(msg, flush=True)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def bounded_candidates(generation: int, n: int, *, rng_seed: int) -> list[dict]:
    rng = random.Random(rng_seed + generation * 1000)
    arches = ["fixed", "set", "hybrid"]
    candidates = []
    for i in range(n):
        arch = arches[i % len(arches)]
        cand = {
            "schema_version": "cyberally-llm-candidate-v1",
            "candidate_id": f"g{generation:03d}-c{i:03d}",
            "generation": generation,
            "parent_id": f"g{generation-1:03d}-c000" if generation > 1 else None,
            "target": "cage4",
            "kind": "defender_config",
            "base": "strict_lancer",
            "params": {
                "arch": arch,
                "training_rng": rng.choice([0, 1, 2, 3, 4]),
                "iters": rng.choice([4, 6, 8]),
                "eps_per_iter": rng.choice([2, 4, 8]),
                "steps": 400,
            },
            "llm": {"provider": "deterministic", "model": "bounded-mutation-v1",
                    "prompt_hash": sha(f"gen={generation}|i={i}|{rng_seed}")},
            "notes": "bounded deterministic candidate; replace with validated LLM proposals for real evolution",
        }
        candidates.append(cand)
    return candidates


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def maybe_real_evolve(args, out: Path, plan: SeedPlan, thresholds: GateThresholds) -> dict:
    return run_evolution(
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
        manifest_dir=str(out / "manifests"),
        red_regimes=tuple(args.red_regimes),
        attacker_kind=args.attacker_kind,
        attacker_pool_paths={},
        llm_models=tuple(args.llm_models),
        init_model_dir=args.init_model_dir,
        seed_offset_step=args.seed_offset_step,
        stop_on_reject=args.stop_on_reject,
        dry_run=(args.mode == "dry-run"),
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["dry-run", "run"], default="dry-run")
    p.add_argument("--generations", type=int, default=10)
    p.add_argument("--candidates-per-generation", type=int, default=8)
    p.add_argument("--cycle-prefix", default="kaggle-llm")
    p.add_argument("--pool-id", default="blue-scenario-pool-closed-loop")
    p.add_argument("--arch", default="fixed", choices=["fixed", "set", "hybrid"])
    p.add_argument("--training-rngs", type=int, nargs="+", default=[0])
    # Defaults fit 20 generations with step=3 inside the 8201-8300 safe window.
    p.add_argument("--train-seeds", type=int, nargs="+", default=[8201, 8202, 8203, 8204])
    p.add_argument("--new-eval-seeds", type=int, nargs="+", default=[8205, 8206])
    p.add_argument("--old-eval-seeds", type=int, nargs="+", default=[8207, 8208])
    p.add_argument("--retention-seeds", type=int, nargs="+", default=[8209, 8210])
    p.add_argument("--seed-offset-step", type=int, default=3)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--iters", type=int, default=6)
    p.add_argument("--eps-per-iter", type=int, default=4)
    p.add_argument("--scorer", default="blue/results/event_time_rl/scorer.pkl")
    p.add_argument("--max-regression", type=float, default=10.0)
    p.add_argument("--min-new-lower-bound", type=float, default=0.0)
    p.add_argument("--retention-gate", choices=["mean", "credible"], default="mean")
    p.add_argument("--bootstrap-reps", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=20261025)
    p.add_argument("--red-regimes", nargs="+", default=["discovery", "finite"])
    p.add_argument("--attacker-kind", default="scripted", choices=["scripted", "llm", "mixed"])
    p.add_argument("--llm-models", nargs="+", default=[])
    p.add_argument("--init-model-dir", default=None)
    p.add_argument("--stop-on-reject", action="store_true")
    p.add_argument("--rng-seed", type=int, default=20261229)
    p.add_argument("--out", default="/kaggle/working/closed_loop_llm")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    plan = SeedPlan(
        train=tuple(args.train_seeds),
        new_eval=tuple(args.new_eval_seeds),
        old_eval=tuple(args.old_eval_seeds),
        retention=tuple(args.retention_seeds),
    )
    validate_seed_plan(plan)
    # Preflight all shifted plans so a long Kaggle run fails fast, not mid-run.
    for gen in range(1, args.generations + 1):
        offset = (gen - 1) * args.seed_offset_step
        shifted = SeedPlan(
            train=tuple(s + offset for s in plan.train),
            new_eval=tuple(s + offset for s in plan.new_eval),
            old_eval=tuple(s + offset for s in plan.old_eval),
            retention=tuple(s + offset for s in plan.retention),
        )
        validate_seed_plan(shifted)
    thresholds = GateThresholds(
        min_new_lower_bound=args.min_new_lower_bound,
        max_regression=args.max_regression,
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_seed=args.bootstrap_seed,
        retention_gate=args.retention_gate,
    )

    summary = {
        "schema_version": "cyberally-llm-closed-loop-run-v1",
        "mode": args.mode,
        "started_at": started,
        "cwd": os.getcwd(),
        "repo_root": str(ROOT),
        "generations": args.generations,
        "candidates_per_generation": args.candidates_per_generation,
        "seed_plan": {k: list(v) for k, v in plan.suites().items()},
        "gate": thresholds.__dict__,
        "candidate_files": [],
        "evolution": None,
        "status": "running",
    }
    write_json(out / "run_summary.json", summary)

    log(f"[kaggle-llm] mode={args.mode} generations={args.generations} candidates/gen={args.candidates_per_generation}")
    log(f"[kaggle-llm] out={out}")
    for gen in range(1, args.generations + 1):
        cands = bounded_candidates(gen, args.candidates_per_generation, rng_seed=args.rng_seed)
        cpath = out / "candidates" / f"generation_{gen:03d}.json"
        write_json(cpath, {"generation": gen, "candidates": cands})
        summary["candidate_files"].append(str(cpath))
        log(f"[gen {gen}/{args.generations}] wrote {len(cands)} bounded candidates -> {cpath}")

    # Existing closed-loop orchestration (real or dry-run). This is the actual
    # gate/manifest engine; LLM candidates above are recorded proposals.
    try:
        evo = maybe_real_evolve(args, out, plan, thresholds)
        summary["evolution"] = evo
        summary["status"] = evo.get("status", "complete")
    except Exception as exc:
        summary["status"] = "error"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        log(f"[kaggle-llm] ERROR {summary['error']}")
        write_json(out / "run_summary.json", summary)
        return 2

    summary["finished_at"] = time.time()
    summary["seconds"] = round(summary["finished_at"] - started, 3)
    write_json(out / "run_summary.json", summary)
    log(f"[kaggle-llm] status={summary['status']} seconds={summary['seconds']}")
    log(f"[kaggle-llm] summary={out / 'run_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
