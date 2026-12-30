#!/usr/bin/env python3
"""Kaggle-friendly closed-loop LLM evolution orchestrator.

This does NOT claim a self-evolving winner. It wires:
- bounded candidate generation: local Ollama JSON-schema proposals, or a
  deterministic bounded fallback for plumbing smoke tests
- validation/deduplication and per-attempt JSONL proposal logs
- loop_eval.closed_loop frozen seed plans, real training/eval, and held-out
  promotion gates
- per-generation candidate files and a final run summary

Default mode is dry-run (no torch/CAGE4 training required); dry-run still calls
Ollama when ``--candidate-provider ollama`` is selected, unless a deterministic
provider is requested. Real mode executes loop_eval.closed_loop evolve.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loop_eval.closed_loop import (  # noqa: E402
    GateThresholds,
    SeedPlan,
    plan_offset,
    run_evolution,
    validate_seed_plan,
)
from loop_eval.llm_candidates import (  # noqa: E402
    CandidateBounds,
    OllamaCandidateClient,
    OllamaCandidateConfig,
    generate_ollama_candidates,
)


def log(msg: str) -> None:
    print(msg, flush=True)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def bounded_candidates(
    generation: int,
    n: int,
    *,
    arch: str,
    training_rng: int,
    rng_seed: int,
    steps: int,
    iters: int,
    eps_per_iter: int,
) -> list[dict]:
    """Emit the same fixed configuration for every generation.

    The LLM loop stays off until this single fixed config reliably beats the
    untrained heuristic. ``rng_seed`` only varies the prompt hash label.
    """
    candidates = []
    for i in range(n):
        cand = {
            "schema_version": "cyberally-llm-candidate-v1",
            "candidate_id": f"g{generation:03d}-c{i:03d}",
            "generation": generation,
            "parent_id": None,
            "target": "cage4",
            "kind": "defender_config",
            "base": "strict_lancer",
            "params": {
                "arch": arch,
                "training_rng": training_rng,
                "iters": iters,
                "eps_per_iter": eps_per_iter,
                "steps": steps,
            },
            "llm": {
                "provider": "deterministic",
                "model": "bounded-mutation-v1",
                "prompt_hash": sha(f"gen={generation}|i={i}|{rng_seed}"),
            },
            "notes": "bounded deterministic fallback candidate",
        }
        candidates.append(cand)
    return candidates


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def maybe_real_evolve(args, out: Path, plan: SeedPlan, thresholds: GateThresholds,
                      candidate_provider) -> dict:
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
        seed_hold_generations=args.seed_hold_generations,
        stop_on_reject=args.stop_on_reject,
        device=args.device,
        candidate_provider=candidate_provider,
        dry_run=(args.mode == "dry-run"),
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["dry-run", "run"], default="dry-run")
    p.add_argument("--generations", type=int, default=10)
    p.add_argument("--candidates-per-generation", type=int, default=1)
    p.add_argument("--cycle-prefix", default="kaggle-llm")
    p.add_argument("--pool-id", default="blue-scenario-pool-closed-loop")
    p.add_argument("--arch", default="fixed", choices=["fixed", "set", "hybrid"])
    p.add_argument("--training-rngs", type=int, nargs="+", default=[0])
    # Each generation block shifts by the full seed-plan span (10), so
    # train/eval seeds stay disjoint across generations inside 8201-8300
    # (up to 10 generations with --seed-hold-generations 1, or 20 with 2).
    p.add_argument("--train-seeds", type=int, nargs="+", default=[8201, 8202, 8203, 8204])
    p.add_argument("--new-eval-seeds", type=int, nargs="+", default=[8205, 8206])
    p.add_argument("--old-eval-seeds", type=int, nargs="+", default=[8207, 8208])
    p.add_argument("--retention-seeds", type=int, nargs="+", default=[8209, 8210])
    p.add_argument("--seed-hold-generations", type=int, default=1)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--eps-per-iter", type=int, default=8)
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
    p.add_argument("--candidate-provider", choices=["deterministic", "ollama"],
                   default="deterministic")
    p.add_argument("--ollama-endpoint", default="http://127.0.0.1:11434")
    p.add_argument("--ollama-model", default="qwen2.5:3b")
    p.add_argument("--ollama-timeout", type=float, default=120.0)
    p.add_argument("--ollama-max-requests", type=int, default=32)
    p.add_argument("--ollama-seed", type=int, default=42)
    p.add_argument("--ollama-temperature", type=float, default=0.0)
    p.add_argument("--ollama-num-ctx", type=int, default=8192)
    p.add_argument("--ollama-num-predict", type=int, default=256)
    p.add_argument("--llm-max-training-rng", type=int, default=4)
    p.add_argument("--llm-min-iters", type=int, default=50)
    p.add_argument("--llm-max-iters", type=int, default=100)
    p.add_argument("--llm-min-eps-per-iter", type=int, default=8)
    p.add_argument("--llm-max-eps-per-iter", type=int, default=8)
    p.add_argument("--llm-min-steps", type=int, default=200)
    p.add_argument("--llm-max-steps", type=int, default=200)
    p.add_argument("--out", default="/kaggle/working/closed_loop_llm")
    args = p.parse_args()

    if args.seed_hold_generations < 1:
        p.error("--seed-hold-generations must be >= 1")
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
        offset = plan_offset(plan, generation=gen,
                             hold_generations=args.seed_hold_generations)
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
        "candidate_provider": args.candidate_provider,
        "device": args.device,
        "seed_hold_generations": args.seed_hold_generations,
        "seed_plan": {k: list(v) for k, v in plan.suites().items()},
        "gate": thresholds.__dict__,
        "candidate_files": [],
        "llm": None,
        "evolution": None,
        "status": "running",
    }

    llm_client = None
    if args.candidate_provider == "ollama":
        try:
            bounds = CandidateBounds(
                max_training_rng=args.llm_max_training_rng,
                min_iters=args.llm_min_iters,
                max_iters=args.llm_max_iters,
                min_eps_per_iter=args.llm_min_eps_per_iter,
                max_eps_per_iter=args.llm_max_eps_per_iter,
                min_steps=args.llm_min_steps,
                max_steps=args.llm_max_steps,
            )
            cfg = OllamaCandidateConfig(
                model=args.ollama_model,
                endpoint=args.ollama_endpoint,
                timeout_seconds=args.ollama_timeout,
                max_requests=args.ollama_max_requests,
                num_ctx=args.ollama_num_ctx,
                num_predict=args.ollama_num_predict,
                seed=args.ollama_seed,
                temperature=args.ollama_temperature,
                bounds=bounds,
            )
            llm_client = OllamaCandidateClient(cfg)
            model_info = llm_client.check_model()
            summary["llm"] = {
                "provider": "ollama",
                "model": cfg.model,
                "endpoint": cfg.endpoint,
                "timeout_seconds": cfg.timeout_seconds,
                "max_requests": cfg.max_requests,
                "num_ctx": cfg.num_ctx,
                "num_predict": cfg.num_predict,
                "seed": cfg.seed,
                "temperature": cfg.temperature,
                "bounds": bounds.as_dict(),
                "model_info": model_info,
                "usage": dict(llm_client.usage),
                "requests": 0,
            }
        except Exception as exc:
            summary["status"] = "error"
            summary["error"] = f"{type(exc).__name__}: {exc}"
            write_json(out / "run_summary.json", summary)
            log(f"[kaggle-llm] ERROR {summary['error']}")
            return 2
    write_json(out / "run_summary.json", summary)

    log(f"[kaggle-llm] mode={args.mode} provider={args.candidate_provider} "
        f"generations={args.generations} candidates/gen={args.candidates_per_generation}")
    if llm_client is not None:
        log(f"[kaggle-llm] ollama model={args.ollama_model} "
            f"endpoint={args.ollama_endpoint} digest={llm_client.model_info.get('digest')}")
    log(f"[kaggle-llm] out={out}")

    def candidate_provider(generation, init_model_dir, history):
        gen = int(generation["generation"])
        cpath = out / "candidates" / f"generation_{gen:03d}.json"
        if args.candidate_provider == "ollama":
            accepted, rejected = generate_ollama_candidates(
                llm_client,
                generation=generation,
                count=args.candidates_per_generation,
                history=history,
                log_path=out / "llm_calls.jsonl",
            )
            summary["llm"]["usage"] = dict(llm_client.usage)
            summary["llm"]["requests"] = llm_client.requests
            payload = {
                "generation": gen,
                "provider": "ollama",
                "model": args.ollama_model,
                "model_info": llm_client.model_info,
                "candidates": accepted,
                "rejected": [
                    {
                        "slot": item["slot"],
                        "reason": item["reason"],
                        "response_hash": item["response_hash"],
                    }
                    for item in rejected
                ],
            }
            log(f"[gen {gen}/{args.generations}] ollama produced "
                f"{len(accepted)}/{args.candidates_per_generation} valid candidates "
                f"(rejected={len(rejected)}) -> {cpath}")
        else:
            accepted = bounded_candidates(
                gen,
                args.candidates_per_generation,
                arch=args.arch,
                training_rng=args.training_rngs[0] if args.training_rngs else 0,
                rng_seed=args.rng_seed,
                steps=args.steps,
                iters=args.iters,
                eps_per_iter=args.eps_per_iter,
            )
            payload = {
                "generation": gen,
                "provider": "deterministic",
                "candidates": accepted,
                "rejected": [],
            }
            log(f"[gen {gen}/{args.generations}] wrote "
                f"{len(accepted)} deterministic candidates -> {cpath}")
        write_json(cpath, payload)
        summary["candidate_files"].append(str(cpath))
        write_json(out / "run_summary.json", summary)
        return accepted

    # Closed-loop orchestration (real or dry-run) consumes the validated
    # candidates as the actual training/gating candidates per generation.
    try:
        evo = maybe_real_evolve(args, out, plan, thresholds, candidate_provider)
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
