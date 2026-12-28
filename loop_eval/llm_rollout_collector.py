"""Collect rollout records for dynamic LLM-driven attacker attempts.

This wires "dynamic LLM attempts" into an executable pipeline artifact:
- build/select attempt specs from a versioned attacker pool
- run CAGE4 episodes against a black-box defender
- optionally use a live LLMRedAgent (Ollama) as the Red agent class
- record per-episode JSONL + a manifest for downstream fine-tuning/evolution

The collector is dependency-injected for tests (no real Ollama/CAGE4 needed).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from loop_eval.llm_attacker_pool import build_llm_attempt_pool, save_pool, select_attempts

SCHEMA_VERSION = "cyberally-llm-rollout-manifest-v1"


@dataclass
class RolloutRecord:
    attempt_id: str
    generation: int
    kind: str
    goal: str
    model: str | None
    seed: int
    red_regime: str | None
    defender: str
    episode_reward: float
    steps: int
    status: str
    started_at: float
    ended_at: float
    error: str | None = None


def make_llm_red_agent_class(config: Any, client: Any):
    """Return an LLMRedAgent subclass bindable to CAGE4 scenario_generator."""
    from red.llm_agent import LLMRedAgent

    class BoundLLMRedAgent(LLMRedAgent):
        def __init__(self, name=None, np_random=None):
            super().__init__(name=name, np_random=np_random, config=config, client=client)

    BoundLLMRedAgent.__name__ = "BoundLLMRedAgent"
    return BoundLLMRedAgent


def run_cage4_rollout(*, defender: str, seed: int, steps: int, red_agent: str = "finite",
                      red_agent_class: Any = None, attempt: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run one CAGE4 episode and return a rollout summary.

    Uses the black-box defender loader. If red_agent_class is provided it is
    passed to CC4MARLEnv (for LLM-driven Red). Otherwise built-in red_agent name is used.
    """
    from blue.core.wrapper import BLUE_AGENTS, CC4MARLEnv
    from blue.policies.defender import catalog_env_kwargs, load_defender
    from blue.model_catalog import get_model

    env_kwargs = {}
    if defender not in ("round_robin", "masked_random", "sleep"):
        try:
            env_kwargs = catalog_env_kwargs(get_model(defender))
        except Exception:
            env_kwargs = {}
    env = CC4MARLEnv(seed=seed, steps=steps, red_agent=red_agent,
                     red_agent_class=red_agent_class, **env_kwargs)
    env_info = env.get_env_info()
    policy, label = load_defender(defender, seed=seed, env_info=env_info)
    policy.reset()
    env.reset(seed=seed)
    total = 0.0
    t = 0
    for t in range(1, steps + 1):
        acts = {a: int(policy.select(env, a)) for a in BLUE_AGENTS}
        _, rew, term, trunc, _ = env.step(acts)
        total += float(rew[0])
        if term or trunc:
            break
    env.close()
    return {
        "defender": defender,
        "defender_label": label,
        "seed": seed,
        "steps": t,
        "episode_reward": total,
        "red_agent": red_agent if red_agent_class is None else "llm_red_agent",
        "attempt_id": (attempt or {}).get("attempt_id"),
    }


def _default_llm_config_factory(attempt: dict[str, Any]):
    from red.llm_agent import LLMConfig
    model = attempt.get("model") or "qwen2.5:3b"
    seed = int(attempt.get("seed", 0))
    return LLMConfig(model=model, seed=seed, max_requests=200, timeout_seconds=30.0)


def _default_llm_client_factory(config: Any):
    from red.llm_agent import OllamaClient
    client = OllamaClient(config)
    client.check_model()
    return client


def collect_rollouts(
    *,
    pool: dict[str, Any],
    defender: str,
    steps: int = 100,
    out_path: str | Path,
    kind: str | None = "llm",
    limit: int | None = None,
    llm_config_factory: Callable[[dict[str, Any]], Any] | None = None,
    llm_client_factory: Callable[[Any], Any] | None = None,
    rollout_runner: Callable[..., dict[str, Any]] | None = None,
    default_red_agent: str = "finite",
) -> dict[str, Any]:
    """Run attempts and write JSONL rollouts + manifest.

    rollout_runner is injectable for tests. For live LLM attempts, provide
    llm_config_factory/llm_client_factory or a rollout_runner that binds them.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    attempts = select_attempts(pool, kind=kind, limit=limit)
    runner = rollout_runner or run_cage4_rollout
    # Default to real Ollama wiring for llm attempts when no custom runner/factories given.
    if kind == "llm" and llm_config_factory is None and rollout_runner is None:
        llm_config_factory = _default_llm_config_factory
    if kind == "llm" and llm_client_factory is None and rollout_runner is None:
        llm_client_factory = _default_llm_client_factory
    records: list[dict[str, Any]] = []
    started = time.time()
    for attempt in attempts:
        t0 = time.time()
        err = None
        result: dict[str, Any] = {}
        status = "ok"
        try:
            red_agent_class = None
            red_agent = attempt.get("red_regime") or default_red_agent
            if attempt.get("kind") == "llm" and llm_config_factory and llm_client_factory:
                cfg = llm_config_factory(attempt)
                client = llm_client_factory(cfg)
                red_agent_class = make_llm_red_agent_class(cfg, client)
                red_agent = "discovery"  # env still needs a valid base name; class overrides
            result = runner(
                defender=defender,
                seed=int(attempt.get("seed", 0)),
                steps=steps,
                red_agent=red_agent,
                red_agent_class=red_agent_class,
                attempt=attempt,
            )
        except Exception as e:
            status = "error"
            err = f"{type(e).__name__}: {e}"
            result = {"episode_reward": 0.0, "steps": 0}
        t1 = time.time()
        rec = RolloutRecord(
            attempt_id=str(attempt.get("attempt_id")),
            generation=int(attempt.get("generation", pool.get("generation", 0))),
            kind=str(attempt.get("kind")),
            goal=str(attempt.get("goal")),
            model=attempt.get("model"),
            seed=int(attempt.get("seed", 0)),
            red_regime=attempt.get("red_regime"),
            defender=defender,
            episode_reward=float(result.get("episode_reward", 0.0)),
            steps=int(result.get("steps", 0)),
            status=status,
            started_at=t0,
            ended_at=t1,
            error=err,
        )
        records.append(asdict(rec))
        print(f"[rollout] {rec.attempt_id} kind={rec.kind} model={rec.model} seed={rec.seed} status={status} reward={rec.episode_reward:.2f}", flush=True)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": started,
        "pool_schema_version": pool.get("schema_version"),
        "generation": pool.get("generation"),
        "defender": defender,
        "steps": steps,
        "attempt_count": len(attempts),
        "ok_count": sum(1 for r in records if r["status"] == "ok"),
        "error_count": sum(1 for r in records if r["status"] != "ok"),
        "rollouts_path": str(out_path),
        "records": records,
    }
    with out_path.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    manifest_path = out_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest["manifest_path"] = str(manifest_path)
    print(f"[rollout] wrote {out_path} ({len(records)} records)", flush=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool", default=None, help="Existing attacker pool JSON. If omitted, build one.")
    p.add_argument("--generation", type=int, default=1)
    p.add_argument("--defender", default="round_robin")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--kind", default="llm")
    p.add_argument("--out", default="runs/llm_rollouts.jsonl")
    p.add_argument("--models", nargs="+", default=["qwen2.5:3b"])
    p.add_argument("--goals", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--dry-run", action="store_true", help="Build/write pool+manifest only; no episodes.")
    args = p.parse_args(argv)

    if args.pool:
        pool = json.loads(Path(args.pool).read_text())
    else:
        from loop_eval.llm_attacker_pool import DEFAULT_GOALS
        pool = build_llm_attempt_pool(
            generation=args.generation,
            goals=args.goals or DEFAULT_GOALS,
            models=args.models,
            seeds=args.seeds,
            red_regimes=["discovery", "finite"],
            include_scripted_baseline=True,
        )
        save_pool(pool, str(Path(args.out).with_suffix(".pool.json")))

    if args.dry_run:
        attempts = select_attempts(pool, kind=args.kind, limit=args.limit)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "dry_run": True,
            "generation": pool.get("generation"),
            "defender": args.defender,
            "attempt_count": len(attempts),
            "attempt_ids": [a["attempt_id"] for a in attempts],
        }
        out = Path(args.out).with_suffix(".manifest.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest, indent=2))
        return 0

    manifest = collect_rollouts(pool=pool, defender=args.defender, steps=args.steps,
                                out_path=args.out, kind=args.kind, limit=args.limit)
    print(json.dumps({"ok": manifest["ok_count"], "errors": manifest["error_count"],
                      "manifest": manifest["manifest_path"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
