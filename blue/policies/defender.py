"""Black-box defender loading boundary.

Everything outside ``blue.policies`` should treat a defender as:
    policy.reset()
    action = policy.select(env, agent)

``load_defender`` resolves either a baseline name or a dashboard catalog model
id into a ready policy. Swapping defenders means changing the id/config, not
the calling code.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

BASELINES = ("round_robin", "masked_random", "sleep")


def load_baseline(name: str, *, seed: int = 0):
    from blue.core.baselines import (
        MaskedRandomBaseline, RoundRobinBaseline, SleepBaseline)
    if name == "round_robin":
        return RoundRobinBaseline(), "round_robin"
    if name == "masked_random":
        return MaskedRandomBaseline(seed=seed), "masked_random"
    if name == "sleep":
        return SleepBaseline(), "sleep"
    raise ValueError(f"unknown baseline defender: {name}")


def load_catalog_defender(model: dict, *, seed: int, env_info: dict, root: Path = ROOT):
    """Instantiate a catalog model spec (see ``blue.model_catalog``)."""
    kind = model.get("kind")
    if kind == "set_actor":
        from blue.policies.setactor import SetActorCheckpointPolicy
        options = model.get("policy") or {}
        policy = SetActorCheckpointPolicy(
            root / model["actor_path"], root / model["scorer_path"],
            hidden_dim=model["hidden_dim"],
            bonus=options.get("bonus", 0.25),
            ml_inputs=options.get("ml_inputs") or "risk",
            temperature=options.get("temperature", 0.5),
            explore=options.get("explore", 0.2),
            max_age=options.get("max_age", 80.0),
            policy_seed=seed * 997,
            execution="sample")
        return policy, model["label"]
    if kind == "harness_residual":
        from blue.policies.harness_checkpoints import Main32CheckpointPolicy
        policy = Main32CheckpointPolicy(
            root / model["run_dir"], root / model["scorer_path"],
            policy_seed=seed * 997)
        return policy, model["label"]
    if kind == "architecture":
        from blue.policies.harness_checkpoints import ArchitectureCheckpointPolicy
        policy = ArchitectureCheckpointPolicy(
            root / model["run_dir"], root / model["scorer_path"],
            model["arch"],
            policy_seed=seed * 997 + int(model.get("training_seed", 0)))
        return policy, model["label"]

    model_dir = str(root / "blue" / "results" / "models" / model["id"])
    if model.get("return_conditioned"):
        from blue.policies.eval_rvs import RvSCheckpointPolicy
        policy = RvSCheckpointPolicy(
            model_dir, target_return=-80.0,
            hidden_dim=model["hidden_dim"],
            env_info=env_info,
            agent_type="rnn_factorized",
            attn_layers=model["attention_layers"],
            bilinear_history=model.get("bilinear_history", 0))
    else:
        from blue.policies.eval_mappo import GreedyCheckpointPolicy
        policy = GreedyCheckpointPolicy(
            model_dir, hidden_dim=model["hidden_dim"],
            env_info=env_info,
            agent_type=model["agent_type"],
            attn_layers=model["attention_layers"],
            slot_emb=model.get("slot_emb", 32),
            attn_heads=model.get("attn_heads", 4),
            attn_ff=model.get("attn_ff", 128),
            bilinear_history=model.get("bilinear_history", 0),
            event_dt=model.get("event_dt", False))
    return policy, model["label"]


def catalog_env_kwargs(model: dict) -> dict:
    """Env kwargs required by a catalog model (must match training shape)."""
    return {
        "temporal_features": tuple(model.get("temporal_features", [])),
        "include_root_session": bool(model.get("include_root_session", True)),
    }


def load_defender(name: str, *, seed: int = 0, env_info: dict | None = None,
                  root: Path = ROOT):
    """Load a baseline or catalog defender by id.

    For catalog models, ``env_info`` is required (checkpoint policies derive
    geometry from it). Baselines ignore it.
    """
    if name in BASELINES:
        return load_baseline(name, seed=seed)

    from blue.model_catalog import get_model
    model = get_model(name)
    if env_info is None:
        raise ValueError(
            f"catalog defender {name!r} requires env_info; pass the running "
            "environment's get_env_info()")
    return load_catalog_defender(model, seed=seed, env_info=env_info, root=root)
