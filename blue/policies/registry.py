"""Picklable policy specs for parallel evaluation.

``evaluate_policies`` takes lambdas, which cannot cross a process boundary.
This registry maps a policy name to an importable (module, class, kwargs)
triple plus optional overrides, resolved *inside* the worker via build().
Top-level imports are stdlib-only so the sim venv can load this module;
torch/EPyMARL imports happen lazily inside build(), in the worker that
actually instantiates the policy.
"""

import importlib

REGISTRY = {
    "sleep": ("blue.core.baselines", "SleepBaseline", {}),
    "masked_random": ("blue.core.baselines", "MaskedRandomBaseline", {"seed": 11}),
    "unmasked_random": ("blue.core.baselines", "UnmaskedRandomBaseline", {"seed": 11}),
    "round_robin": ("blue.core.baselines", "RoundRobinBaseline", {}),
    # Representation check (proposal 12): committed version of the scratch
    # claim_check; pool manifest carries the equality evidence.
    "stalest_first": ("blue.core.baselines", "StalestFirstBaseline", {}),
    "suspicion_sweep": ("blue.core.baselines", "SuspicionSweepBaseline", {}),
    "hybrid_none": ("blue.policies.hybrid", "HybridBluePolicy", {"priority_fn": None}),
    "hybrid_lancer": ("blue.policies.hybrid", "HybridBluePolicy",
                      {"priority_fn": "lancer"}),
    # v2: suspicion bonus decays with fruitless re-analyses (0.5 each).
    # v1 ("hybrid_lancer", fruitless_decay=1.0) stays frozen for comparison.
    "hybrid_lancer_v2": ("blue.policies.hybrid", "HybridBluePolicy",
                         {"priority_fn": "lancer",
                          "priority_kwargs": {"fruitless_decay": 0.5}}),
    # Learned risk scorer (model weights live outside git under results/).
    # KILLED 2026-10-02 (proposal 01 Experiment 4: coverage collapse).
    # Kept so the failure stays reproducible; do not deploy.
    "hybrid_risk": ("blue.policies.hybrid", "HybridBluePolicy",
                    {"priority_fn": "risk",
                     "priority_kwargs": {
                         "model_path": "results/risk_model_v2.pkl"}}),
    # Risk x recency hybrids (proposal 01 phase 3): snapshot proba with
    # touch-decay dynamics. Gate: beat lancer_v2 on held-out, not regr.
    "hybrid_rx_decay": ("blue.policies.hybrid", "HybridBluePolicy",
                        {"priority_fn": "risk_recency",
                         "priority_kwargs": {"mode": "decay"}}),
    "hybrid_rx_bonus": ("blue.policies.hybrid", "HybridBluePolicy",
                        {"priority_fn": "risk_recency",
                         "priority_kwargs": {"mode": "bonus"}}),
    "hybrid_rx_gate": ("blue.policies.hybrid", "HybridBluePolicy",
                       {"priority_fn": "risk_recency",
                        "priority_kwargs": {"mode": "gate"}}),
}

TORCH_POLICIES = {"mappo_ckpt", "mappo_ckpt_factorized", "rvs_ckpt"}
_CKPT_AGENT = {"mappo_ckpt": "rnn",
               "mappo_ckpt_factorized": "rnn_factorized",
               "rvs_ckpt": "rnn_factorized"}


def needs_torch(name):
    """True if this policy requires the train venv (torch + EPyMARL link)."""
    return name in TORCH_POLICIES


def _build_ckpt(name, ckpt_dir, hidden_dim=64, steps=400, attn_layers=0,
                bilinear_history=0, slot_emb=32, attn_heads=4, attn_ff=128,
                event_dt=False, device="cpu", **env_kwargs):
    """Greedy MAPPO-checkpoint policy; probe env sizes geometry from flags."""
    import blue.core.wrapper as wrapper
    if name == "rvs_ckpt":
        from blue.policies.eval_rvs import RvSCheckpointPolicy
        target = env_kwargs.pop("target_return", -50.0)
        probe = wrapper.CC4MARLEnv(steps=steps, **env_kwargs)
        env_info = probe.get_env_info()
        return RvSCheckpointPolicy(ckpt_dir, target_return=target,
                                   hidden_dim=hidden_dim, env_info=env_info,
                                   agent_type=_CKPT_AGENT[name],
                                   attn_layers=attn_layers,
                                   bilinear_history=bilinear_history)
    from blue.policies.eval_mappo import GreedyCheckpointPolicy
    reset_interval = env_kwargs.pop("reset_interval", 0)
    probe = wrapper.CC4MARLEnv(steps=steps, **env_kwargs)
    env_info = probe.get_env_info()
    return GreedyCheckpointPolicy(ckpt_dir, hidden_dim=hidden_dim,
                                   env_info=env_info,
                                   agent_type=_CKPT_AGENT[name],
                                   attn_layers=attn_layers,
                                   slot_emb=slot_emb,
                                   attn_heads=attn_heads,
                                   attn_ff=attn_ff,
                                   bilinear_history=bilinear_history,
                                   event_dt=event_dt,
                                   reset_interval=reset_interval,
                                   device=device)


def build(name, **overrides):
    """Instantiate a fresh policy from its registry spec (call in worker)."""
    if name in TORCH_POLICIES:
        if "ckpt_dir" not in overrides:
            raise ValueError(f"{name} needs ckpt_dir=...")
        return _build_ckpt(name, **overrides)
    if name not in REGISTRY:
        raise KeyError(f"unknown policy {name!r}; known: {sorted(REGISTRY)}")
    module, cls, kwargs = REGISTRY[name]
    return getattr(importlib.import_module(module), cls)(**{**kwargs, **overrides})


def names():
    return sorted(REGISTRY) + sorted(TORCH_POLICIES)