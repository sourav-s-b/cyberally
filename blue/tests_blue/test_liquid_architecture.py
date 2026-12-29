"""Focused tests for custom Liquid/factorized architectures and GPU-ready eval.

Covers the parameterised slot-embedding / attention geometry added for the
big-model run, checkpoint metadata resolution, CPU-device eval selection
(including event-time busy-tick skipping), and grad-checkpointed BC.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
th = torch

from blue.policies.factorized import FactorizedRNNAgent
from blue.policies.liquid import LiquidFactorizedAgent
from blue.training.liquid_study import resolve_model_spec


def _args(**over):
    base = dict(hidden_dim=32, n_actions=155, n_agents=5, use_rnn=True,
                attn_layers=2, slot_emb=48, attn_heads=3, attn_ff=96,
                bilinear_history=0, rtg_dim=0)
    base.update(over)
    return SimpleNamespace(**base)


def test_liquid_custom_architectures_forward_and_grad():
    for cls in (LiquidFactorizedAgent, FactorizedRNNAgent):
        agent = cls(872, _args())
        assert agent.slot_enc.out_features == 48
        assert agent.slot_attn.layers[0].linear1.in_features == 48
        assert agent.slot_attn.layers[0].linear1.out_features == 96
        assert len(agent.slot_attn.layers) == 2
        x = th.randn(2, 872)
        h = agent.init_hidden().expand(2, -1)
        q, h2 = agent(x, h)
        assert q.shape == (2, 155)
        assert h2.shape == (2, 32)
        q.sum().backward()
        assert agent.slot_attn.layers[0].linear1.weight.grad is not None
        assert agent.slot_enc.weight.grad is not None
        assert all(th.isfinite(p.grad).all() for p in agent.parameters()
                   if p.grad is not None)


def test_liquid_rejects_indivisible_attention_heads():
    with pytest.raises(ValueError, match="divisible"):
        LiquidFactorizedAgent(872, _args(slot_emb=48, attn_heads=5))


def test_greedy_policy_loads_custom_arch_on_cpu_and_skips_busy_event_dt(
        tmp_path):
    from blue.core.wrapper import BLUE_AGENTS
    from blue.policies.eval_mappo import GreedyCheckpointPolicy

    agent = LiquidFactorizedAgent(872, _args())
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    th.save(agent.state_dict(), ckpt / "agent.th")

    env_info = {"n_agents": 5, "obs_shape": 867, "n_actions": 155}

    class FakeEnv:
        def __init__(self):
            self.free = True

        def get_avail_agent_actions(self, i):
            mask = np.zeros(155, dtype=np.uint8)
            mask[0] = 1
            if self.free:
                mask[2] = 1
            return mask

        def get_obs_agent(self, i):
            return np.zeros(867, dtype=np.float32)

    env = FakeEnv()
    pol = GreedyCheckpointPolicy(
        str(ckpt), hidden_dim=32, env_info=env_info,
        agent_type="rnn_factorized_liquid", attn_layers=2,
        slot_emb=48, attn_heads=3, attn_ff=96,
        event_dt=True, device="cpu")
    assert pol.device.type == "cpu"
    agent_name = BLUE_AGENTS[0]
    pol.select(env, agent_name)
    assert pol.steps[agent_name] == 1 and pol.last_free[agent_name] == 1
    env.free = False
    assert pol.select(env, agent_name) == 0
    assert pol.steps[agent_name] == 2 and pol.last_free[agent_name] == 1
    env.free = True
    pol.select(env, agent_name)
    assert pol.steps[agent_name] == 3 and pol.last_free[agent_name] == 3


def test_resolve_model_spec_uses_manifest_and_infers_slot_emb(tmp_path):
    agent = LiquidFactorizedAgent(872, _args())
    root = tmp_path / "model"
    (root / "0").mkdir(parents=True)
    th.save(agent.state_dict(), root / "0" / "agent.th")
    (root / "bc_manifest.json").write_text(json.dumps({
        "agent": "rnn_factorized_liquid",
        "hidden_dim": 32,
        "attn_layers": 2,
        "attn_heads": 3,
        "attn_ff": 96,
        "event_dt": True,
    }))
    spec = resolve_model_spec(root)
    assert spec["slot_emb"] == 48  # inferred from slot_enc.weight
    assert spec["attn_heads"] == 3 and spec["attn_ff"] == 96
    assert spec["attn_layers"] == 2 and spec["event_dt"] is True

    # Legacy manifest lacking custom fields falls back to historical defaults.
    old = tmp_path / "old"
    (old / "0").mkdir(parents=True)
    legacy = LiquidFactorizedAgent(872, _args(
        slot_emb=32, attn_heads=4, attn_ff=128, attn_layers=1))
    th.save(legacy.state_dict(), old / "0" / "agent.th")
    (old / "bc_manifest.json").write_text(json.dumps({
        "agent": "rnn_factorized_liquid", "hidden_dim": 32,
        "attn_layers": 1, "event_dt": True,
    }))
    spec_old = resolve_model_spec(old)
    assert spec_old["slot_emb"] == 32
    assert spec_old["attn_heads"] == 4 and spec_old["attn_ff"] == 128


def test_bc_grad_checkpoint_matches_plain_and_records_manifest(tmp_path):
    rng = np.random.default_rng(0)
    n_eps, n_agents, steps, obs_dim, n_actions = 4, 5, 8, 872, 155
    obs = (rng.standard_normal(
        (n_eps, n_agents, steps, obs_dim)) * 0.1).astype(np.float32)
    masks = np.zeros((n_eps, n_agents, steps, n_actions), dtype=np.uint8)
    masks[:, :, :, 0] = 1
    masks[:, :, :, 2] = 1
    masks[:, :, ::2, 2] = 0  # alternate busy ticks
    actions = np.zeros((n_eps, n_agents, steps), dtype=np.int64)
    actions[:, :, ::2] = rng.integers(
        0, 2, size=actions[:, :, ::2].shape)
    demos = tmp_path / "demos.npz"
    np.savez(demos, obs=obs, actions=actions, masks=masks,
             lengths=np.full(n_eps, steps, dtype=np.int32))
    repo = Path(__file__).resolve().parents[2]

    def run(name, grad_checkpoint):
        out = tmp_path / name
        cmd = [
            sys.executable, "-m", "blue.training.bc",
            "--agent", "rnn_factorized_liquid", "--attn-layers", "1",
            "--hidden-dim", "16", "--slot-emb", "8", "--attn-heads", "2",
            "--attn-ff", "24", "--event-dt", "--demos", str(demos),
            "--epochs", "1", "--batch-seqs", "4", "--threads", "2",
            "--val-frac", "0.25", "--seed", "0", "--device", "cpu",
            "--out", str(out)]
        if grad_checkpoint:
            cmd.append("--grad-checkpoint")
        proc = subprocess.run(cmd, cwd=repo, capture_output=True, text=True,
                              timeout=120)
        assert proc.returncode == 0, proc.stderr[-1000:]
        manifest = json.loads((out / "bc_manifest.json").read_text())
        log = [json.loads(line) for line in
               (out / "train_log.jsonl").read_text().splitlines()]
        return manifest, log

    plain_m, plain_log = run("plain", False)
    gc_m, gc_log = run("gc", True)
    assert gc_m["grad_checkpoint"] is True
    assert plain_m["grad_checkpoint"] is False
    assert gc_m["slot_emb"] == 8 and gc_m["attn_heads"] == 2
    assert gc_m["attn_ff"] == 24 and gc_m["device"] == "cpu"
    assert plain_log[0]["val_loss"] == pytest.approx(
        gc_log[0]["val_loss"], abs=1e-5)
    assert np.isfinite(gc_log[0]["train_loss"])
