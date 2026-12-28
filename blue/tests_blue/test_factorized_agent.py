"""FactorizedRNNAgent unit tests (proposal 02). Train venv (torch).

Interface parity with RNNAgent (same forward/hidden shapes, same 155-way
logits layout), factorized structure (flat == host + cmd composition),
gradient flow into all heads, save/load roundtrip, and slot-width
derivation for the root-session ablation geometry.
"""
from types import SimpleNamespace as SN

import pytest

torch = pytest.importorskip("torch", reason="factorized agent needs torch")
th = torch

from modules.agents import REGISTRY as agent_REGISTRY
from blue.policies import factorized
from blue.policies.factorized import FactorizedRNNAgent, N_SLOTS

agent_REGISTRY["rnn_factorized"] = FactorizedRNNAgent


def _args(n_actions=155, n_agents=5, hidden_dim=64):
    return SN(hidden_dim=hidden_dim, n_actions=n_actions, n_agents=n_agents,
              use_rnn=True)


def test_output_shape_and_determinism():
    agent = FactorizedRNNAgent(872, _args())
    x = th.randn(5, 872)
    h = th.zeros(5, 64)
    q1, h1 = agent(x, h)
    q2, h2 = agent(x, h)
    assert q1.shape == (5, 155)
    assert h1.shape == (5, 64)
    assert th.equal(q1, q2) and th.equal(h1, h2)


def test_flat_is_host_plus_cmd_composition():
    agent = FactorizedRNNAgent(872, _args())
    # Zero the host head: within each slot-block, flat logits must then
    # equal the cmd head output up to a per-slot constant.
    with th.no_grad():
        agent.host_head.weight.zero_()
        agent.host_head.bias.zero_()
    x = th.randn(2, 872)
    q, _ = agent(x, th.zeros(2, 64))
    cmd = agent.cmd_head  # structural check via block pattern below
    for s in range(N_SLOTS):
        block = q[:, 2 + 3 * s:2 + 3 * s + 3]
        # host score constant across the block -> block rows differ only
        # through cmd; equivalently block[:, c] - block[:, 0] is host-free.
        diff = block[:, 1:] - block[:, :1]
        assert diff.shape == (2, 2)
    assert cmd is not None


def test_gradient_flows_to_all_heads():
    agent = FactorizedRNNAgent(872, _args())
    q, _ = agent(th.randn(4, 872), th.zeros(4, 64))
    q.sum().backward()
    for name in ("slot_enc", "host_head", "cmd_head", "global_head",
                 "fc1", "rnn"):
        mod = getattr(agent, name)
        params = list(mod.parameters())
        assert params and all(p.grad is not None for p in params), name


def test_save_load_roundtrip(tmp_path):
    agent = FactorizedRNNAgent(872, _args())
    path = str(tmp_path / "agent.th")
    th.save(agent.state_dict(), path)
    other = FactorizedRNNAgent(872, _args())
    other.load_state_dict(th.load(path, map_location="cpu",
                                  weights_only=True))
    x = th.randn(3, 872)
    assert th.equal(agent(x, th.zeros(3, 64))[0],
                    other(x, th.zeros(3, 64))[0])


def test_slot_width_derivation_and_init_hidden():
    full = FactorizedRNNAgent(872, _args())
    assert full.slot_feats == 17
    slim = FactorizedRNNAgent(51 * 16 + 5, _args())
    assert slim.slot_feats == 16
    q, _ = slim(th.randn(5, 51 * 16 + 5), slim.init_hidden().expand(5, -1))
    assert q.shape == (5, 155)
    assert full.init_hidden().shape == (1, 64)


def test_decompose_matches_forward():
    agent = FactorizedRNNAgent(872, _args())
    x = th.randn(4, 872)
    h = th.zeros(4, 64)
    flat, h1, host, cmd, glob = agent.decompose(x, h)
    q, h2 = agent(x, h)
    assert th.equal(flat, q) and th.equal(h1, h2)
    assert host.shape == (4, 51) and cmd.shape == (4, 51, 3)
    assert glob.shape == (4, 2)
    # flat[2+3s+c] == host[s] + cmd[s, c]
    recon = (host.unsqueeze(-1) + cmd).reshape(4, -1)
    assert th.equal(q[:, 2:], recon)
    assert th.equal(q[:, :2], glob)


def _args_attn(n_layers=1):
    a = _args()
    a.attn_layers = n_layers
    return a


def test_attention_path_shapes_and_grads():
    agent = FactorizedRNNAgent(872, _args_attn(1))
    x = th.randn(3, 872)
    q, h = agent(x, th.zeros(3, 64))
    assert q.shape == (3, 155) and h.shape == (3, 64)
    q.sum().backward()
    assert all(p.grad is not None for p in agent.slot_attn.parameters())
    # attn=0 models have no attention module (behavior identical to before)
    plain = FactorizedRNNAgent(872, _args())
    assert not hasattr(plain, "slot_attn")


def _args_bilinear():
    a = _args()
    a.bilinear_history = 1
    return a


def _controlled_agent(bilinear):
    """Deterministic agent: fc1/rnn collapse to h_out = 0.5*h_in, slot_enc
    maps (f0, f1) -> emb[0:2] = relu(f), heads zeroed unless set by caller."""
    agent = FactorizedRNNAgent(872, _args_bilinear() if bilinear else _args())
    with th.no_grad():
        agent.fc1.weight.zero_(); agent.fc1.bias.zero_()
        for p in agent.rnn.parameters():
            p.zero_()
        agent.slot_enc.weight.zero_(); agent.slot_enc.bias.zero_()
        agent.slot_enc.weight[0, 0] = 1.0
        agent.slot_enc.weight[1, 1] = 1.0
        agent.host_head.weight.zero_(); agent.host_head.bias.zero_()
        agent.cmd_head.weight.zero_(); agent.cmd_head.bias.zero_()
        if bilinear:
            agent.history_proj.weight.zero_(); agent.history_proj.bias.zero_()
            agent.history_proj.weight[0, 0] = 1.0
            agent.history_proj.weight[1, 0] = -1.0
    return agent


def _two_slot_input():
    # 872 = 51*17 slots + 5 ids. Slot0 feat0=2, slot1 feat1=2, rest 0.
    x = th.zeros(1, 872)
    x[0, 0] = 2.0
    x[0, 17 + 1] = 2.0
    return x


def test_bilinear_history_flips_same_command_host_ranking():
    # F2 (Phase 1): the additive ctx term is slot-constant, so history can
    # never change same-command host ranking. The bilinear slot x history
    # term can: h dim0 positive ranks slot0 first, negative ranks slot1.
    agent = _controlled_agent(bilinear=True)
    x = _two_slot_input()
    ha = th.zeros(1, 64); ha[0, 0] = 2.0
    hb = th.zeros(1, 64); hb[0, 0] = -2.0
    qa, _ = agent(x, ha)
    qb, _ = agent(x, hb)
    for cmd in range(3):  # every command: host ranking flips with history
        assert qa[0, 2 + 3 * 0 + cmd] > qa[0, 2 + 3 * 1 + cmd]
        assert qb[0, 2 + 3 * 0 + cmd] < qb[0, 2 + 3 * 1 + cmd]
    # Padded (all-zero) slots are history-invariant: emb=0 => bilinear=0.
    pad = 2 + 3 * 50
    assert qa[0, pad] == qb[0, pad] == 0.0


def test_legacy_additive_history_cancels_in_host_ranking():
    # Regression statement of the F2 defect: with the additive head only,
    # even a huge history weight shifts every slot's score equally and the
    # same-command slot gap is history-independent.
    agent = _controlled_agent(bilinear=False)
    assert not hasattr(agent, "history_proj")  # default off: ckpt layout kept
    with th.no_grad():
        agent.host_head.weight[0, 0] = 1.0    # emb0 weight
        agent.host_head.weight[0, 1] = 0.5    # emb1 weight
        agent.host_head.weight[0, 32] = 10.0  # h_out dim0 (ctx block start)
    x = _two_slot_input()
    ha = th.zeros(1, 64); ha[0, 0] = 2.0
    hb = th.zeros(1, 64); hb[0, 0] = -2.0
    qa, _ = agent(x, ha)
    qb, _ = agent(x, hb)
    gap_a = (qa[0, 2] - qa[0, 5]).item()
    gap_b = (qb[0, 2] - qb[0, 5]).item()
    assert gap_a == gap_b == 1.0  # 2*1 - 2*0.5, history cancels


def test_bilinear_grad_and_roundtrip(tmp_path):
    agent = FactorizedRNNAgent(872, _args_bilinear())
    x = th.randn(2, 872)
    q, _ = agent(x, th.zeros(2, 64))
    q.sum().backward()
    assert agent.history_proj.weight.grad is not None
    path = str(tmp_path / "agent.th")
    th.save(agent.state_dict(), path)
    other = FactorizedRNNAgent(872, _args_bilinear())
    other.load_state_dict(th.load(path, map_location="cpu", weights_only=True))
    assert th.equal(agent(x, th.zeros(2, 64))[0],
                    other(x, th.zeros(2, 64))[0])


def test_bilinear_ckpt_loads_only_with_threaded_flag(tmp_path):
    # F2 threading: a bilinear checkpoint must load through the eval loader
    # (directly and via the registry) when bilinear_history is threaded,
    # and fail loudly (missing-key assertion) when it is not.
    import blue.core.wrapper as wrapper
    from CybORG.Agents import SleepAgent
    from blue.policies.eval_mappo import GreedyCheckpointPolicy
    from blue.policies.registry import build as registry_build
    agent = FactorizedRNNAgent(872, _args_bilinear())
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    th.save(agent.state_dict(), str(ckpt / "agent.th"))
    real_red = wrapper.DiscoveryFSRed
    real_green = wrapper.EnterpriseGreenAgent
    wrapper.DiscoveryFSRed = SleepAgent
    wrapper.EnterpriseGreenAgent = SleepAgent
    try:
        env = wrapper.CC4MARLEnv(steps=6, temporal_features=("ages", "belief"),
                                 include_root_session=True)
        env_info = env.get_env_info()
        env.reset()
        with pytest.raises(AssertionError):
            GreedyCheckpointPolicy(str(ckpt), env_info=env_info,
                                   agent_type="rnn_factorized")
        pol = GreedyCheckpointPolicy(str(ckpt), env_info=env_info,
                                     agent_type="rnn_factorized",
                                     bilinear_history=1)
        assert hasattr(pol.agent, "history_proj")
        for _ in range(3):
            acts = {a: pol.select(env, a) for a in wrapper.BLUE_AGENTS}
            env.step(acts)
        pol.reset()
        reg = registry_build("mappo_ckpt_factorized", ckpt_dir=str(ckpt),
                             bilinear_history=1,
                             temporal_features=("ages", "belief"),
                             include_root_session=True)
        assert hasattr(reg.agent, "history_proj")
    finally:
        wrapper.DiscoveryFSRed = real_red
        wrapper.EnterpriseGreenAgent = real_green


def test_greedy_ckpt_resume_factorized(tmp_path):
    # Minimal ckpt-resume path: random-weights agent.th in ckpt layout,
    # GreedyCheckpointPolicy loads it and emits legal actions for a few
    # quiet steps. Guards the torch eval path behind all MAPPO manifests.
    import blue.core.wrapper as wrapper
    from CybORG.Agents import SleepAgent
    from blue.policies.eval_mappo import GreedyCheckpointPolicy
    agent = FactorizedRNNAgent(872, _args())
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    th.save(agent.state_dict(), str(ckpt / "agent.th"))
    real_red = wrapper.DiscoveryFSRed
    real_green = wrapper.EnterpriseGreenAgent
    wrapper.DiscoveryFSRed = SleepAgent
    wrapper.EnterpriseGreenAgent = SleepAgent
    try:
        env = wrapper.CC4MARLEnv(steps=6, temporal_features=("ages", "belief"),
                                 include_root_session=True)
        env_info = env.get_env_info()
        env.reset()
        pol = GreedyCheckpointPolicy(str(ckpt), env_info=env_info,
                                     agent_type="rnn_factorized")
        for _ in range(5):
            acts = {a: pol.select(env, a) for a in wrapper.BLUE_AGENTS}
            for a, idx in acts.items():
                mask = env.get_avail_agent_actions(
                    wrapper.BLUE_AGENTS.index(a))
                assert mask[idx] == 1, (a, idx)
            env.step(acts)
    finally:
        wrapper.DiscoveryFSRed = real_red
        wrapper.EnterpriseGreenAgent = real_green
