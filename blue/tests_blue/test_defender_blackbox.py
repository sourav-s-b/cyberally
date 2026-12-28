import torch as th
from types import SimpleNamespace

from blue.policies.defender import load_defender


def test_load_baselines_blackbox():
    for name in ("round_robin", "masked_random", "sleep"):
        policy, label = load_defender(name, seed=7)
        assert label == name
        assert hasattr(policy, "reset")
        assert hasattr(policy, "select")
        policy.reset()


def test_liquid_factorized_agent_shapes():
    from blue.policies.liquid import LiquidFactorizedAgent

    args = SimpleNamespace(hidden_dim=64, n_agents=5, bilinear_history=0,
                           attn_layers=0, rtg_dim=0, use_rnn=True)
    agent = LiquidFactorizedAgent(872, args)
    x = th.randn(2, 872)
    h = agent.init_hidden().expand(2, -1)
    q, h2 = agent(x, h)
    assert q.shape == (2, 155)
    assert h2.shape == (2, 64)

    args2 = SimpleNamespace(hidden_dim=64, n_agents=5, bilinear_history=1,
                            attn_layers=1, rtg_dim=0, use_rnn=True)
    agent2 = LiquidFactorizedAgent(872, args2)
    q2, _ = agent2(x, agent2.init_hidden().expand(2, -1))
    assert q2.shape == (2, 155)
    (q.sum() + q2.sum()).backward()
    assert all(p.grad is not None for p in agent2.parameters())
