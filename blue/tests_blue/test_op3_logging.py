import numpy as np
import pytest

import blue.training.log_transitions as lt  # noqa: E402


def _env_kw():
    from blue.training.mappo_guide import ENV_KW
    kw = dict(ENV_KW)
    kw["red_agent"] = "finite"
    return kw


def test_log_episode_contract_gates_and_determinism():
    r = lt.log_episode("guard", 7706, 8, _env_kw())
    assert r["obs"].shape == (7, 5, 867)
    assert r["actions"].shape == (7, 5)
    assert r["rewards"].shape == (7,)
    for t in range(r["actions"].shape[0]):
        for a in range(5):
            assert r["masks"][t, a, r["actions"][t, a]] == 1
    assert r["done"].sum() == 1 and r["done"][-1] == 1
    # native horizon: steps=8 ends at tick 7 (one-step-early, as the
    # mappo guide-window tests also observed)
    r2 = lt.log_episode("guard", 7706, 8, _env_kw())
    assert np.array_equal(r["obs"], r2["obs"])
    assert r["rewards"].tolist() == r2["rewards"].tolist()


def test_random_arm_policy_seed_changes_actions():
    import blue.core.wrapper as w
    seqs = {}
    for pol_seed in (111, 222):
        pol = lt.build_arm("random", api_seed=pol_seed)
        env = w.CC4MARLEnv(seed=7706, steps=10, **_env_kw())
        env.reset(seed=7706)
        pol.reset()
        seqs[pol_seed] = [int(pol.select(env, "blue_agent_0"))
                          for _ in range(8)]
        env.close()
    assert seqs[111] != seqs[222]


def test_v2_pending_and_propensity_channels():
    # F7-lite: pending = env._awaiting at decision time; propensity is 1.0
    # for deterministic arms and 1/n_legal for masked-random.
    r = lt.log_episode("guard", 7706, 8, _env_kw())
    assert r["pending"].shape == r["actions"].shape
    assert set(np.unique(r["pending"])) <= {0, 1}
    assert np.all(r["propensity"] == 1.0)
    # pending implies forced Sleep (only action 0 legal while pending)
    pend = r["pending"].astype(bool)
    assert np.all(r["actions"][pend] == 0)
    assert np.all(r["masks"][pend].sum(axis=-1) == 1)

    rr = lt.log_episode("random", 7706, 8, _env_kw(), pol_seed=4242)
    legal = rr["masks"].sum(axis=-1)
    assert np.allclose(rr["propensity"], 1.0 / legal)


def test_eps_guard_arm_deterministic_and_stochastic():
    r1 = lt.log_episode("eps_guard", 7706, 12, _env_kw(), pol_seed=777,
                        epsilon=0.3)
    r2 = lt.log_episode("eps_guard", 7706, 12, _env_kw(), pol_seed=777,
                        epsilon=0.3)
    assert np.array_equal(r1["actions"], r2["actions"])
    assert np.array_equal(r1["propensity"], r2["propensity"])
    assert r1["propensity"].min() > 0 and r1["propensity"].max() <= 1.0
    # eps=0 collapses to the plain guard arm exactly
    rg = lt.log_episode("eps_guard", 7706, 8, _env_kw(), pol_seed=777,
                        epsilon=0.0)
    rd = lt.log_episode("guard", 7706, 8, _env_kw())
    assert np.array_equal(rg["actions"], rd["actions"])
    assert np.all(rg["propensity"] == 1.0)


def test_pol_seed_actually_threads_into_random_arm():
    # v1 bug being fixed in v2: job metadata recorded distinct pol_seeds
    # but log_episode never received them (all random jobs identical).
    a = lt.log_episode("random", 7706, 12, _env_kw(), pol_seed=111)
    b = lt.log_episode("random", 7706, 12, _env_kw(), pol_seed=222)
    a2 = lt.log_episode("random", 7706, 12, _env_kw(), pol_seed=111)
    assert not np.array_equal(a["actions"], b["actions"])
    assert np.array_equal(a["actions"], a2["actions"])


def test_cli_smoke_writes_v2_manifest(tmp_path, monkeypatch):
    import json
    import sys

    out = tmp_path / "logged.npz"
    man = tmp_path / "logging_manifest.json"
    monkeypatch.setattr(sys, "argv", [
        "log_transitions", "--out", str(out), "--manifest", str(man),
        "--steps", "8", "--seeds", "7706", "--red-agent", "finite",
    ])
    lt.main()
    manifest = json.loads(man.read_text())
    assert manifest["schema_version"] == "op3-logs-v2"
    assert manifest["red_agent"] == "finite"
    assert manifest["seeds"] == [7706]
    assert "eps_guard" in manifest["kinds"]
    d = np.load(out)
    for kind in ("guard", "eps_guard", "random"):
        assert f"pending_{kind}" in d.files
        assert f"propensity_{kind}" in d.files
        assert d[f"pending_{kind}"].shape == d[f"actions_{kind}"].shape
        assert d[f"propensity_{kind}"].min() > 0
    # lengths cover one episode per job: guard/lancer/sleep/eps_guard + 3 random
    assert manifest["episodes_logged"] == 7
    assert int(d["lengths"].sum()) == sum(
        len(d[f"rewards_{k}"]) for k in
        ("guard", "lancer", "sleep", "eps_guard", "random"))


def test_eps_guard_full_exploration_propensity_and_validation():
    # Adapted from the xai branch's logger tests: at epsilon=1 the guard
    # pick carries no extra mass, so propensity is uniform over legal
    # actions; epsilon outside [0, 1] is rejected at construction.
    r = lt.log_episode("eps_guard", 7706, 8, _env_kw(), pol_seed=2,
                       epsilon=1.0)
    assert np.allclose(r["propensity"], 1.0 / r["masks"].sum(axis=2))
    with pytest.raises(ValueError):
        lt.build_arm("eps_guard", api_seed=0, epsilon=1.5)
