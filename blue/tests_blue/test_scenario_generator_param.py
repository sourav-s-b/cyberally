"""G0-min prep (Phase 2, no seeds spent): CC4MARLEnv accepts an ESG subclass
via scenario_generator_class so fixed host-count cells ({3,10}x{1,6}) can be
realized without touching the pristine simulator. Default construction is
bit-exact theta0; cells exceeding the F3 per-subnet bounds raise at reset.
"""
from collections import Counter

import pytest

import blue.core.wrapper as wrapper
from CybORG.Simulator.Scenarios import EnterpriseScenarioGenerator


def _fixed_gen(users, servers, name):
    return type(name, (EnterpriseScenarioGenerator,), {
        "MIN_USER_HOSTS": users, "MAX_USER_HOSTS": users,
        "MIN_SERVER_HOSTS": servers, "MAX_SERVER_HOSTS": servers,
    })


def _per_subnet_counts(hosts):
    subnets = {}
    for h in hosts:
        if "_user_host_" in h:
            key, kind = h.split("_user_host_", 1)[0], "user"
        elif "_server_host_" in h:
            key, kind = h.split("_server_host_", 1)[0], "server"
        else:
            continue
        subnets.setdefault(key, Counter())[kind] += 1
    return subnets


def test_fixed_small_cell_realizes_counts():
    gen = _fixed_gen(3, 1, "Fixed31")
    env = wrapper.CC4MARLEnv(steps=10, scenario_generator_class=gen)
    env.reset(seed=7629)
    assert env.get_env_info()["scenario_generator"] == "Fixed31"
    for agent in wrapper.BLUE_AGENTS:
        for subnet, counts in _per_subnet_counts(
                env.hostnames[agent]).items():
            assert counts["user"] == 3, (agent, subnet, counts)
            assert counts["server"] == 1, (agent, subnet, counts)
    env.close()


def test_upper_cell_at_f3_bounds_passes():
    gen = _fixed_gen(10, 6, "Fixed106")
    env = wrapper.CC4MARLEnv(steps=10, scenario_generator_class=gen)
    env.reset(seed=7629)
    for agent in wrapper.BLUE_AGENTS:
        for counts in _per_subnet_counts(env.hostnames[agent]).values():
            assert counts["user"] == 10 and counts["server"] == 6
    assert env.obs_size == 510 and env.n_actions == 155
    env.close()


def test_cell_exceeding_f3_bound_raises_at_reset():
    gen = _fixed_gen(11, 1, "Fixed111")
    env = wrapper.CC4MARLEnv(steps=10, scenario_generator_class=gen)
    with pytest.raises(ValueError, match="MAX_USER_HOSTS"):
        env.reset(seed=7629)


def test_default_path_unchanged_and_deterministic():
    a = wrapper.CC4MARLEnv(steps=10)
    a.reset(seed=7629)
    b = wrapper.CC4MARLEnv(steps=10, scenario_generator_class=None)
    b.reset(seed=7629)
    assert a.hostnames == b.hostnames
    assert a.get_env_info()["scenario_generator"] == \
        "EnterpriseScenarioGenerator"
    a.close(); b.close()


def test_invalid_generator_class_rejected():
    with pytest.raises(TypeError, match="EnterpriseScenarioGenerator"):
        wrapper.CC4MARLEnv(steps=10, scenario_generator_class=int)
    with pytest.raises(TypeError, match="EnterpriseScenarioGenerator"):
        wrapper.CC4MARLEnv(steps=10, scenario_generator_class=dict)
