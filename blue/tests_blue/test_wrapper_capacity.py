"""F3 (Phase 1): wrapper subnet-capacity assertion must fail loudly.

Realized counts per subnet (users > MAX_USER_HOSTS=10, servers >
MAX_SERVER_HOSTS=6) break upstream BlueFixedActionWrapper indexing, so the
Blue wrapper raises naming the bound instead of silently truncating or
mis-indexing. Counts are per subnet: agent 4's three subnets are judged
separately, never summed.
"""
import pytest

import blue.core.wrapper as wrapper


def _hosts(subnet, users=0, servers=0, router=True):
    out = []
    if router:
        out.append(f"{subnet}_router")
    out += [f"{subnet}_user_host_{i}" for i in range(users)]
    out += [f"{subnet}_server_host_{i}" for i in range(servers)]
    return out


def test_eleven_users_raises_naming_bound():
    hosts = _hosts("restricted_zone_a_subnet", users=11, servers=2)
    with pytest.raises(ValueError) as exc:
        wrapper.check_subnet_capacity(hosts, agent="blue_agent_0")
    msg = str(exc.value)
    assert "MAX_USER_HOSTS" in msg and "10" in msg and "11" in msg
    assert "restricted_zone_a_subnet" in msg


def test_seven_servers_raises_naming_bound():
    hosts = _hosts("operational_zone_b_subnet", users=3, servers=7)
    with pytest.raises(ValueError) as exc:
        wrapper.check_subnet_capacity(hosts, agent="blue_agent_3")
    msg = str(exc.value)
    assert "MAX_SERVER_HOSTS" in msg and "6" in msg and "7" in msg
    assert "operational_zone_b_subnet" in msg


def test_at_capacity_passes_and_router_ignored():
    hosts = _hosts("office_network_subnet", users=10, servers=6)
    wrapper.check_subnet_capacity(hosts, agent="blue_agent_4")  # no raise


def test_counts_are_per_subnet_not_summed():
    # Agent-4 shape: three subnets each at capacity must pass.
    hosts = (
        _hosts("public_access_zone_subnet", users=10, servers=6)
        + _hosts("admin_network_subnet", users=10, servers=6)
        + _hosts("office_network_subnet", users=10, servers=6)
    )
    wrapper.check_subnet_capacity(hosts, agent="blue_agent_4")


def test_normal_reset_shapes_unchanged():
    # theta0 (default scenario) must keep the historical shapes.
    env = wrapper.CC4MARLEnv(steps=10)
    env.reset(seed=7629)
    info = env.get_env_info()
    assert info["max_hosts_per_agent"] == [51] * 5
    assert info["obs_shape"] == 510 and info["n_actions"] == 155
    env.close()
