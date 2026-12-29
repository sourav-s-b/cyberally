import pytest

from environment.owasp import BlueAction, OWASPJuiceShopEnv, RedAction, TwinState
from environment.owasp.adapters import (blue_action_from_cage4,
                                        red_action_from_cage4)
from environment.owasp.observations import (BLUE_FORBIDDEN_KEYS,
                                            validate_blue_observation)


def test_initial_blue_observation_is_strict_and_truth_free():
    env = OWASPJuiceShopEnv(seed=1)
    obs = env.reset()
    assert validate_blue_observation(obs) is obs
    assert obs["schema_version"] == "owasp-twin-obs-v1"
    assert obs["service"]["web_server_up"] is True
    assert obs["traffic"]["requests"] == 0
    assert env.ground_truth()["compromised"] is False
    _assert_no_forbidden(obs)


def _assert_no_forbidden(value):
    if isinstance(value, dict):
        assert not (set(value) & BLUE_FORBIDDEN_KEYS)
        assert "success" not in value
        for item in value.values():
            _assert_no_forbidden(item)
    elif isinstance(value, list):
        for item in value:
            _assert_no_forbidden(item)


def test_sqli_changes_truth_but_blue_only_sees_traffic():
    env = OWASPJuiceShopEnv()
    env.reset()
    result = env.step(RedAction.SQL_INJECTION, BlueAction.MONITOR)
    assert result.red["success"] is True
    assert env.ground_truth()["compromised"] is True
    assert env.ground_truth()["attack_detected"] is True
    assert result.blue_observation["traffic"]["sql_keyword_requests"] >= 1
    assert result.blue_observation["traffic"]["requests"] == 2
    _assert_no_forbidden(result.blue_observation)
    validate_blue_observation(result.blue_observation)
    # Red gets its own HTTP outcome; Blue never gets Red's success flag.
    assert result.red_observation["last_status"] == 200
    assert "compromised" not in result.red_observation


def test_blue_containment_actions_change_observable_traffic():
    env = OWASPJuiceShopEnv()
    env.reset()
    blocked = env.step(
        RedAction.SQL_INJECTION,
        BlueAction.BLOCK_IP,
        actor_ip="203.0.113.10",
        blue_context={"target_ip": "203.0.113.10"},
    )
    assert blocked.blue["executed"] is True
    assert "203.0.113.10" in blocked.blue_observation["defender"]["blocked_ips"]
    next_red = env.step(RedAction.XSS, BlueAction.MONITOR,
                        actor_ip="203.0.113.10")
    assert next_red.red["status"] == 403
    assert next_red.red["success"] is False

    env.reset()
    throttled = env.step(
        RedAction.DISCOVER_APPLICATION, BlueAction.THROTTLE,
        blue_context={"target_ip": "203.0.113.10"})
    assert throttled.blue["executed"] is True
    limited = env.step(RedAction.XSS, BlueAction.MONITOR)
    assert limited.red["status"] == 429
    assert limited.blue_observation["traffic"]["rate_limited"] == 1

    env.reset()
    env.step(RedAction.BROKEN_AUTHENTICATION, BlueAction.MONITOR)
    assert env.ground_truth()["authenticated"] is True
    revoked = env.step(RedAction.NOOP, BlueAction.REVOKE_SESSION,
                       blue_context={"session_token": "sess-admin-1"})
    assert revoked.blue["executed"] is True
    after = env.step(RedAction.IDOR, BlueAction.MONITOR,
                     session_token="sess-admin-1")
    assert after.red["status"] == 401


def test_restart_clears_compromise_and_pause_blocks_requests():
    env = OWASPJuiceShopEnv()
    env.reset()
    env.step(RedAction.XSS, BlueAction.MONITOR)
    assert env.ground_truth()["compromised"] is True
    assert env.ground_truth()["installed_xss_count"] == 1
    restart = env.step(RedAction.NOOP, BlueAction.RESTART)
    assert restart.blue["executed"] is True
    assert env.ground_truth()["compromised"] is False
    assert env.ground_truth()["installed_xss_count"] == 0

    env.step(RedAction.NOOP, BlueAction.PAUSE)
    unavailable = env.step(RedAction.SQL_INJECTION, BlueAction.MONITOR)
    assert unavailable.red["status"] == 503
    env.step(RedAction.NOOP, BlueAction.UNPAUSE)
    recovered = env.step(RedAction.DISCOVER_APPLICATION, BlueAction.MONITOR)
    assert recovered.red["status"] == 200


def test_reset_restores_initial_state_and_counts_resets():
    env = OWASPJuiceShopEnv()
    env.reset()
    env.step(RedAction.SQL_INJECTION, BlueAction.BLOCK_IP,
             blue_context={"target_ip": "203.0.113.10"})
    env.reset()
    assert env.ground_truth()["compromised"] is False
    assert env.ground_truth()["tick"] == 0
    assert env.state.blocked_ips == set()
    assert env.state.reset_count == 2


def test_action_aliases_and_cage4_adapters():
    assert BlueAction.NOOP.value == BlueAction.MONITOR.value
    assert BlueAction.BLOCK.value == BlueAction.BLOCK_IP.value
    assert BlueAction.RESTORE.value == BlueAction.RESTART.value
    assert blue_action_from_cage4("Sleep") is BlueAction.MONITOR
    assert blue_action_from_cage4("Analyse") is BlueAction.DETECT
    assert blue_action_from_cage4("Remove") is BlueAction.BLOCK_IP
    assert blue_action_from_cage4("Restore") is BlueAction.RESTART
    assert red_action_from_cage4("ExploitRemoteService") is RedAction.SQL_INJECTION
    with pytest.raises(ValueError):
        blue_action_from_cage4("NotAnAction")


def test_validation_rejects_leaked_ground_truth_keys():
    env = OWASPJuiceShopEnv()
    obs = env.reset()
    obs["compromised"] = True
    with pytest.raises(ValueError):
        validate_blue_observation(obs)
    obs = env.reset()
    obs["traffic"]["attack_detected"] = True
    with pytest.raises(ValueError):
        validate_blue_observation(obs)
    bad = TwinState()
    bad.add_event(status=200, event_kind="x", path="/", method="GET",
                  client_ip="127.0.0.1")
    assert bad.events[-1]["status"] == 200
