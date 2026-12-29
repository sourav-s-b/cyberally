import json

import pytest

from environment.lab.actuators import ActionExecutor, AuditLog
from environment.lab.cage4_adapter import (LabPolicyEnv, LearnedLabDefender,
                                           cage4_env_info_from_model,
                                           decode_lab_action,
                                           lab_host_vector,
                                           lab_observation_to_cage4_host_view)
from environment.lab.policy import (RuleLabDefender, build_lab_defender)
from environment.lab.runner import (observation_from_outcomes,
                                    run_lab_episode, seeded_attack_order)
from environment.lab.telemetry import load_jsonl
from environment.owasp.observations import validate_blue_observation
from red.attacks.modules import build_attacks
from red.attacks.spec import AttackContext, HttpResponse

DISCOVERED = frozenset({"application_discovered", "api_discovered"})


def _products(n):
    return json.dumps({"data": [{"id": i} for i in range(n)]})


class PathTransport:
    def __init__(self):
        self.sent = []

    def send(self, request):
        self.sent.append(request)
        if "/rest/products/search" in request.url:
            if "zzzz_no_match" in request.url:
                return HttpResponse(200, _products(0))
            return HttpResponse(200, _products(6))
        if "/rest/user/whoami" in request.url:
            if "Authorization" in request.headers:
                return HttpResponse(200, json.dumps({"email": "admin@juice-sh.op"}))
            return HttpResponse(401, "")
        raise AssertionError(f"unexpected request {request.url}")


class RecordingExecutor:
    def __init__(self, decision_action="restart"):
        self.calls = []

    def execute(self, action, *, target=None, params=None, approve=False):
        self.calls.append((action, target, dict(params or {}), approve))
        return {"schema_version": "lab-action-v1", "action": action,
                "executed": True, "ok": True, "backend": "fake"}


def _subset_specs():
    ids = {"sqli-product-search", "broken-auth-whoami"}
    return [spec for spec in build_attacks() if spec.attack_id in ids]


def test_seeded_attack_order_is_reproducible_and_complete():
    specs = build_attacks()
    first = [s.attack_id for s in seeded_attack_order(specs, 7)]
    second = [s.attack_id for s in seeded_attack_order(specs, 7)]
    assert first == second
    assert sorted(first) == sorted(s.attack_id for s in specs)
    other = [s.attack_id for s in seeded_attack_order(specs, 8)]
    assert sorted(other) == sorted(first)


def test_observation_from_outcomes_is_log_derived_only():
    outcomes = [{
        "requests": [
            {"method": "GET", "path": "/rest/products/search?q=zzzz"},
            {"method": "GET", "path": "/rest/products/search?q=%27%29%29--"},
            {"method": "GET", "path": "/api/Users/2"},
            {"method": "POST", "path": "/rest/user/login"},
        ],
        "responses": [
            {"status": 200, "path": "/rest/products/search?q=zzzz"},
            {"status": 200, "path": "/rest/products/search?q=%27%29%29--"},
            {"status": 200, "path": "/api/Users/2"},
            {"status": 401, "path": "/rest/user/login"},
        ],
    }]
    obs = observation_from_outcomes(outcomes, tick=3,
                                    client_ip="203.0.113.10")
    validate_blue_observation(obs)
    assert obs["traffic"]["requests"] == 4
    assert obs["traffic"]["status_2xx"] == 3
    assert obs["traffic"]["auth_failures"] == 1
    assert obs["traffic"]["sql_keyword_requests"] == 1
    assert obs["traffic"]["idor_path_requests"] == 1
    assert obs["traffic"]["last_client_ip"] == "203.0.113.10"
    assert "success" not in json.dumps(obs)
    assert all("success" not in log for log in obs["recent_logs"])


def test_episode_runner_logs_timings_decisions_and_telemetry(tmp_path):
    log = tmp_path / "episode.jsonl"
    telemetry = tmp_path / "telemetry.jsonl"
    resets = []
    executor = RecordingExecutor()
    defender = RuleLabDefender()
    result = run_lab_episode(
        _subset_specs(),
        AttackContext("http://127.0.0.1:3000", DISCOVERED, {}),
        PathTransport(), episode_id="ep-1", seed=11,
        defender=defender, executor=executor, approve=False,
        reset_fn=lambda: (resets.append(1) or {"ok": True}),
        log_path=log, telemetry_log_path=telemetry)
    summary = result.summary()
    assert summary["attacks"] == 2
    assert summary["successes"] == 2
    assert summary["actions_proposed"] == ["restart", "restart"]
    assert summary["actions_executed"] == 2
    assert summary["time_unit"] == "wall_clock"
    assert resets == [1]
    assert [call[0] for call in executor.calls] == ["restart", "restart"]
    assert all(call[3] is False for call in executor.calls)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 2
    for row in rows:
        assert row["schema_version"] == "lab-episode-v1"
        assert row["time_unit"] == "wall_clock"
        assert set(row["timings"]) == {
            "attack_ms", "decision_ms", "action_ms", "step_ms", "time_unit"}
        assert row["decision"]["action"] == "restart"
        assert row["execution"]["ok"] is True
    records = load_jsonl(telemetry)
    assert records
    assert all(r["origin"] == "real_lab" for r in records)


def test_runner_redacts_revoked_session_token(tmp_path):
    log = tmp_path / "episode.jsonl"
    token = "secret-session-token-123"
    result = run_lab_episode(
        _subset_specs()[:1],
        AttackContext("http://127.0.0.1:3000", DISCOVERED, {}),
        PathTransport(), episode_id="ep-2", seed=3,
        defender=lambda outcomes, obs: {"action": "revoke_session"},
        executor=RecordingExecutor(), approve=True,
        log_path=log, session_token=token)
    assert result.steps[0]["decision"]["action"] == "revoke_session"
    assert token not in log.read_text()
    assert result.steps[0]["decision"]["target"] == "redacted"


def test_rule_defender_uses_confirmed_success_only():
    rule = RuleLabDefender()
    assert rule.decide([])["action"] == "monitor"
    skipped = rule.decide([{"success": True, "skipped": True}])
    assert skipped["action"] == "monitor"
    hit = rule.decide([{"success": True, "skipped": False,
                        "attack_id": "sqli-product-search"}])
    assert hit["action"] == "restart"
    with pytest.raises(ValueError):
        RuleLabDefender(on_success="shell")


def test_cage4_mapper_geometry_and_fake_policy_action_mapping():
    obs = observation_from_outcomes([{
        "requests": [{"method": "GET", "path": "/rest/user/login"}],
        "responses": [{"status": 401}],
    }], tick=1, client_ip="203.0.113.10")
    view = lab_observation_to_cage4_host_view(obs)
    assert view["Interface"][0]["ip_address"] == "10.0.0.10"
    assert len(view["Sessions"]) == 1
    assert view["Processes"][0]["Connections"][0]["remote_address"] == "203.0.113.10"
    assert len(lab_host_vector(obs)) == 10
    modeled = {"temporal_features": ["ages", "belief"],
               "include_root_session": True}
    info = cage4_env_info_from_model(modeled)
    assert info["n_agents"] == 5
    assert info["n_actions"] == 155
    assert info["obs_shape"] == 51 * 17
    assert info["host_vector_len"] == 17

    class FakePolicy:
        temporal_features = ()
        include_root_session = True

        def __init__(self, choice):
            self.choice = choice
            self.reset_called = False

        def reset(self):
            self.reset_called = True

        def select(self, env, agent):
            assert agent == "blue_agent_0"
            assert len(env.get_obs_agent(0)) == 51 * 10
            mask = env.get_avail_agent_actions(0)
            assert mask[1] == 1 and mask[3] == 1
            return self.choice

    policy = FakePolicy(3)
    defender = LearnedLabDefender(policy)
    decision = defender.act(obs)
    assert decision["action"] == "block_ip"
    assert decision["target"] == "203.0.113.10"
    assert decision["cage4_action"] == "Remove"
    assert policy.reset_called is True
    assert decode_lab_action(0)["action"] == "monitor"
    assert decode_lab_action(4)["action"] == "restart"
    assert decode_lab_action(999)["action"] == "monitor"


def test_build_lab_defender_includes_baselines_through_same_adapter():
    assert isinstance(build_lab_defender("rule"), RuleLabDefender)
    learned = build_lab_defender("sleep", seed=1)
    assert isinstance(learned, LearnedLabDefender)
    decision = learned.act(observation_from_outcomes([], tick=0))
    assert decision["action"] in {
        "monitor", "detect", "block_ip", "restart"}
