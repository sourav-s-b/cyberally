import json

import pytest

from red.attacks.modules import build_attacks
from red.attacks.planner import (AttackPlannerConfig, InvalidPlan,
                                 OllamaAttackPlanner, attack_catalogue,
                                 run_planned_episode, validate_plan)
from red.attacks.spec import HttpResponse

DISCOVERED = frozenset({"application_discovered", "api_discovered"})


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = 0
        self.messages = []
        self.schema = None

    def complete(self, messages, schema=None):
        self.requests += 1
        self.messages.append(messages)
        self.schema = schema
        if not self.replies:
            raise ValueError("request_budget_exhausted")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class ScriptedTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.sent = []

    def send(self, request):
        self.sent.append(request)
        if not self.responses:
            raise AssertionError("unexpected extra request")
        return self.responses.pop(0)


def _products(n):
    return json.dumps({"data": [{"id": i} for i in range(n)]})


def _plan(attack_id, parameters=None):
    return json.dumps({"attack_id": attack_id,
                       "parameters": parameters or {}})


def test_validate_plan_accepts_safe_module_and_params():
    catalogue = attack_catalogue(build_attacks(), DISCOVERED)
    plan = validate_plan(_plan("idor-user-object", {
        "idor_token": "tok-1.abc", "idor_own_user_id": "1",
        "idor_target_user_id": "2"}), catalogue)
    assert plan.attack_id == "idor-user-object"
    assert plan.parameters["idor_target_user_id"] == "2"
    assert validate_plan(_plan(None), catalogue) is None


@pytest.mark.parametrize("raw,reason", [
    ("not json", "invalid_json"),
    (json.dumps({"attack_id": "x"}), "response_fields"),
    (_plan("unknown-module"), "unknown_attack"),
    (_plan("sqli-product-search", {"sqli_payload": "'; DROP"}), "disallowed_parameter"),
    (_plan("xss-product-review", {"xss_marker": "x"}), "disallowed_parameter"),
    (_plan("xss-product-review", {"xss_product_id": "1 OR 1"}), "invalid_parameter_value"),
    (_plan("idor-user-object", {"idor_token": "has space"}), "invalid_parameter_value"),
    (json.dumps({"attack_id": None, "parameters": {"x": "1"}}),
     "stop_with_parameters"),
])
def test_validate_plan_rejects_unsafe_or_malformed_plans(raw, reason):
    catalogue = attack_catalogue(build_attacks(), DISCOVERED)
    with pytest.raises(InvalidPlan) as exc:
        validate_plan(raw, catalogue)
    assert str(exc.value) == reason


def test_validate_plan_requires_discovered_prerequisites():
    catalogue = attack_catalogue(build_attacks(), frozenset())
    with pytest.raises(InvalidPlan) as exc:
        validate_plan(_plan("broken-auth-whoami"), catalogue)
    assert str(exc.value) == "unavailable_attack"


def test_planner_prompt_contains_modules_not_raw_payloads():
    specs = build_attacks()
    client = FakeClient([_plan(None)])
    planner = OllamaAttackPlanner(specs, client, AttackPlannerConfig())
    plan, row = planner.propose(DISCOVERED, [], turn=0)
    assert plan is None and row["status"] == "done"
    assert row["planner_requests"] == 1
    prompt = json.dumps(client.messages[0])
    assert "sqli-product-search" in prompt
    assert "idor_token" in prompt
    assert "sqli_payload" not in prompt
    assert "<script>" not in prompt
    assert "'))--" not in prompt
    assert "D6_XSS_MARKER" not in prompt
    assert client.schema["properties"]["attack_id"]["enum"][-1] is None


def test_planned_episode_completes_with_zero_invalid_actions(tmp_path):
    attack_log = tmp_path / "attacks.jsonl"
    trace_log = tmp_path / "trace.jsonl"
    client = FakeClient([
        _plan("sqli-product-search"),
        _plan("broken-auth-whoami"),
        _plan(None),
    ])
    planner = OllamaAttackPlanner(build_attacks(), client,
                                  AttackPlannerConfig(max_attacks=4))
    transport = ScriptedTransport([
        HttpResponse(200, _products(0)), HttpResponse(200, _products(5)),
        HttpResponse(401, ""), HttpResponse(200, json.dumps({"email": "a@b.c"})),
    ])
    result = run_planned_episode(
        build_attacks(), planner, base_url="http://127.0.0.1:3000",
        discovered=DISCOVERED, transport=transport, episode_id="s2-1",
        seed=7606, attack_log_path=attack_log, trace_log_path=trace_log)

    summary = result.summary()
    assert summary["executed"] == 2
    assert summary["successes"] == 2
    assert summary["invalid_proposals"] == 0
    assert summary["executed_invalid_actions"] == 0
    assert summary["stopped_reason"] == "done"
    assert result.planned == ["sqli-product-search", "broken-auth-whoami"]
    accepted = [r for r in result.trace if r["status"] == "accepted"]
    assert all(r["planner_latency_ms"] >= 0 for r in accepted)
    executed = [r for r in result.trace if r["status"] == "executed"]
    assert all(r["attack_latency_ms"] >= 0 for r in executed)
    assert executed[0]["parameter_keys"] == []
    assert len(transport.sent) == 4
    attack_rows = [json.loads(line) for line in attack_log.read_text().splitlines()]
    assert len(attack_rows) == 2 and all(r["success"] for r in attack_rows)
    trace_text = trace_log.read_text()
    assert len(trace_text.splitlines()) == 5
    assert "a@b.c" not in trace_text and "<script>" not in trace_text


def test_invalid_plan_is_rejected_and_never_executed(tmp_path):
    client = FakeClient([
        _plan("sqli-product-search", {"sqli_payload": "raw"}),
        _plan(None),
    ])
    planner = OllamaAttackPlanner(build_attacks(), client,
                                  AttackPlannerConfig(max_attacks=3))
    transport = ScriptedTransport([])
    result = run_planned_episode(
        build_attacks(), planner, base_url="http://127.0.0.1:3000",
        discovered=DISCOVERED, transport=transport, episode_id="s2-2",
        seed=7607, trace_log_path=tmp_path / "trace.jsonl")
    assert result.executed == 0
    assert result.invalid_proposals == 1
    assert result.executed_invalid_actions == 0
    assert result.stopped_reason == "done"
    assert transport.sent == []
    assert result.trace[0]["status"] == "rejected"
    assert result.trace[0]["error"] == "disallowed_parameter"


def test_budget_exhaustion_stops_cleanly():
    client = FakeClient([])
    planner = OllamaAttackPlanner(build_attacks(), client)
    result = run_planned_episode(
        build_attacks(), planner, base_url="http://127.0.0.1:3000",
        discovered=DISCOVERED, transport=ScriptedTransport([]),
        episode_id="s2-3", seed=7608)
    assert result.executed == 0
    assert result.stopped_reason == "budget_exhausted"
    assert result.trace[0]["error"] == "request_budget_exhausted"


def test_client_error_is_recorded_without_execution():
    client = FakeClient([TimeoutError("slow")])
    planner = OllamaAttackPlanner(build_attacks(), client)
    result = run_planned_episode(
        build_attacks(), planner, base_url="http://127.0.0.1:3000",
        discovered=DISCOVERED, transport=ScriptedTransport([]),
        episode_id="s2-4", seed=7609)
    assert result.executed == 0
    assert result.stopped_reason == "error"
    assert result.trace[0]["error"] == "TimeoutError"
