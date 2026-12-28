import json
from datetime import datetime

import pytest

from red.attacks.modules import build_attacks
from red.attacks.runner import run_attacks, summarise
from red.attacks.spec import (AttackContext, HttpResponse,
                              PrerequisiteMissing, UnsafeTarget)
from red.attacks.transport import ensure_isolated


def _spec(attack_id):
    return next(s for s in build_attacks() if s.attack_id == attack_id)


def _ctx(discovered=(), params=None):
    return AttackContext("http://127.0.0.1:3000", frozenset(discovered),
                         params or {})


class ScriptedTransport:
    def __init__(self, responses):
        self._responses = list(responses)
        self.sent = []

    def send(self, request):
        self.sent.append(request)
        if not self._responses:
            raise AssertionError("unexpected extra request")
        return self._responses.pop(0)


def _products(n):
    return json.dumps({"status": "success",
                       "data": [{"id": i, "name": f"p{i}"} for i in range(n)]})


def test_sqli_success_and_failure():
    spec = _spec("sqli-product-search")
    ctx = _ctx({"api_discovered"})
    ok = spec.evaluate(
        [HttpResponse(200, _products(0)), HttpResponse(200, _products(6))], ctx)
    assert ok.success is True
    same = spec.evaluate(
        [HttpResponse(200, _products(0)), HttpResponse(200, _products(0))], ctx)
    assert same.success is False
    bad = spec.evaluate(
        [HttpResponse(200, _products(0)), HttpResponse(500, "boom")], ctx)
    assert bad.success is False


def test_broken_auth_success_and_failure():
    spec = _spec("broken-auth-whoami")
    ctx = _ctx({"application_discovered"})
    ok = spec.evaluate(
        [HttpResponse(401, ""),
         HttpResponse(200, json.dumps({"email": "a@b.c"}))], ctx)
    assert ok.success is True
    denied = spec.evaluate([HttpResponse(401, ""), HttpResponse(401, "")], ctx)
    assert denied.success is False


def test_idor_requires_token():
    spec = _spec("idor-user-object")
    with pytest.raises(PrerequisiteMissing):
        spec.build(_ctx({"api_discovered"}))


def test_idor_success_when_other_user_returned():
    spec = _spec("idor-user-object")
    ctx = _ctx({"api_discovered"},
               {"idor_token": "t", "idor_own_user_id": "1",
                "idor_target_user_id": "2"})
    ok = spec.evaluate(
        [HttpResponse(200, json.dumps(
            {"data": {"id": 2, "email": "other@b.c"}})),
         HttpResponse(200, json.dumps(
             {"data": {"id": 1, "email": "me@b.c"}}))], ctx)
    assert ok.success is True
    same = spec.evaluate(
        [HttpResponse(200, json.dumps(
            {"data": {"id": 1, "email": "me@b.c"}})),
         HttpResponse(200, json.dumps(
             {"data": {"id": 1, "email": "me@b.c"}}))], ctx)
    assert same.success is False


def test_xss_success_only_when_unescaped():
    spec = _spec("xss-product-review")
    ctx = _ctx({"application_discovered"})
    raw = "<script>D6_XSS_MARKER</script>"
    ok = spec.evaluate(
        [HttpResponse(201, ""), HttpResponse(200, f"review: {raw}")], ctx)
    assert ok.success is True
    escaped = spec.evaluate(
        [HttpResponse(201, ""),
         HttpResponse(200, "review: &lt;script&gt;")], ctx)
    assert escaped.success is False


def test_runner_skips_without_prerequisite_and_logs(tmp_path):
    log = tmp_path / "nested" / "d6.jsonl"
    outcomes = run_attacks([_spec("sqli-product-search")], _ctx(),
                           ScriptedTransport([]), episode_id="e1", seed=7606,
                           log_path=log)
    assert outcomes[0].skipped is True
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 1
    row = rows[0]
    assert row["skipped"] is True
    assert row["episode_id"] == "e1"
    assert row["seed"] == 7606
    datetime.fromisoformat(row["timestamp"])


def test_runner_executes_and_summarises(tmp_path):
    log = tmp_path / "d6.jsonl"
    transport = ScriptedTransport(
        [HttpResponse(200, _products(0)), HttpResponse(200, _products(6))])
    outcomes = run_attacks([_spec("sqli-product-search")],
                           _ctx({"api_discovered"}), transport,
                           episode_id="e2", seed=7607, log_path=log)
    assert outcomes[0].success is True
    assert len(transport.sent) == 2
    summary = summarise(outcomes)
    assert summary["executed"] == 1
    assert summary["successes"] == 1
    row = json.loads(log.read_text().splitlines()[0])
    assert row["responses"][1]["body_len"] > row["responses"][0]["body_len"]
    assert set(row["requests"][0]) == {
        "method", "path", "label", "body_sha256"}


def test_ensure_isolated_blocks_public_hosts():
    assert ensure_isolated("http://127.0.0.1:3000") == "127.0.0.1"
    assert ensure_isolated("http://10.0.0.5:3000") == "10.0.0.5"
    assert ensure_isolated("http://localhost:3000") == "localhost"
    with pytest.raises(UnsafeTarget):
        ensure_isolated("http://example.com")
