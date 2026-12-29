import json
from types import SimpleNamespace

import pytest

from environment.lab.actuators import (ActionExecutor, ActionRequest,
                                       AuditLog, DockerBackend,
                                       ProxyControlClient, parse_action_line,
                                       validate_container, validate_ip)


class FakeProxy:
    def __init__(self):
        self.calls = []

    def block_ip(self, ip):
        self.calls.append(("block_ip", ip))
        return {"ip": ip, "blocked": True}

    def revoke_session(self, token):
        self.calls.append(("revoke_session", token))
        return {"revoked": True}

    def throttle(self, ip, *, limit=0, window_s=60.0):
        self.calls.append(("throttle", ip, limit, window_s))
        return {"ip": ip, "throttled": True, "limit": limit}


def test_contract_validation_and_action_line_parser():
    assert validate_ip("203.0.113.10") == "203.0.113.10"
    with pytest.raises(ValueError):
        validate_ip("not-an-ip")
    assert validate_container("cyberally-juice") == "cyberally-juice"
    with pytest.raises(ValueError):
        validate_container("juice; rm -rf /")
    with pytest.raises(ValueError):
        ActionRequest("shell", "echo")
    req = parse_action_line("throttle 203.0.113.10 limit=3 window_s=30")
    assert req.action == "throttle"
    assert req.params["limit"] == "3"
    with pytest.raises(ValueError):
        parse_action_line("block_ip 203.0.113.10 malformed")


def test_executor_requires_approval_and_logs_failures(tmp_path):
    audit_path = tmp_path / "actions.jsonl"
    proxy = FakeProxy()
    executor = ActionExecutor(
        proxy=proxy, docker=SimpleNamespace(),
        audit=AuditLog(audit_path), approve=False)
    denied = executor.execute("block_ip", target="203.0.113.10")
    assert denied["executed"] is False and denied["ok"] is False
    assert "approval required" in denied["error"]
    assert proxy.calls == []

    ok = executor.execute("block_ip", target="203.0.113.10", approve=True)
    assert ok["executed"] is True and ok["ok"] is True
    assert ok["backend"] == "proxy"
    assert proxy.calls == [("block_ip", "203.0.113.10")]

    bad = executor.execute("not-an-action", target="x", approve=True)
    assert bad["ok"] is False and "allow-listed" in bad["error"]
    bad_ip = executor.execute("block_ip", target="999.1.1.1", approve=True)
    assert bad_ip["ok"] is False and "invalid target IP" in bad_ip["error"]

    rows = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert len(rows) == 4
    assert [row["ok"] for row in rows] == [False, True, False, False]
    assert all(row["schema_version"] == "lab-action-v1" for row in rows)


def test_executor_revoke_does_not_log_raw_token(tmp_path):
    audit_path = tmp_path / "actions.jsonl"
    executor = ActionExecutor(
        proxy=FakeProxy(), docker=SimpleNamespace(),
        audit=AuditLog(audit_path), approve=True)
    token = "super-secret-session-token"
    row = executor.execute("revoke_session", target=token)
    assert row["ok"] is True
    assert row["target"].startswith("sha256:")
    text = audit_path.read_text()
    assert token not in text


def test_docker_backend_fixed_argv_and_restart_failure():
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append((cmd, kwargs))
        if cmd[1] == "restart":
            return SimpleNamespace(returncode=1, stdout="", stderr="boom")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    docker = DockerBackend("cyberally-juice", run=fake_run)
    assert docker.pause()["returncode"] == 0
    assert commands[0][0] == ["docker", "pause", "cyberally-juice"]
    executor = ActionExecutor(docker=docker, approve=True)
    result = executor.execute("restart")
    assert result["executed"] is False and result["ok"] is False
    assert "boom" in result["error"]
    assert commands[-1][0] == ["docker", "restart", "cyberally-juice"]


def test_proxy_control_client_posts_to_allowlisted_endpoints():
    calls = []

    def fake_post(url, payload, headers):
        calls.append((url, payload, headers))
        return 200, {"ok": True}

    client = ProxyControlClient("http://127.0.0.1:8080",
                                control_token="tok", post=fake_post)
    assert client.block_ip("203.0.113.10") == {"ok": True}
    client.throttle("203.0.113.10", limit=2, window_s=5)
    client.revoke_session("secret")
    client.status()
    assert [c[0].split("/__lab/")[1] for c in calls] == [
        "block", "throttle", "revoke", "status"]
    assert all(c[2]["X-Lab-Control-Token"] == "tok" for c in calls)
    assert all(c[0].startswith("http://127.0.0.1:8080/__lab/") for c in calls)
