import json
from types import SimpleNamespace

import pytest

from environment.lab.docker_lab import (COMPOSE_FILE, ComposeLab,
                                        DEFAULT_CONTAINER)


def _completed(returncode=0, stdout="", stderr=""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def test_compose_config_is_pinned_and_zone_isolated():
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load(COMPOSE_FILE.read_text())
    services = data["services"]
    assert set(services) == {
        "juice-shop", "app-defender", "proxy", "attacker"}
    image = services["juice-shop"]["image"]
    assert "@sha256:" in image
    assert services["juice-shop"].get("ports") is None
    assert set(services["juice-shop"]["networks"]) == {"app_net"}
    assert set(services["app-defender"]["networks"]) == {"app_net"}
    assert services["app-defender"]["networks"]["app_net"][
        "ipv4_address"] == "10.200.20.3"
    assert set(services["attacker"]["networks"]) == {"attacker_net"}
    assert set(services["proxy"]["networks"]) == {
        "attacker_net", "app_net", "edge_net"}
    assert services["attacker"]["networks"]["attacker_net"][
        "ipv4_address"] == "10.200.10.10"
    assert services["proxy"]["ports"] == [
        "127.0.0.1:${LAB_PORT:-3000}:8080"]
    # Dockerfile ENTRYPOINT runs proxy.py; compose command must be args only.
    assert services["proxy"]["command"][0] == "--listen"
    assert "http://app-defender:8080" in services["proxy"]["command"]
    assert "--network-defense" in services["proxy"]["command"]
    assert "--defense-log" in services["proxy"]["command"]
    assert services["proxy"].get("depends_on", {}).get(
        "app-defender", {}).get("condition") == "service_healthy"
    # Application defender sits between proxy and Juice Shop; args only too.
    assert services["app-defender"]["command"][0] == "--listen"
    assert "http://juice-shop:3000" in services["app-defender"]["command"]
    assert "http://proxy:8080" in services["app-defender"]["command"]
    networks = data["networks"]
    assert networks["attacker_net"]["internal"] is True
    assert networks["app_net"]["internal"] is True
    assert networks["attacker_net"]["ipam"]["config"][0][
        "subnet"] == "10.200.10.0/24"
    assert networks["app_net"]["ipam"]["config"][0][
        "subnet"] == "10.200.20.0/24"
    # Publishing requires a non-internal edge network; no masquerade means
    # no outbound internet path from the proxy.
    assert networks["edge_net"]["driver_opts"][
        "com.docker.network.bridge.enable_ip_masquerade"] == "false"
    # Single-use reset/recreate semantics: no persistent database volume is
    # shared with the host; only proxy logs are persisted in the lab volume.
    assert set(data["volumes"]) == {"lab_logs"}
    assert services["juice-shop"].get("volumes") is None
    assert services["juice-shop"]["restart"] == "no"
    # Distroless image: healthcheck must use the absolute node entrypoint.
    assert services["juice-shop"]["healthcheck"]["test"][1] == "/nodejs/bin/node"


def test_reset_recreate_uses_down_v_then_up_build():
    calls = []

    def runner(cmd, **kwargs):
        calls.append(cmd)
        return _completed(0)

    lab = ComposeLab(COMPOSE_FILE, project="test-proj", runner=runner)
    result = lab.reset_recreate()
    assert result["ok"] is True
    assert calls[0][:4] == ["docker", "compose", "-f", str(COMPOSE_FILE)]
    assert calls[0][4:6] == ["-p", "test-proj"]
    assert calls[0][6:] == ["down", "--remove-orphans", "-v"]
    assert calls[1][6:] == ["up", "-d", "--build"]


def test_reset_recreate_stops_if_down_fails():
    calls = []

    def runner(cmd, **kwargs):
        calls.append(cmd)
        return _completed(1, stderr="daemon down")

    lab = ComposeLab(COMPOSE_FILE, runner=runner)
    result = lab.reset_recreate()
    assert result["ok"] is False
    assert len(calls) == 1
    assert result["up"] is None


def test_egress_and_internal_checks_interpret_exit_codes():
    commands = []

    def runner(cmd, **kwargs):
        commands.append(cmd)
        joined = " ".join(cmd)
        if "node -e" in joined:
            return _completed(42, stderr="aborted")
        return _completed(0, stdout="200")

    lab = ComposeLab(COMPOSE_FILE, runner=runner)
    egress = lab.egress_check()
    assert egress["denied"] is True and egress["ok"] is True
    assert egress["allowed"] is False
    # Distroless image: use the absolute node path, not bare `node`.
    assert "/nodejs/bin/node" in commands[0]
    assert "node" not in commands[0]
    internal = lab.internal_check()
    assert internal["reachable"] is True and internal["ok"] is True

    def runner_allowed(cmd, **kwargs):
        return _completed(0)

    allowed = ComposeLab(COMPOSE_FILE, runner=runner_allowed).egress_check()
    assert allowed["allowed"] is True
    assert allowed["denied"] is False and allowed["ok"] is False


def test_wait_ready_and_smoke_without_daemon():
    statuses = iter([0, 0, 200])
    sleeps = []

    def http_get(url):
        return next(statuses)

    lab = ComposeLab(COMPOSE_FILE, runner=lambda cmd, **kw: _completed(0))
    assert lab.wait_ready("http://127.0.0.1:3000/", http_get=http_get,
                          sleep=sleeps.append, timeout=10) is True
    assert sleeps == [1.0, 1.0]

    def runner(cmd, **kwargs):
        joined = " ".join(cmd)
        if "node -e" in joined:
            return _completed(42)
        if "up" in cmd:
            return _completed(0)
        return _completed(0, stdout="200")

    lab = ComposeLab(COMPOSE_FILE, runner=runner)
    lab.wait_ready = lambda *a, **k: True
    smoke = lab.smoke()
    assert smoke["ok"] is True
    assert smoke["egress"]["denied"] is True
    assert smoke["internal"]["reachable"] is True
    assert DEFAULT_CONTAINER == "cyberally-juice"
