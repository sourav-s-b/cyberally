from __future__ import annotations

import json

import pytest

from loop_eval.llm_attacker_pool import build_llm_attempt_pool
from loop_eval.llm_rollout_collector import collect_rollouts, make_llm_red_agent_class


class _FakeClient:
    def __init__(self, config):
        self.config = config


class _FakeConfig:
    model = "fake-model"
    seed = 0


def test_make_llm_red_agent_class_binds_config_client():
    pytest.importorskip("CybORG")
    cls = make_llm_red_agent_class(_FakeConfig(), _FakeClient(_FakeConfig()))
    # class should be constructable with CybORG-like args
    agent = cls(name="Red")
    assert agent.config.model == "fake-model"
    assert agent.client is not None


def test_collect_rollouts_writes_jsonl_and_manifest(tmp_path):
    pool = build_llm_attempt_pool(generation=1, goals=["g1", "g2"], models=["m1"], seeds=[0], red_regimes=["finite"], include_scripted_baseline=False)
    calls = []

    def fake_runner(*, defender, seed, steps, red_agent, red_agent_class, attempt):
        calls.append({"defender": defender, "seed": seed, "steps": steps, "attempt": attempt["attempt_id"], "has_llm_class": red_agent_class is not None})
        return {"episode_reward": -42.0, "steps": steps, "defender_label": "fake"}

    out = tmp_path / "rollouts.jsonl"
    manifest = collect_rollouts(pool=pool, defender="round_robin", steps=50, out_path=out,
                                kind="llm", limit=2, rollout_runner=fake_runner)

    assert manifest["attempt_count"] == 2
    assert manifest["ok_count"] == 2
    assert manifest["error_count"] == 0
    assert len(calls) == 2
    lines = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    assert len(lines) == 2
    assert all(r["status"] == "ok" for r in lines)
    assert all(r["episode_reward"] == -42.0 for r in lines)
    saved_manifest = json.loads(out.with_suffix(".manifest.json").read_text())
    assert saved_manifest["schema_version"] == "cyberally-llm-rollout-manifest-v1"
    assert saved_manifest["generation"] == 1


def test_collect_rollouts_records_errors(tmp_path):
    pool = build_llm_attempt_pool(generation=1, goals=["g1"], models=["m1"], seeds=[0], include_scripted_baseline=False)

    def bad_runner(**kw):
        raise RuntimeError("boom")

    out = tmp_path / "rollouts.jsonl"
    manifest = collect_rollouts(pool=pool, defender="round_robin", steps=10, out_path=out,
                                kind="llm", rollout_runner=bad_runner)
    assert manifest["ok_count"] == 0
    assert manifest["error_count"] == 1
    rec = json.loads(out.read_text().strip())
    assert rec["status"] == "error"
    assert "boom" in rec["error"]


def test_collect_rollouts_uses_llm_factory_for_llm_kind(tmp_path, monkeypatch):
    import loop_eval.llm_rollout_collector as rc

    pool = build_llm_attempt_pool(generation=1, goals=["g1"], models=["m1"], seeds=[0], include_scripted_baseline=False)
    seen = {}

    def fake_make_class(config, client):
        class BoundLLMRedAgent:
            pass
        seen["made_class"] = True
        seen["model"] = config.model
        return BoundLLMRedAgent

    monkeypatch.setattr(rc, "make_llm_red_agent_class", fake_make_class)

    def cfg_factory(attempt):
        seen["cfg_model"] = attempt["model"]
        return _FakeConfig()

    def client_factory(cfg):
        seen["client"] = True
        return _FakeClient(cfg)

    def fake_runner(*, defender, seed, steps, red_agent, red_agent_class, attempt):
        seen["has_class"] = red_agent_class is not None
        seen["class_name"] = getattr(red_agent_class, "__name__", None)
        return {"episode_reward": -1.0, "steps": 5}

    out = tmp_path / "r.jsonl"
    manifest = collect_rollouts(pool=pool, defender="round_robin", steps=5, out_path=out,
                                kind="llm", rollout_runner=fake_runner,
                                llm_config_factory=cfg_factory, llm_client_factory=client_factory)
    assert manifest["ok_count"] == 1
    assert seen["cfg_model"] == "m1"
    assert seen["client"] is True
    assert seen["has_class"] is True
    assert seen["class_name"] == "BoundLLMRedAgent"
    assert seen["made_class"] is True
