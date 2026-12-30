"""Unit tests for bounded Ollama candidate proposals and closed-loop wiring."""
from __future__ import annotations

import json

import pytest

from loop_eval import closed_loop as cl
from loop_eval import llm_candidates as lc


def _plan(**over):
    base = dict(train=(8201, 8202, 8203, 8204), new_eval=(8205, 8206),
                old_eval=(8207, 8208), retention=(8209, 8210))
    base.update(over)
    return cl.SeedPlan(**base)


def _generation():
    return {
        "pool_id": "pool",
        "generation": 1,
        "seed_plan": {
            "train": [8201, 8202, 8203, 8204],
            "new": [8205, 8206],
            "old": [8207, 8208],
            "retention": [8209, 8210],
        },
    }


def _payload(**over):
    base = {
        "arch": "fixed",
        "training_rng": 1,
        "iters": 50,
        "eps_per_iter": 8,
        "steps": 200,
        "notes": "bounded proposal",
    }
    base.update(over)
    return base


class _FakeConfig:
    model = "qwen2.5:3b"
    endpoint = "http://127.0.0.1:11434"


class _FakeClient:
    def __init__(self, responses):
        self.config = _FakeConfig()
        self.model_info = {"model": "qwen2.5:3b", "digest": "abc",
                           "ollama_version": "0.1"}
        self.usage = {"prompt_eval_count": 10, "eval_count": 5}
        self.responses = list(responses)
        self.calls = 0

    def check_model(self):
        return self.model_info

    def chat(self, messages):
        self.calls += 1
        return self.responses.pop(0), {"prompt_eval_count": 10, "eval_count": 5}


def test_validate_candidate_accepts_bounded_payload():
    out = lc.validate_candidate_payload(_payload())
    assert out["arch"] == "fixed"
    assert out["steps"] == 200


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"extra": 1}, "unexpected_fields"),
        ({"arch": "bogus"}, "invalid_arch"),
        ({"training_rng": 9}, "invalid_training_rng"),
        ({"training_rng": True}, "invalid_training_rng"),
        ({"iters": 0}, "invalid_iters"),
        ({"iters": 200}, "invalid_iters"),
        ({"eps_per_iter": 3}, "invalid_eps_per_iter"),
        ({"eps_per_iter": 10}, "invalid_eps_per_iter"),
        ({"steps": 5}, "invalid_steps"),
        ({"steps": 999}, "invalid_steps"),
    ],
)
def test_validate_candidate_rejects_bad_payloads(over, match):
    with pytest.raises(ValueError, match=match):
        lc.validate_candidate_payload(_payload(**over))


def test_validate_candidate_rejects_missing_and_bad_notes():
    payload = _payload()
    del payload["notes"]
    with pytest.raises(ValueError, match="missing_fields"):
        lc.validate_candidate_payload(payload)
    with pytest.raises(ValueError, match="invalid_notes"):
        lc.validate_candidate_payload(_payload(notes="x" * 301))
    with pytest.raises(ValueError, match="candidate_not_object"):
        lc.validate_candidate_payload([])


def test_custom_bounds_restrict_proposals_and_schema():
    bounds = lc.CandidateBounds(
        min_iters=1, max_iters=2,
        min_eps_per_iter=2, max_eps_per_iter=2,
        min_steps=20, max_steps=120)
    schema = bounds.json_schema()
    assert schema["properties"]["iters"]["maximum"] == 2
    assert schema["properties"]["steps"]["maximum"] == 120
    assert lc.validate_candidate_payload(
        _payload(iters=2, eps_per_iter=2, steps=120), bounds=bounds)["steps"] == 120
    with pytest.raises(ValueError, match="invalid_iters"):
        lc.validate_candidate_payload(_payload(iters=3), bounds=bounds)
    with pytest.raises(ValueError, match="invalid_steps"):
        lc.validate_candidate_payload(
            _payload(iters=2, eps_per_iter=2, steps=121), bounds=bounds)
    with pytest.raises(ValueError, match="range is invalid"):
        lc.CandidateBounds(min_steps=200, max_steps=20)
    # Odd episode counts are still rejected when the custom range allows them.
    odd_bounds = lc.CandidateBounds(
        min_iters=1, max_iters=60,
        min_eps_per_iter=2, max_eps_per_iter=8,
        min_steps=20, max_steps=200)
    with pytest.raises(ValueError, match="must_be_even"):
        lc.validate_candidate_payload(
            _payload(iters=50, eps_per_iter=3, steps=200), bounds=odd_bounds)


def test_generate_ollama_candidates_logs_valid_and_rejected(tmp_path):
    client = _FakeClient([
        json.dumps(_payload()),
        json.dumps(_payload()),  # duplicate of first
        json.dumps(_payload(arch="set", iters=75)),
    ])
    log_path = tmp_path / "llm_calls.jsonl"
    accepted, rejected = lc.generate_ollama_candidates(
        client, generation=_generation(), count=3, history=[], log_path=log_path)
    assert len(accepted) == 2
    assert len(rejected) == 1
    assert "duplicate_candidate" in rejected[0]["reason"]
    assert accepted[0]["llm"]["provider"] == "ollama"
    assert accepted[0]["params"]["steps"] == 200
    assert accepted[1]["params"]["arch"] == "set"
    lines = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert [line["valid"] for line in lines] == [True, False, True]
    assert lines[0]["messages"][0]["role"] == "system"
    assert lines[0]["model"] == "qwen2.5:3b"


def test_generate_ollama_candidates_fails_when_none_valid(tmp_path):
    client = _FakeClient([json.dumps({"arch": "fixed"})])
    with pytest.raises(RuntimeError, match="no_valid_llm_candidates"):
        lc.generate_ollama_candidates(
            client, generation=_generation(), count=1, history=[],
            log_path=tmp_path / "log.jsonl")


def test_prompt_changes_with_history_and_slot():
    gen = _generation()
    m1, h1 = lc.build_candidate_messages(gen, slot=0, count=2, history=[],
                                         existing=[])
    m2, h2 = lc.build_candidate_messages(
        gen, slot=1, count=2,
        history=[{"generation": 1, "status": "rejected"}], existing=[])
    assert h1 != h2
    assert m1[0] == m2[0]
    assert "rejected" in m2[1]["content"]


def test_prepare_explicit_candidates_uses_bounded_fields_and_driver_paths():
    gen = _generation()
    raw = [{
        "candidate_id": "g001-c000",
        "params": {"arch": "set", "training_rng": 2, "iters": 3,
                   "eps_per_iter": 4, "steps": 120},
        "llm": {"provider": "ollama"},
        "notes": "note",
        "out_dir": "/tmp/evil",
        "train_seeds": [1, 2, 3],
        "init_model_dir": "/tmp/evil-init",
    }]
    out = cl.prepare_explicit_candidates(
        raw, gen, "/tmp/root", init_model_dir="/tmp/prev")
    assert len(out) == 1
    cand = out[0]
    assert cand["out_dir"] == "/tmp/root/g001-c000"
    assert cand["eval_dir"] == "/tmp/root/g001-c000/eval"
    assert cand["init_model_dir"] == "/tmp/prev"
    assert cand["train_seeds"] == [8201, 8202, 8203, 8204]
    assert cand["arch"] == "set"
    assert cand["training_rng"] == 2
    assert cand["iters"] == 3 and cand["eps_per_iter"] == 4 and cand["steps"] == 120


def test_prepare_explicit_candidates_rejects_traversal_id():
    gen = _generation()
    with pytest.raises(ValueError, match="candidate_id"):
        cl.prepare_explicit_candidates(
            [{"candidate_id": "../bad", "arch": "fixed", "training_rng": 0}],
            gen, "/tmp/root")


def test_arch_cmd_fixed_horizon_with_candidate_budget(monkeypatch):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    gen = cl.build_generation("pool", 1, ("discovery", "finite"), _plan())
    cand = {
        "arch": "set", "training_rng": 3,
        "out_dir": "/tmp/out", "eval_dir": "/tmp/out/eval",
        "iters": 75, "eps_per_iter": 8, "steps": 120,
    }
    train = cl._arch_cmd("train", cand, gen, scorer="s.pkl", steps=200,
                         threads=2, iters=50, eps_per_iter=8, experiment_tag="t")
    # The shared horizon wins over any per-candidate steps value.
    assert train[train.index("--steps") + 1] == "200"
    assert train[train.index("--iters") + 1] == "75"
    assert train[train.index("--eps-per-iter") + 1] == "8"
    assert train[train.index("--seed") + 1] == "3"
    eval_cmd = cl._arch_cmd("eval", cand, gen, scorer="s.pkl", steps=200,
                            threads=2, iters=50, eps_per_iter=8,
                            experiment_tag="t")
    assert eval_cmd[eval_cmd.index("--steps") + 1] == "200"


def test_run_evolution_candidate_provider_sees_history(monkeypatch, tmp_path):
    monkeypatch.setattr(cl, "source_commit", lambda: "deadbeef")
    seen = []

    def provider(generation, init_model_dir, history):
        seen.append((generation["generation"], list(history), init_model_dir))
        n = generation["generation"]
        return [{
            "candidate_id": f"llm-g{n}-c000",
            "params": {"arch": "set", "training_rng": n - 1, "iters": 2,
                       "eps_per_iter": 4, "steps": 60},
            "llm": {"provider": "ollama", "model": "qwen2.5:3b"},
        }]

    def fake_eval(cand, generation, thresholds, **kw):
        return {
            "decision": "reject", "arch": cand["arch"],
            "training_rng": cand["training_rng"],
            "params": {"iters": cand["iters"],
                       "eps_per_iter": cand["eps_per_iter"],
                       "steps": cand["steps"]},
            "llm": cand.get("llm"),
            "new": {"mean": -1.0, "bootstrap_95": [-2.0, 0.0]},
            "old": {"mean": 0.0}, "retention": {"mean": 0.0},
            "actor_sha256": "h",
        }

    monkeypatch.setattr(cl, "evaluate_candidate", fake_eval)
    evo = cl.run_evolution(
        cycle_prefix="demo", pool_id="pool", generations=2, base_plan=_plan(),
        arch="fixed", training_rngs=(0,), thresholds=cl.GateThresholds(),
        scorer="s.pkl", steps=10, threads=1, iters=1, eps_per_iter=2,
        manifest_dir=tmp_path, candidate_provider=provider, dry_run=True)
    assert evo["status"] == "complete"
    assert seen[0][1] == []
    assert len(seen[1][1]) == 1
    assert seen[1][1][0]["generation"] == 1
    assert seen[1][1][0]["status"] == "rejected"
    assert seen[1][1][0]["candidates"][0]["llm"]["provider"] == "ollama"
    g1 = json.loads((tmp_path / "demo-g1" / "cycle_manifest.json").read_text())
    assert g1["candidates"][0]["candidate_id"] == "llm-g1-c000"
    assert g1["candidates"][0]["steps"] == 60
    assert g1["decisions"][0]["params"]["steps"] == 60

def test_check_model_accepts_model_field_and_show_fallback():
    class _Client(lc.OllamaCandidateClient):
        def __init__(self, responses):
            super().__init__(lc.OllamaCandidateConfig(model="qwen2.5:3b"))
            self.responses = list(responses)

        def _json(self, path, payload=None):
            return self.responses.pop(0)

    client = _Client([
        {"models": [{"model": "qwen2.5:3b", "digest": "abc"}]},
        {"version": "0.40.26"},
    ])
    info = client.check_model()
    assert info["digest"] == "abc"
    assert info["listed_in_tags"] is True

    fallback = _Client([
        {"models": []},
        {"modelfile": "FROM /x/blobs/sha256-5ee4f07cdb9b"},
        {"version": "0.40.26"},
    ])
    info = fallback.check_model()
    assert info["digest"] == "5ee4f07cdb9b"
    assert info["listed_in_tags"] is False
