import json

from red.attacks import planner as attack_planner


class FakeOllamaClient:
    requests = 0

    def __init__(self, config):
        self.config = config
        self.requests = 0

    def complete(self, messages, schema=None):
        self.requests += 1
        return json.dumps({"attack_id": None, "parameters": {}})


def test_s2_cli_wires_planner_without_network(tmp_path, monkeypatch, capsys):
    import red.llm_agent as llm_agent

    monkeypatch.setattr(llm_agent, "OllamaClient", FakeOllamaClient)
    trace = tmp_path / "trace.jsonl"
    code = attack_planner.main([
        "--model", "fake-local-model",
        "--episode-id", "s2-fixture",
        "--seed", "8701",
        "--trace-log", str(trace),
    ])
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["episode_id"] == "s2-fixture"
    assert summary["executed"] == 0
    assert summary["invalid_proposals"] == 0
    assert summary["stopped_reason"] == "done"
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    assert rows[0]["status"] == "done"
    assert rows[0]["planner_requests"] == 1
