import json

import numpy as np

from environment.lab.twin_policy import (ACTIONS, FEATURE_VERSION,
                                         TwinRetrainedDefender,
                                         collect_twin_demos, evaluate_twin,
                                         fit_softmax, load_model, main,
                                         predict_action, save_model,
                                         teacher_action, twin_features)


def test_twin_demo_collection_uses_only_observable_labels():
    xs, labels = collect_twin_demos(seeds=(8501,), include_unhealthy=True)
    assert xs.ndim == 2
    assert xs.shape[1] == len(twin_features({
        "schema_version": "owasp-twin-obs-v1", "tick": 0,
        "time_unit": "sim_tick",
        "service": {"web_server_up": True, "api_available": True,
                    "database_available": True, "paused": False},
        "defender": {"blocked_ips": [], "throttled_ips": [],
                     "revoked_session_count": 0},
        "traffic": {},
        "log_summary": {"total_events": 0, "recent_event_count": 0,
                        "unique_paths": 0},
        "recent_logs": [],
    }))
    assert set(labels) <= set(ACTIONS)
    assert {"monitor", "detect", "block_ip", "restart"} <= set(labels)
    assert teacher_action({
        "service": {"paused": False},
        "traffic": {"sql_keyword_requests": 1},
        "defender": {"blocked_ips": []},
    }) == "block_ip"


def test_fit_predict_save_load_and_defender_interface(tmp_path):
    xs, labels = collect_twin_demos(seeds=(8501, 8502),
                                    include_unhealthy=True)
    model = fit_softmax(xs, labels, epochs=400)
    assert model["feature_version"] == FEATURE_VERSION
    assert np.all(np.isfinite(model["weights"]))
    again = fit_softmax(xs, labels, epochs=400)
    assert np.allclose(model["weights"], again["weights"])
    predictions = [predict_action(model, {"schema_version": "owasp-twin-obs-v1",
                                          "tick": 0, "time_unit": "sim_tick",
                                          "service": {"web_server_up": True,
                                                      "api_available": True,
                                                      "database_available": True,
                                                      "paused": False},
                                          "defender": {"blocked_ips": [],
                                                       "throttled_ips": [],
                                                       "revoked_session_count": 0},
                                          "traffic": {},
                                          "log_summary": {"total_events": 0,
                                                          "recent_event_count": 0,
                                                          "unique_paths": 0},
                                          "recent_logs": []})]
    assert predictions == ["monitor"]

    path = tmp_path / "twin_policy.npz"
    save_model(path, model)
    loaded = load_model(path)
    assert loaded["actions"] == list(ACTIONS)
    defender = TwinRetrainedDefender(loaded)
    obs = {
        "schema_version": "owasp-twin-obs-v1", "tick": 0,
        "time_unit": "sim_tick",
        "service": {"web_server_up": True, "api_available": True,
                    "database_available": True, "paused": False},
        "defender": {"blocked_ips": [], "throttled_ips": [],
                     "revoked_session_count": 0},
        "traffic": {},
        "log_summary": {"total_events": 0, "recent_event_count": 0,
                        "unique_paths": 0},
        "recent_logs": [],
    }
    decision = defender.decide([], obs)
    assert decision["action"] in ACTIONS
    assert 0.0 <= decision["confidence"] <= 1.0


def test_twin_evaluation_and_cli_artifact_manifest(tmp_path, capsys):
    xs, labels = collect_twin_demos(seeds=(8501,), include_unhealthy=True)
    model = fit_softmax(xs, labels, epochs=200)
    report = evaluate_twin(model, seeds=(8511,))
    assert report["schema_version"] == "twin-policy-eval-v1"
    assert report["episodes"][0]["steps"] == 6

    out = tmp_path / "twin.npz"
    assert main(["--train-seeds", "8501", "--eval-seeds", "8511",
                 "--include-unhealthy", "--epochs", "200",
                 "--out", str(out)]) == 0
    assert out.exists()
    manifest = json.loads(out.with_suffix(".manifest.json").read_text())
    assert manifest["feature_version"] == FEATURE_VERSION
    assert manifest["train_samples"] > 0
    assert "twin-trained attempt" in manifest["note"]
    assert load_model(out)["feature_version"] == FEATURE_VERSION
