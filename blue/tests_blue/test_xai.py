import json

from blue.xai import XAI_VERSION, build_decision_explanation, build_episode_summary


def test_per_decision_explanation_is_factual_and_does_not_claim_verified_clearance():
    explanation = build_decision_explanation(
        step=3,
        agent="blue_agent_0",
        action="Analyse",
        target="restricted_zone_a_subnet_server_host_0",
        result="TRUE",
        policy="round_robin",
        evidence_before="UNKNOWN",
        evidence_after="CONFIRMED",
        pending_before=False,
        pending_after=False,
        last_action=None,
        last_result=None,
        submitted_legal=True,
        mask_size=4,
        zone_label="Restricted Zone A",
    )

    assert explanation["xai_version"] == XAI_VERSION
    assert explanation["kind"] == "per_decision"
    assert explanation["completed"] is True
    assert explanation["failed"] is False
    assert explanation["result_status"] == "completed"
    assert explanation["evidence_before"] == "UNKNOWN"
    assert explanation["evidence_after"] == "CONFIRMED"
    assert explanation["submitted_legal"] is True
    assert explanation["verified"] == "not_separately_recorded"
    assert explanation["outcome_separation"]["completed"] is True
    assert explanation["outcome_separation"]["verified_clearance"] == "not_separately_recorded"
    assert explanation["outcome_separation"]["privileged_evaluation_only"] is False
    assert explanation["privileged_evaluation_only"] is False
    assert explanation["policy_rationale"] is None
    assert "Analyse was returned by round_robin" in explanation["why"]
    assert "Blue-visible evidence was UNKNOWN" in explanation["why"]
    assert "No policy-internal score, cause, or preference was recorded" in explanation["why"]
    assert "not prove verified clearance" in explanation["why"]
    serialized = json.dumps(explanation)
    assert "red_occupied_hosts" not in serialized
    assert "red_root_hosts" not in serialized


def test_per_decision_failed_action_and_no_target_sleep_are_honest():
    failed = build_decision_explanation(
        step=4,
        agent="blue_agent_1",
        action="Remove",
        target="operational_zone_a_subnet_server_host_1",
        result="FALSE",
        policy="learned",
        evidence_before="CONFIRMED",
        evidence_after="CONFIRMED",
        pending_before=False,
        pending_after=False,
        last_action="Analyse",
        last_result="TRUE",
        submitted_legal=True,
        mask_size=8,
    )
    sleep = build_decision_explanation(
        step=5,
        agent="blue_agent_2",
        action="Sleep",
        target=None,
        result=None,
        policy="sleep",
        evidence_before=None,
        evidence_after=None,
        pending_before=True,
        pending_after=False,
    )

    assert failed["failed"] is True
    assert failed["completed"] is False
    assert failed["last_action"] == "Analyse"
    assert failed["last_result"] == "TRUE"
    assert sleep["target"] is None
    assert sleep["completed"] is False
    assert sleep["failed"] is False
    assert sleep["result_status"] == "not_recorded"
    assert sleep["pending_before"] is True
    assert "No host was targeted" in sleep["why"]


def test_per_episode_summary_counts_only_recorded_facts_and_separates_evaluation():
    source = [
        {"step": 1, "agent": "blue_agent_0", "action": "Analyse", "target": "h1", "result": "TRUE", "reward": -1},
        {"step": 2, "agent": "blue_agent_0", "action": "Remove", "target": "h1", "result": "TRUE", "reward": -1},
        {"step": 3, "agent": "blue_agent_0", "action": "Analyse", "target": "h1", "result": "TRUE", "reward": -1},
        {"step": 4, "agent": "blue_agent_1", "action": "Sleep", "target": None, "result": "TRUE", "reward": -1},
        {"step": 5, "agent": "blue_agent_1", "action": "Monitor", "target": None, "result": "TRUE", "reward": -1},
        {"step": 6, "agent": "blue_agent_2", "action": "Restore", "target": "h2", "result": "FALSE", "reward": -1},
    ]
    state = {
        "status": "complete",
        "blue_policy": "round_robin",
        "red_agent": "discovery",
        "seed": 7629,
        "tick": 6,
        "horizon": 400,
        "scenario": "CAGE4 Enterprise",
        "simulator": "CybORG CAGE4",
        "native_team_reward_cumulative": -6.0,
        "reward_history": [
            {"tick": i, "reward": -1.0, "cumulative": -float(i)} for i in range(1, 7)
        ],
        "blue_trace": source,
        "events": [],
        "hosts": [
            {"name": "h1", "evidence": "VERIFY", "pending": False, "last_action": "Analyse", "last_result": "TRUE", "last_analysis": 3, "last_remediation": 2},
            {"name": "h2", "evidence": "CONFIRMED", "pending": True, "last_action": None, "last_result": None},
            {"name": "h3", "evidence": "CLEAN", "pending": False, "last_action": None, "last_result": None},
        ],
        "evaluation_only": {"red_occupied_hosts": 4, "red_root_hosts": 1},
    }

    summary = build_episode_summary(state)

    assert summary["xai_version"] == XAI_VERSION
    assert summary["kind"] == "per_episode"
    assert summary["counts_per_action"] == {
        "Sleep": 1,
        "Monitor": 1,
        "Analyse": 2,
        "Remove": 1,
        "Restore": 1,
    }
    assert summary["completed"] == 3
    assert summary["failed"] == 1
    assert summary["investigated_hosts"] == ["h1"]
    assert summary["remove_hosts"] == ["h1"]
    assert summary["restore_hosts"] == ["h2"]
    assert summary["remediated_hosts"] == ["h1", "h2"]
    assert summary["remediated_hosts_completed"] == ["h1"]
    assert summary["failed_hosts"] == ["h2"]
    assert summary["currently_verify"] == 1
    assert summary["currently_verify_hosts"] == ["h1"]
    assert summary["currently_confirmed"] == 1
    assert summary["currently_confirmed_hosts"] == ["h2"]
    assert summary["currently_clean"] == 1
    assert summary["pending_hosts"] == ["h2"]
    assert summary["open_hosts"] == ["h1", "h2"]
    assert summary["what_was_suspected"]
    assert summary["what_was_investigated"] == ["h1"]
    assert summary["what_was_remediated"] == ["h1", "h2"]
    assert summary["what_was_verified"]["verified_clearance"] == "not_separately_recorded"
    assert summary["what_was_verified"]["post_remediation_analyse_recorded"] == ["h1"]
    assert summary["reward"]["native_team_reward_cumulative"] == -6.0
    assert len(summary["reward"]["reward_history"]) == 6
    assert summary["reward"]["component_breakdown"] == "not_recorded"
    assert summary["reward_contributors"]["invented_contributors"] is False
    assert summary["evaluation_only"]["red_occupied_hosts"] == 4
    assert summary["evaluation_only"]["scope"] == "evaluation_only_not_xai_policy_input"
    assert summary["provenance"]["privileged_truth_used_for_policy"] is False
    assert "no reward-component breakdown recorded" in summary["narrative"]
    assert "not proof of verified clearance" in summary["narrative"]


def test_idle_episode_summary_has_no_invented_results():
    summary = build_episode_summary({"status": "idle", "events": []})

    assert summary["status"] == "idle"
    assert summary["narrative"] == "No episode launched. No recorded actions or results to explain."
    assert summary["confidence"] == "factual_recorded_only"
