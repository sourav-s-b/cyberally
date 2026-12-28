from __future__ import annotations

from collections import Counter
from typing import Any


XAI_VERSION = "cyberally-xai-v1"

ACTIONS = ("Sleep", "Monitor", "Analyse", "Remove", "Restore")
HOST_ACTIONS = ("Analyse", "Remove", "Restore")
REMEDIATION_ACTIONS = ("Remove", "Restore")

XAI_LIMITATIONS = [
    "Factual explanation only; generated from recorded Blue-visible and result fields.",
    "No policy-internal score or rationale is shown unless explicitly recorded.",
    "No verified-clearance claim is made unless separately recorded.",
    "No privileged evaluation truth is used for policy input or explanation evidence.",
    "A completed action is not proof of verified remediation, compromise removal, or safety.",
    "No confidence probability, feature attribution, counterfactual, MITRE mapping, or LLM inference is invented.",
]


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text or None


def result_status(value: Any) -> str:
    raw = str(value or "").lower()
    if raw in ("true", "success", "successful", "completed"):
        return "completed"
    if raw in ("false", "failed", "failure"):
        return "failed"
    if raw in ("pending", "in_progress", "in progress"):
        return "pending"
    if raw == "issued":
        return "issued"
    if raw:
        return "recorded"
    return "not_recorded"


def _result_label(status: str) -> str:
    return {
        "completed": "completed",
        "failed": "failed",
        "pending": "pending",
        "issued": "issued",
        "recorded": "recorded",
        "not_recorded": "no result recorded",
    }.get(status, status)


def _evidence(value: Any) -> str:
    return str(value or "UNKNOWN").upper()


def _host_evidence(host: dict) -> str:
    return _evidence(host.get("evidence") or host.get("blue_evidence"))


def _event_id(step: int, agent: str | None, action: str | None, target: str | None) -> str:
    safe_agent = agent or "unknown-agent"
    safe_action = action or "Unknown"
    safe_target = target or "no-target"
    return f"cage4-step-{step}-{safe_agent}-{safe_action}-{safe_target}"


def _event_result(event: dict) -> Any:
    if event.get("action") in ("Sleep", "Monitor"):
        return None
    return event.get("result")


def build_decision_explanation(
    *,
    step: int,
    agent: str | None,
    action: str | None,
    target: str | None,
    result: Any,
    policy: str | None,
    evidence_before: Any = None,
    evidence_after: Any = None,
    pending_before: Any = None,
    pending_after: Any = None,
    last_action: Any = None,
    last_result: Any = None,
    submitted_legal: bool | None = None,
    mask_size: int | None = None,
    mechanism: str | None = None,
    policy_rationale: str | None = None,
    zone_label: str | None = None,
    result_verified: bool | None = None,
    verified_clearance: bool | None = None,
) -> dict:
    action = action or "Sleep"
    result_state = result_status(result)
    evidence_was = _evidence(evidence_before) if target else None
    evidence_now = (_evidence(evidence_after or evidence_before) if target else None)
    pending_was = bool(pending_before)
    pending_now = bool(pending_after)
    policy_name = policy or "active Blue policy"
    target_text = target or "no host target"
    zone_text = f" in {zone_label}" if zone_label else ""
    legal_text = (
        "submitted action was legal according to the pre-step mask"
        if submitted_legal is True
        else "submitted action legality is not recorded"
        if submitted_legal is None
        else "submitted action was not legal according to the pre-step mask"
    )
    pending_text = "agent was pending before selection" if pending_was else "agent was not pending before selection"
    if target:
        last_text = (
            f"previous action on target was {last_action} with result {last_result}"
            if last_action
            else "no previous action on target was recorded"
        )
        evidence_text = f"Blue-visible evidence was {evidence_was}"
    else:
        last_text = "no host target was selected"
        evidence_text = "no host evidence applies"
    result_text = _result_label(result_state)

    why = (
        f"{action} was returned by {policy_name} for {target_text}{zone_text}; "
        f"at selection {evidence_text}; {pending_text}; "
        f"{last_text}; {legal_text}; {result_text}."
    )
    if policy_rationale:
        why += f" Policy-provided rationale: {policy_rationale}"
    else:
        why += " No policy-internal score, cause, or preference was recorded."
    if action in HOST_ACTIONS and result_state == "completed":
        why += " Completed action output does not prove verified clearance or that a host is safe."
    if action in ("Sleep", "Monitor") and not target:
        why += " No host was targeted."

    triggering_facts = {
        "agent": agent,
        "action": action,
        "target": target,
        "policy": policy_name,
        "evidence_before": evidence_was if target else None,
        "evidence_after": evidence_now if target else None,
        "pending_before": pending_was,
        "pending_after": pending_now,
        "last_action": last_action,
        "last_result": last_result,
        "submitted_legal": submitted_legal,
        "mask_size": mask_size,
        "result": result,
        "result_status": result_state,
        "zone_label": zone_label,
    }

    event_id = _event_id(step, agent, action, target)
    evidence_links = [
        f"event:{event_id}",
        f"trace:step-{step}-{agent or 'unknown-agent'}",
    ]
    if target:
        evidence_links.extend([
            f"host:{target}",
            f"evidence:{target}:{evidence_was}->{evidence_now}",
        ])
    if last_action or last_result:
        evidence_links.append(f"prior-result:{target or 'no-target'}:{last_action}:{last_result}")

    verified_status = "not_separately_recorded"
    if result_verified is True or verified_clearance is True:
        verified_status = "recorded_verified"
    elif result_verified is False or verified_clearance is False:
        verified_status = "recorded_not_verified"

    return {
        "xai_version": XAI_VERSION,
        "kind": "per_decision",
        "event_id": event_id,
        "step": step,
        "agent": agent,
        "action": action,
        "target": target,
        "host": target,
        "policy": policy_name,
        "mechanism": mechanism or policy_name,
        "policy_rationale": policy_rationale,
        "why": why,
        "reason": why,
        "triggering_facts": triggering_facts,
        "result": result,
        "result_status": result_state,
        "completed": result_state == "completed",
        "failed": result_state == "failed",
        "issued": result_state == "issued",
        "pending": result_state == "pending" or pending_now,
        "evidence_before": evidence_was if target else None,
        "evidence_after": evidence_now if target else None,
        "pending_before": pending_was,
        "pending_after": pending_now,
        "last_action": last_action,
        "last_result": last_result,
        "submitted_legal": submitted_legal,
        "mask_size": mask_size,
        "outcome_separation": {
            "requested": action + (f" on {target}" if target else ""),
            "completed": result_state == "completed",
            "failed": result_state == "failed",
            "blue_observed_verified": verified_status,
            "verified_clearance": verified_status if verified_clearance is not None or result_verified is not None else "not_separately_recorded",
            "privileged_evaluation_only": False,
        },
        "verified": verified_status,
        "privileged_evaluation_only": False,
        "evidence_links": evidence_links,
        "confidence": "factual_recorded_only",
        "limitations": XAI_LIMITATIONS,
    }


def _host_map(state: dict) -> dict[str, dict]:
    return {host.get("name"): host for host in state.get("hosts", []) if host.get("name")}


def _tracker_counts(hosts: list[dict]) -> dict[str, int]:
    counts = Counter(_host_evidence(host) for host in hosts)
    return {
        "currently_confirmed": counts.get("CONFIRMED", 0),
        "currently_suspicious": counts.get("SUSPICIOUS", 0),
        "currently_verify": counts.get("VERIFY", 0),
        "currently_unknown": counts.get("UNKNOWN", 0),
        "currently_clean": counts.get("CLEAN", 0),
    }


def _episode_id(state: dict) -> str:
    return f"cage4-seed{state.get('seed', 'unknown')}"


def build_episode_summary(state: dict) -> dict:
    if not state or not state.get("status") or state.get("status") == "idle" and not state.get("events"):
        return {
            "xai_version": XAI_VERSION,
            "kind": "per_episode",
            "episode_id": _episode_id(state or {}),
            "status": "idle",
            "narrative": "No episode launched. No recorded actions or results to explain.",
            "limitations": XAI_LIMITATIONS,
            "confidence": "factual_recorded_only",
        }

    events = list(state.get("events") or [])
    trace = list(state.get("blue_trace") or [])
    source = trace if trace else [event for event in events if event.get("type") == "defense"]
    action_counts = Counter(event.get("action") or "Unknown" for event in source)
    for action in ACTIONS:
        action_counts.setdefault(action, 0)
    result_counts = Counter(result_status(_event_result(event)) for event in source)
    completed = result_counts.get("completed", 0)
    failed = result_counts.get("failed", 0)
    issued = result_counts.get("issued", 0)
    pending = result_counts.get("pending", 0) + sum(1 for event in source if event.get("pending"))
    step = int(state.get("tick") or 0)
    rewards = list(state.get("reward_history") or [])
    reward_events = [event for event in events if event.get("type") == "defense" and event.get("reward") is not None]
    per_step_rewards = [
        {"tick": item.get("tick"), "reward": item.get("reward"), "cumulative": item.get("cumulative")}
        for item in rewards
    ]
    cumulative_reward = state.get("native_team_reward_cumulative", 0.0)
    try:
        cumulative_reward = round(float(cumulative_reward or 0.0), 3)
    except (TypeError, ValueError):
        cumulative_reward = cumulative_reward

    def targets(action: str, only_completed: bool = False) -> list[str]:
        found = {
            event.get("target") or event.get("host")
            for event in source
            if event.get("action") == action
            and (event.get("target") or event.get("host"))
            and (not only_completed or result_status(_event_result(event)) == "completed")
        }
        return sorted(str(item) for item in found if item)

    investigated = targets("Analyse")
    remove_hosts = targets("Remove")
    restore_hosts = targets("Restore")
    remediated = sorted(set(remove_hosts + restore_hosts))
    failed_hosts = sorted({
        str(event.get("target") or event.get("host"))
        for event in source
        if result_status(_event_result(event)) == "failed"
        and (event.get("target") or event.get("host"))
    })
    hosts = list(state.get("hosts") or [])
    tracker_counts = _tracker_counts(hosts)
    pending_hosts = sorted(str(host.get("name")) for host in hosts if host.get("pending") and host.get("name"))
    open_hosts = sorted(
        str(host.get("name"))
        for host in hosts
        if host.get("name") and (
            host.get("pending")
            or _host_evidence(host) in ("CONFIRMED", "SUSPICIOUS", "VERIFY")
        )
    )
    currently_confirmed = sorted(str(host.get("name")) for host in hosts if host.get("name") and _host_evidence(host) == "CONFIRMED")
    currently_suspicious = sorted(str(host.get("name")) for host in hosts if host.get("name") and _host_evidence(host) == "SUSPICIOUS")
    currently_verify = sorted(str(host.get("name")) for host in hosts if host.get("name") and _host_evidence(host) == "VERIFY")

    post_remediation_analyse = sorted(
        {
            str(host.get("name"))
            for host in hosts
            if host.get("name")
            and host.get("last_action") == "Analyse"
            and str(host.get("last_result")).upper() == "TRUE"
            and host.get("last_analysis") is not None
            and host.get("last_remediation") is not None
            and host.get("last_analysis") > host.get("last_remediation")
        }
    )
    evaluation_only = dict(state.get("evaluation_only") or {})
    evaluation_only["note"] = evaluation_only.get(
        "note",
        "Privileged simulator truth for evaluation; never used by the Blue policy.",
    )
    evaluation_only["scope"] = "evaluation_only_not_xai_policy_input"

    suspected = sorted(set(currently_confirmed + currently_suspicious))
    narrative = (
        f"Step {step}/{state.get('horizon', 0)} in {state.get('status', 'unknown')} episode; "
        f"policy {state.get('blue_policy') or 'no policy'}; Red {state.get('red_agent') or 'unknown'}. "
        f"Recorded {len(source)} Blue decisions: "
        f"Analyse={action_counts.get('Analyse', 0)}, Remove={action_counts.get('Remove', 0)}, "
        f"Restore={action_counts.get('Restore', 0)}, Sleep={action_counts.get('Sleep', 0)}, "
        f"Monitor={action_counts.get('Monitor', 0)}; completed={completed}; failed={failed}; "
        f"issued={issued}; pending={pending}. "
        f"Investigated hosts={len(investigated)}; Remove hosts={len(remove_hosts)}; "
        f"Restore hosts={len(restore_hosts)}; failed-target hosts={len(failed_hosts)}. "
        f"Currently CONFIRMED={len(currently_confirmed)}; SUSPICIOUS={len(currently_suspicious)}; "
        f"VERIFY-pending={len(currently_verify)}; pending-action hosts={len(pending_hosts)}; "
        f"open hosts={len(open_hosts)}. "
        f"Native team reward total={cumulative_reward}; per-step reward history entries={len(rewards)}; "
        "no reward-component breakdown recorded. "
        "Completed actions are not proof of verified clearance or safety; "
        "post-remediation Analyse is recorded separately from verified clearance. "
        "No policy-internal rationale, attribution, hallucination, or privileged detail is added."
    )

    return {
        "xai_version": XAI_VERSION,
        "kind": "per_episode",
        "episode_id": _episode_id(state),
        "policy": state.get("blue_policy"),
        "red_agent": state.get("red_agent"),
        "seed": state.get("seed"),
        "step": step,
        "tick": step,
        "horizon": state.get("horizon"),
        "status": state.get("status"),
        "narrative": narrative,
        "summary": narrative,
        "counts_per_action": {action: action_counts.get(action, 0) for action in ACTIONS},
        "result_counts": dict(result_counts),
        "completed": completed,
        "failed": failed,
        "issued": issued,
        "pending": pending,
        "investigated_hosts": investigated,
        "remove_hosts": remove_hosts,
        "restore_hosts": restore_hosts,
        "remediated_hosts": remediated,
        "remediated_hosts_completed": sorted(set(targets("Remove", True) + targets("Restore", True))),
        "failed_hosts": failed_hosts,
        **tracker_counts,
        "currently_confirmed_hosts": currently_confirmed,
        "currently_suspicious_hosts": currently_suspicious,
        "currently_verify_hosts": currently_verify,
        "post_remediation_analyse_hosts": post_remediation_analyse,
        "pending_hosts": pending_hosts,
        "open": open_hosts,
        "open_hosts": open_hosts,
        "what_was_suspected": suspected,
        "what_was_investigated": investigated,
        "what_was_remediated": remediated,
        "what_was_verified": {
            "completed_remediation": sorted(set(targets("Remove", True) + targets("Restore", True))),
            "post_remediation_analyse_recorded": post_remediation_analyse,
            "verified_clearance": "not_separately_recorded",
            "privileged_evaluation_only_actual_change": "evaluation_only_not_policy_input",
        },
        "what_remains": {
            "pending_hosts": pending_hosts,
            "currently_confirmed": currently_confirmed,
            "currently_suspicious": currently_suspicious,
            "currently_verify": currently_verify,
            "failed_hosts": failed_hosts,
            "not_proven": "No invented claim; verified clearance, real-world safety, and privileged truth remain separate.",
        },
        "residual_risk": {
            "open_hosts": open_hosts,
            "failed_hosts": failed_hosts,
            "pending_hosts": pending_hosts,
            "currently_confirmed": currently_confirmed,
            "currently_suspicious": currently_suspicious,
            "currently_verify": currently_verify,
            "remaining_unknown": tracker_counts["currently_unknown"],
            "statement": "Residual risk is based on recorded Blue evidence + pending + failed + incomplete verification; no privileged inference or safety proof.",
        },
        "reward": {
            "native_team_reward_cumulative": cumulative_reward,
            "reward_history": per_step_rewards,
            "reward_events_recorded": len(reward_events),
            "component_breakdown": "not_recorded",
        },
        "reward_contributors": {
            "native_team_reward": "recorded total + per-step rewards; no component breakdown recorded",
            "action_counts_observed": dict(action_counts),
            "failed_actions": failed,
            "invented_contributors": False,
        },
        "evaluation_only": evaluation_only,
        "provenance": {
            "source": ["events", "blue_trace", "reward_history", "hosts", "evaluation_only"],
            "scenario": state.get("scenario"),
            "simulator": state.get("simulator"),
            "policy": state.get("blue_policy"),
            "red_agent": state.get("red_agent"),
            "seed": state.get("seed"),
            "privileged_truth_used_for_policy": False,
            "generated_by": XAI_VERSION,
        },
        "evidence_links": ["events", "blue_trace", "reward_history", "hosts", "evaluation_only"],
        "confidence": "factual_recorded_only",
        "limitations": XAI_LIMITATIONS,
    }
