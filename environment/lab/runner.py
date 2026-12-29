"""D7 seeded lab episode runner with JSONL episode/telemetry output.

The runner orders D6 modules deterministically from a seed, executes them with
an injectable transport, builds a log-derived Blue observation, asks a defender
for a decision, executes the decision through the D9 allow-listed actuator
layer when provided, and logs every step with separate wall-clock timings.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from red.attacks.modules import build_attacks
from red.attacks.runner import run_attacks
from red.attacks.spec import AttackContext, AttackSpec
from red.attacks.transport import UrllibTransport

from .telemetry import flow_records_from_outcomes, validate_record

SCHEMA_VERSION = "lab-episode-v1"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def seeded_attack_order(specs: Sequence[AttackSpec], seed: int) -> list[AttackSpec]:
    """Same seed + same module set => same attack order."""
    ordered = list(specs)
    random.Random(int(seed)).shuffle(ordered)
    return ordered


def _append_jsonl(path: str | Path | None, row: Mapping[str, Any]) -> None:
    if path is None:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def observation_from_outcomes(outcomes: Sequence[Mapping[str, Any]], *,
                              tick: int, paused: bool = False,
                              blocked_ips: Sequence[str] = (),
                              throttled_ips: Sequence[str] = (),
                              revoked_session_count: int = 0,
                              client_ip: str = "203.0.113.10") -> dict:
    """Build a log/HTTP-derived Blue observation for one lab step.

    Only observed request/response fields are used. If a transport error occurs
    the observation records failed requests, never a hidden success label.
    """
    statuses: list[int] = []
    paths: list[str] = []
    recent_logs = []
    for outcome in outcomes:
        requests = list(outcome.get("requests", []) or [])
        responses = list(outcome.get("responses", []) or [])
        for index, request in enumerate(requests):
            if isinstance(request, Mapping):
                method = str(request.get("method", "GET"))
                path = str(request.get("path", "/"))
                paths.append(path)
                status = None
                if index < len(responses) and isinstance(responses[index], Mapping):
                    if responses[index].get("status") is not None:
                        status = int(responses[index]["status"])
                        statuses.append(status)
                recent_logs.append({
                    "tick": tick,
                    "event_kind": "http_request",
                    "method": method,
                    "path": path,
                    "status": status,
                    "client_ip": client_ip,
                })
        if outcome.get("error"):
            statuses.append(502)
    status_2xx = sum(1 for s in statuses if 200 <= s < 300)
    status_4xx = sum(1 for s in statuses if 400 <= s < 500)
    status_5xx = sum(1 for s in statuses if 500 <= s < 600)
    client_ip = client_ip or "unknown"
    return {
        "schema_version": "lab-observations-v1",
        "tick": tick,
        "time_unit": "wall_clock",
        "service": {
            "web_server_up": not any(s >= 500 for s in statuses) if statuses else True,
            "api_available": not any(s == 404 for s in statuses),
            "database_available": True,
            "paused": bool(paused),
        },
        "defender": {
            "blocked_ips": sorted(blocked_ips),
            "throttled_ips": sorted(throttled_ips),
            "revoked_session_count": int(revoked_session_count),
        },
        "traffic": {
            "requests": len(paths),
            "status_2xx": status_2xx,
            "status_4xx": status_4xx,
            "status_5xx": status_5xx,
            "rate_limited": sum(1 for s in statuses if s == 429),
            "auth_failures": sum(1 for s in statuses if s == 401),
            "sql_keyword_requests": sum(
                1 for p in paths
                if any(tok in p.lower() for tok in ("'", "--", "%27", "%29%29--"))
            ),
            "xss_payload_requests": sum(
                1 for p in paths if "<script" in p.lower() or "%3cscript" in p.lower()
            ),
            "idor_path_requests": sum(
                1 for p in paths if "/api/users/" in p.lower()
            ),
            "last_client_ip": client_ip,
            "recent_statuses": statuses[-10:],
        },
        "log_summary": {
            "total_events": sum(len(o.get("responses", []) or []) for o in outcomes),
            "recent_event_count": len(recent_logs),
            "unique_paths": len(set(paths)),
        },
        "recent_logs": recent_logs[-20:],
    }


@dataclass
class LabEpisodeResult:
    episode_id: str
    seed: int
    order: list[str] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    reset: dict | None = None
    attacker_ip: str = "203.0.113.10"

    def summary(self) -> dict:
        executed = [s for s in self.steps if s["attack"]["skipped"] is False]
        success = [s for s in self.steps if s["attack"]["success"] is True]
        return {
            "schema_version": SCHEMA_VERSION,
            "episode_id": self.episode_id,
            "seed": self.seed,
            "order": list(self.order),
            "attacks": len(self.steps),
            "executed": len(executed),
            "skipped": len(self.steps) - len(executed),
            "successes": len(success),
            "successful_attacks": [s["attack"]["attack_id"] for s in success],
            "actions_proposed": [s["decision"].get("action") for s in self.steps],
            "actions_executed": sum(
                1 for s in self.steps if s.get("execution", {}).get("executed")),
            "total_wall_clock_ms": round(
                sum(s["timings"]["step_ms"] for s in self.steps), 3),
            "time_unit": "wall_clock",
        }


def _decide(defender, outcomes: list[dict], observation: dict) -> dict:
    if defender is None:
        return {"action": "monitor", "reason": "no defender configured",
                "confidence": 0.0}
    if hasattr(defender, "decide"):
        try:
            decision = defender.decide(outcomes, observation)
        except TypeError:
            decision = defender.decide(outcomes)
    elif callable(defender):
        try:
            decision = defender(outcomes, observation)
        except TypeError:
            decision = defender(outcomes)
    else:
        raise TypeError("defender must expose decide() or be callable")
    if isinstance(decision, str):
        decision = {"action": decision}
    if not isinstance(decision, Mapping):
        raise TypeError("defender decision must be a mapping or action string")
    result = dict(decision)
    result.setdefault("action", "monitor")
    return result


def run_lab_episode(
    specs: Sequence[AttackSpec], context: AttackContext, transport, *,
    episode_id: str,
    seed: int,
    defender=None,
    executor=None,
    approve: bool = False,
    reset_fn: Callable[[], Mapping[str, Any]] | None = None,
    clock: Callable[[], str] = utc_now_iso,
    log_path: str | Path | None = None,
    telemetry_log_path: str | Path | None = None,
    attack_log_path: str | Path | None = None,
    attacker_ip: str = "203.0.113.10",
    session_token: str | None = None,
) -> LabEpisodeResult:
    result = LabEpisodeResult(episode_id=episode_id, seed=int(seed),
                              attacker_ip=attacker_ip)
    if reset_fn is not None:
        result.reset = dict(reset_fn() or {})
    ordered = seeded_attack_order(specs, int(seed))
    result.order = [spec.attack_id for spec in ordered]
    outcome_history: list[dict] = []
    observation = observation_from_outcomes([], tick=0)
    for step, spec in enumerate(ordered, 1):
        step_started = time.perf_counter()
        attack_started = time.perf_counter()
        outcomes = run_attacks(
            [spec], context, transport, episode_id=episode_id, seed=int(seed),
            log_path=attack_log_path, clock=clock)
        attack_ms = round((time.perf_counter() - attack_started) * 1000.0, 3)
        outcome = outcomes[0]
        outcome_record = outcome.record(episode_id, int(seed))
        outcome_history.append(outcome_record)
        observation = observation_from_outcomes(
            outcome_history, tick=step,
            blocked_ips=[attacker_ip] if str(
                (result.steps[-1] if result.steps else {}).get(
                    "decision", {}).get("action", "")) == "block_ip" else [],
            client_ip=attacker_ip,
        )
        if session_token:
            observation["traffic"]["session_token_present"] = True

        decision_started = time.perf_counter()
        decision = _decide(defender, outcome_history, observation)
        # If the policy omitted a target, derive the only client IP available
        # from this lab transport context; never invent arbitrary hosts.
        if decision.get("action") == "block_ip" and not decision.get("target"):
            decision["target"] = attacker_ip
        if decision.get("action") == "throttle" and not decision.get("target"):
            decision["target"] = attacker_ip
        if decision.get("action") == "revoke_session" and not decision.get("target"):
            decision["target"] = session_token
        decision_ms = round((time.perf_counter() - decision_started) * 1000.0, 3)

        action_started = time.perf_counter()
        if executor is not None:
            execution = executor.execute(
                decision.get("action", "monitor"),
                target=decision.get("target"),
                params=decision.get("params") or {},
                approve=approve)
        else:
            execution = {"executed": False, "ok": False,
                         "reason": "no actuator executor configured",
                         "action": decision.get("action", "monitor")}
        action_ms = round((time.perf_counter() - action_started) * 1000.0, 3)
        step_ms = round((time.perf_counter() - step_started) * 1000.0, 3)
        row = {
            "schema_version": SCHEMA_VERSION,
            "episode_id": episode_id,
            "seed": int(seed),
            "step": step,
            "timestamp": clock(),
            "time_unit": "wall_clock",
            "attack": {
                k: outcome_record[k]
                for k in ("attack_id", "action", "timestamp", "success",
                          "skipped", "reason", "facts", "error",
                          "requests", "responses")
            },
            "observation": observation,
            "decision": {k: v for k, v in decision.items()
                         if k not in ("target",) or decision.get(k) is not None},
            "execution": execution,
            "timings": {
                "attack_ms": attack_ms,
                "decision_ms": decision_ms,
                "action_ms": action_ms,
                "step_ms": step_ms,
                "time_unit": "wall_clock",
            },
        }
        if decision.get("action") == "revoke_session":
            # Never write raw session tokens into the episode log.
            row["decision"]["target"] = "redacted"
        _append_jsonl(log_path, row)
        result.steps.append(row)
        if telemetry_log_path is not None:
            for record in flow_records_from_outcomes([outcome_record]):
                checked = validate_record(record)
                _append_jsonl(telemetry_log_path, checked)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:3000")
    parser.add_argument("--episode-id", default="lab-episode")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--discovered", nargs="*",
                        default=["application_discovered", "api_discovered"])
    parser.add_argument("--param", action="append", default=[])
    parser.add_argument("--log", default="runs/lab_episode.jsonl")
    parser.add_argument("--telemetry-log", default=None)
    parser.add_argument("--attack-log", default=None)
    parser.add_argument("--approve", action="store_true")
    parser.add_argument("--proxy-url", default=None,
                        help="enable D9 proxy actuators (e.g. http://127.0.0.1:8081)")
    parser.add_argument("--control-token", default=None)
    parser.add_argument("--container", default="cyberally-juice")
    parser.add_argument("--reset-lab", action="store_true",
                        help="run docker compose reset (down -v then up --build)")
    parser.add_argument("--attacker-ip", default="203.0.113.10")
    parser.add_argument("--session-token", default=None)
    parser.add_argument("--defender", default="rule",
                        help="'rule' or a catalog defender id (e.g. "
                             "bc_fact_attn1_20261002/0 for Athena via mapper)")
    parser.add_argument("--twin-model", default=None,
                        help="path to a twin-retrained npz policy artifact")
    args = parser.parse_args(argv)

    params: dict[str, str] = {}
    for item in args.param:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--param needs key=value, got {item!r}")
        params[key] = value
    context = AttackContext(
        base_url=args.base_url,
        discovered=frozenset(args.discovered),
        params=params,
    )

    from .actuators import ActionExecutor, AuditLog, ProxyControlClient
    from .policy import build_lab_defender

    proxy = ProxyControlClient(args.proxy_url, control_token=args.control_token) \
        if args.proxy_url else None
    executor = ActionExecutor(
        proxy=proxy, container=args.container,
        audit=AuditLog(Path(args.log).with_suffix(".actions.jsonl")),
        approve=args.approve)
    reset_fn = None
    if args.reset_lab:
        from .docker_lab import ComposeLab
        lab = ComposeLab(container=args.container)
        reset_fn = lab.reset_recreate
    if args.twin_model:
        from .twin_policy import TwinRetrainedDefender, load_model
        defender = TwinRetrainedDefender(load_model(args.twin_model))
    else:
        defender = build_lab_defender(args.defender, seed=args.seed)
    result = run_lab_episode(
        build_attacks(), context, UrllibTransport(),
        episode_id=args.episode_id, seed=args.seed,
        defender=defender,
        executor=executor, approve=args.approve, reset_fn=reset_fn,
        log_path=args.log, telemetry_log_path=args.telemetry_log,
        attack_log_path=args.attack_log,
        attacker_ip=args.attacker_ip,
        session_token=args.session_token,
    )
    print(json.dumps({"summary": result.summary(),
                      "reset": result.reset}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
