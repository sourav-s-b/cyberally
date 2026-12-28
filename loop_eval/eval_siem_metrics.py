"""SIEM Audit Trail and Security Metrics Evaluator — Eval role only.

Runs one or more Blue policy episodes and produces:
  - A structured NDJSON audit trail (one event per line, SIEM-ingestible).
  - A metrics summary: MTTD, MTTC, response time, containment, service impact.

SOC events use Blue-visible observations and action outcomes. Separate
evaluation metrics sample privileged truth after each step.

Usage:
    python eval_siem_metrics.py --policy round-robin --seeds 10 20 30 \
        --steps 200 --output results/siem_run_001
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Blue folder is sibling of loop_eval
_ROOT = Path(__file__).resolve().parents[1]
_BLUE = _ROOT / "blue"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from blue.core.telemetry import TELEMETRY_VERSION

# Simulator imports are deferred so unit tests of schema/risk logic
# can import this module without requiring CybORG/pygame.
_sim_loaded = False
wrapper = None
MaskedRandomBaseline = RoundRobinBaseline = SleepBaseline = None
StalestFirstBaseline = SuspicionSweepBaseline = None
count_compromised = decode_index = None


def _import_sim():
    global wrapper, MaskedRandomBaseline, RoundRobinBaseline, SleepBaseline
    global StalestFirstBaseline, SuspicionSweepBaseline, count_compromised
    global decode_index, _sim_loaded
    if _sim_loaded:
        return
    from blue.core import wrapper as _w
    from blue.core.baselines import (
        MaskedRandomBaseline as _MR,
        RoundRobinBaseline as _RR,
        SleepBaseline as _SL,
        StalestFirstBaseline as _SF,
        SuspicionSweepBaseline as _SS,
        count_compromised as _cc,
        decode_index as _di,
    )
    wrapper = _w
    MaskedRandomBaseline = _MR
    RoundRobinBaseline = _RR
    SleepBaseline = _SL
    StalestFirstBaseline = _SF
    SuspicionSweepBaseline = _SS
    count_compromised = _cc
    decode_index = _di
    _sim_loaded = True


EVAL_VERSION = "siem-eval-v2"

# Policy registry built lazily so class references resolve after _import_sim()
def _get_policies():
    _import_sim()
    return {
        "sleep": SleepBaseline,
        "masked-random": MaskedRandomBaseline,
        "round-robin": RoundRobinBaseline,
        "stalest-first": StalestFirstBaseline,
        "suspicion-sweep": SuspicionSweepBaseline,
    }

# Keep POLICIES as a module attr for CLI/tests that check membership without sim
POLICIES = frozenset(["sleep", "masked-random", "round-robin",
                      "stalest-first", "suspicion-sweep"])


# ---------------------------------------------------------------------------
# Audit event schema
# ---------------------------------------------------------------------------

@dataclass
class AuditEvent:
    """One structured SIEM audit event. All fields are Blue-visible or derived
    from Blue action logs; no privileged Red state leaks here."""

    episode_id: str
    seed: int
    tick: int
    agent: str
    action: str
    host: str | None
    reward: float
    # Derived SIEM fields (Blue-visible tracker state)
    host_belief: str | None   # CONFIRMED / VERIFY / CLEAN / None
    alert: bool               # True when this action is a remediation response
    alert_type: str | None    # "Remove" / "Restore" / "Analyse-CONFIRMED"
    correlation_id: str | None  # links Analyse alert -> Remove/Restore for same host

    def to_ndjson(self) -> str:
        d = asdict(self)
        d["event_type"] = "blue_action"
        d["telemetry_version"] = TELEMETRY_VERSION
        d["eval_version"] = EVAL_VERSION
        return json.dumps(d, allow_nan=False)


# ---------------------------------------------------------------------------
# Episode runner with audit trail
# ---------------------------------------------------------------------------

@dataclass
class EpisodeMetrics:
    seed: int
    policy: str
    steps_run: int
    cumulative_return: float

    # SIEM KPIs — all in simulator ticks (one tick = one joint step)
    first_alert_tick: int | None       # first Blue-observable detection tick
    mttd_ticks: float | None           # mean ticks from host first seen CONFIRMED → first Remove/Restore
    mttc_ticks: float | None           # mean ticks from first Remove/Restore → host state CLEAN (verify pass)
    mean_response_ticks: float | None  # mean ticks Analyse → Remove/Restore on same host
    total_remediations: int
    total_restores: int
    total_analyses: int
    total_alerts: int                  # Blue-observable detection transitions
    # Service impact (proxy)
    compromised_at_200: int | None     # privileged eval label at step 200
    compromised_final: int             # privileged eval label at episode end
    root_compromised_final: int
    service_availability_pct: float    # (steps_run - ticks_any_host_compromised) / steps_run * 100
    soc_metrics: dict = field(default_factory=dict)
    audit_events: list[dict] = field(default_factory=list)
    soc_events: list[dict] = field(default_factory=list)


def _run_siem_episode(
    policy_factory,
    policy_name: str,
    seed: int,
    steps: int,
    red_agent: str = "discovery",
) -> EpisodeMetrics:
    """Run one episode and collect full SIEM audit trail + metrics."""
    env = wrapper.CC4MARLEnv(seed=seed, steps=steps, red_agent=red_agent)
    env.reset(seed=seed)
    policy = policy_factory()
    policy.reset()

    from loop_eval.soc import Collector, correlate
    from loop_eval.soc_metrics import Evaluation, average
    from datetime import datetime, timezone
    from time import perf_counter

    collector = Collector()
    evaluation = Evaluation()
    hosts = set().union(*env.hostnames.values())
    events = list(collector.observations(env, wrapper.BLUE_AGENTS,
                                         datetime.now(timezone.utc).isoformat()))
    audit_events = []
    evaluation.observe(0, hosts, env._compromised_set(), [])
    cumulative_return = 0.0
    ticks_any_compromised = 0
    compromised_at_200 = None
    started = perf_counter()
    try:
        for _ in range(steps):
            actions = {agent: int(policy.select(env, agent)) for agent in wrapper.BLUE_AGENTS}
            decoded = {agent: decode_index(env, agent, index) for agent, index in actions.items()}
            collector.before_step(env, actions, decoded)
            _, rewards, terminated, truncated, _ = env.step(actions)
            tick = env._tick
            cumulative_return += float(rewards[0])
            rows = collector.after_step(env, wrapper.BLUE_AGENTS)
            events.extend(rows)
            compromised = env._compromised_set()
            evaluation.observe(tick, hosts, compromised, rows)
            ticks_any_compromised += bool(compromised)
            if tick == 200:
                compromised_at_200 = len(compromised)
            for agent, (action, host) in decoded.items():
                audit_events.append(json.loads(AuditEvent(
                    episode_id=collector.episode_id, seed=seed, tick=tick, agent=agent,
                    action=action, host=host, reward=float(rewards[0]),
                    host_belief=env.trackers[agent].state.get(host),
                    alert=False, alert_type=None, correlation_id=None).to_ndjson()))
            if terminated or truncated:
                break
        total_comp_final, root_comp_final = count_compromised(env)
    finally:
        env.close()
    incidents = correlate(events)
    metrics = evaluation.summary(incidents)
    metrics["wall_runtime_seconds"] = perf_counter() - started
    detections = [r for r in events if r["event_type"] == "detection"]
    remediations = [r for r in events if r["event_type"] == "remediation"]
    by_id = {row["event_id"]: row for row in events}
    delays = []
    for incident in incidents:
        first_detection = next((r for r in incident["history"]
                                if r["event_type"] == "detection"), None)
        for row in incident["history"]:
            request = by_id.get(row["evidence"].get("decision_event_id"))
            if (first_detection and row["event_type"] == "remediation" and request
                    and request["tick"] >= first_detection["tick"]):
                delays.append(request["tick"] - first_detection["tick"])
                break
    first_alert_tick = detections[0]["tick"] if detections else None
    mttd, mttc, mean_response = metrics["mttd_ticks"], None, average(delays)
    total_alerts = len(detections)
    total_remediations = sum(r["action"] == "Remove" for r in remediations)
    total_restores = sum(r["action"] == "Restore" for r in remediations)
    total_analyses = sum(r["event_type"] == "investigation" for r in events)
    svc_avail = (tick - ticks_any_compromised) / tick * 100.0

    return EpisodeMetrics(
        seed=seed,
        policy=policy_name,
        steps_run=tick,
        cumulative_return=cumulative_return,
        first_alert_tick=first_alert_tick,
        mttd_ticks=mttd,
        mttc_ticks=mttc,
        mean_response_ticks=mean_response,
        total_remediations=total_remediations,
        total_restores=total_restores,
        total_analyses=total_analyses,
        total_alerts=total_alerts,
        compromised_at_200=compromised_at_200,
        compromised_final=total_comp_final,
        root_compromised_final=root_comp_final,
        service_availability_pct=svc_avail,
        audit_events=audit_events,
        soc_events=events,
        soc_metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Multi-seed runner
# ---------------------------------------------------------------------------

def run_siem_evaluation(
    policy_name: str,
    seeds: list[int],
    steps: int = 200,
    output: Path | None = None,
    red_agent: str = "discovery",
) -> dict:
    """Run SIEM evaluation across seeds; write audit trail + summary."""
    if not seeds or len(seeds) != len(set(seeds)) or steps < 2:
        raise ValueError("provide distinct seeds and at least two steps")
    _import_sim()
    policies = _get_policies()
    if policy_name not in policies:
        raise ValueError(f"unknown policy {policy_name!r}; known: {sorted(policies)}")
    factory_cls = policies[policy_name]

    def make_policy(seed):
        if policy_name == "masked-random":
            return factory_cls(seed=seed)
        return factory_cls()

    results = []
    all_events = []
    for seed in seeds:
        print(f"  Running seed {seed}...", flush=True)
        ep = _run_siem_episode(lambda: make_policy(seed), policy_name, seed, steps, red_agent)
        results.append(ep)
        all_events.extend(ep.audit_events)

    # Aggregate
    def _mean(vals):
        v = [x for x in vals if x is not None and math.isfinite(x)]
        return float(sum(v) / len(v)) if v else None

    summary = {
        "eval_version": EVAL_VERSION,
        "policy": policy_name,
        "red_agent": red_agent,
        "seeds": seeds,
        "steps": steps,
        "n_episodes": len(results),
        "mean_cumulative_return": _mean([r.cumulative_return for r in results]),
        "mean_mttd_ticks": _mean([r.mttd_ticks for r in results]),
        "mean_mttc_ticks": _mean([r.mttc_ticks for r in results]),
        "mean_response_time_ticks": _mean([r.mean_response_ticks for r in results]),
        "mean_total_alerts": _mean([r.total_alerts for r in results]),
        "mean_total_remediations": _mean([r.total_remediations for r in results]),
        "mean_total_restores": _mean([r.total_restores for r in results]),
        "mean_total_analyses": _mean([r.total_analyses for r in results]),
        "mean_compromised_final": _mean([r.compromised_final for r in results]),
        "mean_root_compromised_final": _mean([r.root_compromised_final for r in results]),
        "mean_service_availability_pct": _mean([r.service_availability_pct for r in results]),
        "per_seed": [
            {
                "seed": r.seed,
                "soc_metrics": r.soc_metrics,
                "cumulative_return": r.cumulative_return,
                "steps_run": r.steps_run,
                "mttd_ticks": r.mttd_ticks,
                "mttc_ticks": r.mttc_ticks,
                "mean_response_ticks": r.mean_response_ticks,
                "first_alert_tick": r.first_alert_tick,
                "total_alerts": r.total_alerts,
                "total_remediations": r.total_remediations,
                "total_restores": r.total_restores,
                "total_analyses": r.total_analyses,
                "compromised_at_200": r.compromised_at_200,
                "compromised_final": r.compromised_final,
                "root_compromised_final": r.root_compromised_final,
                "service_availability_pct": r.service_availability_pct,
            }
            for r in results
        ],
    }

    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)

        # Write audit trail NDJSON
        audit_path = output / "audit_trail.ndjson"
        with audit_path.open("w", encoding="utf-8") as f:
            for ev in all_events:
                f.write(json.dumps(ev, allow_nan=False) + "\n")

        soc_path = output / "soc_events.ndjson"
        with soc_path.open("w", encoding="utf-8") as stream:
            for episode in results:
                for row in episode.soc_events:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")

        # Write summary JSON
        summary_path = output / "siem_summary.json"
        summary_with_meta = dict(summary)
        summary_with_meta["soc_events_sha256"] = hashlib.sha256(soc_path.read_bytes()).hexdigest()
        summary_with_meta["service_availability_basis"] = "Share of ticks without Red sessions (proxy)"
        summary_with_meta["audit_trail_events"] = len(all_events)
        summary_with_meta["audit_trail_sha256"] = hashlib.sha256(
            audit_path.read_bytes()
        ).hexdigest()
        try:
            summary_with_meta["source_commit"] = subprocess.check_output(
                ["git", "-C", str(_ROOT), "rev-parse", "HEAD"], text=True
            ).strip()
        except Exception:
            summary_with_meta["source_commit"] = "unknown"
        source_files = ("loop_eval/eval_siem_metrics.py", "loop_eval/soc.py",
                        "loop_eval/soc_metrics.py", "loop_eval/siem_export_ndjson.py",
                        "blue/core/wrapper.py", "blue/core/telemetry.py", "blue/core/baselines.py")
        summary_with_meta["source_sha256"] = {
            name: hashlib.sha256((_ROOT / name).read_bytes()).hexdigest()
            for name in source_files
        }
        status = subprocess.run(["git", "-C", str(_ROOT), "status", "--porcelain"],
                                capture_output=True, text=True, check=False)
        summary_with_meta["source_worktree_dirty"] = bool(status.stdout) if not status.returncode else None
        summary_with_meta["python"] = sys.version
        summary_with_meta["dependencies"] = {
            name: importlib.metadata.version(name)
            for name in ("numpy",)
            if importlib.util.find_spec(name)
        }
        summary_path.write_text(
            json.dumps(summary_with_meta, indent=2), encoding="utf-8"
        )

        print(f"\nAudit trail: {audit_path}  ({len(all_events)} events)")
        print(f"Summary:     {summary_path}")

    return summary


def _print_summary_table(summary: dict) -> None:
    """Pretty-print the SIEM KPI table to stdout."""
    p = summary["policy"]
    r = summary["red_agent"]
    n = summary["n_episodes"]
    print(f"\n{'='*60}")
    print(f"SIEM Metrics — Policy: {p}  |  Red: {r}  |  Seeds: {n}")
    print(f"{'='*60}")
    rows = [
        ("Mean cumulative return",        summary["mean_cumulative_return"],          ""),
        ("Mean MTTD (ticks)",             summary["mean_mttd_ticks"],                 "[lower is better]"),
        ("Mean MTTC (ticks)",             summary["mean_mttc_ticks"],                 "[lower is better]"),
        ("Mean response time (ticks)",    summary["mean_response_time_ticks"],        "[lower is better]"),
        ("Mean alerts issued",            summary["mean_total_alerts"],               ""),
        ("Mean remediations (Remove)",    summary["mean_total_remediations"],         ""),
        ("Mean restores",                 summary["mean_total_restores"],             ""),
        ("Mean analyses",                 summary["mean_total_analyses"],             ""),
        ("Mean compromised hosts (final)",summary["mean_compromised_final"],          "[lower is better]"),
        ("Mean root-compromised (final)", summary["mean_root_compromised_final"],     "[lower is better]"),
        ("Mean compromise-free ticks",     summary["mean_service_availability_pct"],   "% [higher is better]"),
    ]
    for label, value, unit in rows:
        if value is None:
            val_str = "N/A"
        elif isinstance(value, float):
            val_str = f"{value:.2f}"
        else:
            val_str = str(value)
        print(f"  {label:<38} {val_str:>10}  {unit}")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _import_sim()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy",
        choices=sorted(POLICIES),
        default="round-robin",
        help="Blue policy to evaluate",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", required=True,
        help="Episode seeds (must be distinct)",
    )
    parser.add_argument(
        "--steps", type=int, default=200,
        help="Episode length in simulator ticks",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Directory to write audit_trail.ndjson and siem_summary.json",
    )
    parser.add_argument(
        "--red-agent", choices=sorted(wrapper.RED_AGENTS), default="discovery",
        help="Red agent variant",
    )
    args = parser.parse_args()

    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")

    print(f"Running SIEM evaluation: policy={args.policy} seeds={args.seeds} "
          f"steps={args.steps} red={args.red_agent}")
    summary = run_siem_evaluation(
        policy_name=args.policy,
        seeds=args.seeds,
        steps=args.steps,
        output=args.output,
        red_agent=args.red_agent,
    )
    _print_summary_table(summary)
