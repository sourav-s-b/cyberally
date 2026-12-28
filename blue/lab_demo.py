"""Tiny SOC lab demo: run scripted Juice Shop attacks, log decisions, optionally act.

Real-lab half of the mini-SOC. CAGE4 learned defenders run in sim mode
(dashboard / scripts/demo_learned_defender.py). This runner handles the live
container side with an explicit human-approval gate for any real action.

No autonomous destructive action runs without --approve.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from red.attacks.modules import build_attacks
from red.attacks.runner import run_attacks
from red.attacks.spec import AttackContext
from red.attacks.transport import UrllibTransport


def decide(outcomes: list[dict]) -> dict:
    # Simple rule defender for real-lab actuation. Learned CAGE4 defenders are
    # the black-box brain for sim mode (blue.policies.defender).
    successes = [o for o in outcomes if o.get("success")]
    if not successes:
        return {"action": "monitor", "reason": "no confirmed attack success", "confidence": 0.2}
    kinds = sorted({o["attack_id"] for o in successes})
    return {
        "action": "contain",
        "reason": f"confirmed attack success: {', '.join(kinds)}",
        "confidence": 0.9,
        "proposed": "restart_container",
    }


def maybe_execute(decision: dict, *, approve: bool, container: str) -> dict:
    if decision.get("action") != "contain":
        return {"executed": False, "reason": "no containment needed"}
    if not approve:
        return {"executed": False, "reason": "approval required (--approve to execute)"}
    cmd = ["docker", "restart", container]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return {
        "executed": proc.returncode == 0,
        "command": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:3000")
    ap.add_argument("--container", default="juice-shop")
    ap.add_argument("--approve", action="store_true",
                    help="execute proposed containment action (docker restart)")
    ap.add_argument("--log", default="runs/lab_demo.jsonl")
    ap.add_argument("--discovered", nargs="*", default=["application_discovered", "api_discovered"])
    ap.add_argument("--param", action="append", default=[])
    args = ap.parse_args()

    params = {}
    for item in args.param:
        k, v = item.split("=", 1)
        params[k] = v

    ctx = AttackContext(base_url=args.base_url, discovered=set(args.discovered), params=params)
    specs = build_attacks()
    started = time.time()
    outcomes = run_attacks(specs, ctx, UrllibTransport(),
                           episode_id=f"lab-{int(started)}", seed=0)
    outcome_dicts = [o.__dict__ for o in outcomes]
    decision = decide(outcome_dicts)
    execution = maybe_execute(decision, approve=args.approve, container=args.container)

    record = {
        "kind": "lab_soc_demo",
        "ts": time.time(),
        "target": args.base_url,
        "container": args.container,
        "discovered": sorted(set(args.discovered)),
        "events": outcome_dicts,
        "decision": decision,
        "execution": execution,
    }
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")

    print(json.dumps({"decision": decision, "execution": execution, "log": str(log)}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
