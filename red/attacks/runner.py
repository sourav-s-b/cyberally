"""Execute D6 attack modules and write timestamped JSONL evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
from urllib.parse import urlsplit

from .modules import build_attacks
from .spec import (AttackContext, AttackSpec, HttpResponse,
                   PrerequisiteMissing, TransportError)
from .transport import UrllibTransport

SCHEMA_VERSION = "red-attack-d6-v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _path(url: str) -> str:
    parts = urlsplit(url)
    return parts.path + (("?" + parts.query) if parts.query else "")


@dataclass
class AttackOutcome:
    attack_id: str
    action: str
    timestamp: str
    success: bool
    skipped: bool = False
    reason: str = ""
    facts: dict = field(default_factory=dict)
    requests: list = field(default_factory=list)
    responses: list = field(default_factory=list)
    error: str | None = None

    def record(self, episode_id: str, seed: int):
        return {
            "schema_version": SCHEMA_VERSION,
            "episode_id": episode_id,
            "seed": seed,
            "timestamp": self.timestamp,
            "attack_id": self.attack_id,
            "action": self.action,
            "success": self.success,
            "skipped": self.skipped,
            "reason": self.reason,
            "facts": self.facts,
            "error": self.error,
            "requests": [
                {"method": r.method, "path": _path(r.url), "label": r.label,
                 "body_sha256": _digest(r.body) if r.body else None}
                for r in self.requests],
            "responses": [
                {"status": r.status, "path": _path(r.url),
                 "body_len": len(r.body), "body_sha256": _digest(r.body),
                 "elapsed_ms": r.elapsed_ms}
                for r in self.responses],
        }


def _emit(log_file, outcome: AttackOutcome, episode_id: str, seed: int) -> None:
    if log_file is not None:
        log_file.write(json.dumps(outcome.record(episode_id, seed)) + "\n")
        log_file.flush()


def run_attacks(specs: Sequence[AttackSpec], ctx: AttackContext, transport,
                *, episode_id: str, seed: int, log_path=None,
                clock=_utc_now) -> list[AttackOutcome]:
    log_file = None
    if log_path is not None:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        log_file = path.open("a", encoding="utf-8")
    outcomes: list[AttackOutcome] = []
    try:
        for spec in specs:
            timestamp = clock()
            missing = sorted(spec.requires - set(ctx.discovered))
            if missing:
                outcome = AttackOutcome(
                    spec.attack_id, spec.action, timestamp, success=False,
                    skipped=True,
                    reason="missing prerequisites: " + ", ".join(missing))
                _emit(log_file, outcome, episode_id, seed)
                outcomes.append(outcome)
                continue
            try:
                requests = list(spec.build(ctx))
            except PrerequisiteMissing as exc:
                outcome = AttackOutcome(
                    spec.attack_id, spec.action, timestamp, success=False,
                    skipped=True, reason=str(exc))
                _emit(log_file, outcome, episode_id, seed)
                outcomes.append(outcome)
                continue
            responses: list[HttpResponse] = []
            try:
                for request in requests:
                    responses.append(transport.send(request))
            except TransportError as exc:
                outcome = AttackOutcome(
                    spec.attack_id, spec.action, timestamp, success=False,
                    reason="transport error", error=str(exc),
                    requests=requests, responses=responses)
                _emit(log_file, outcome, episode_id, seed)
                outcomes.append(outcome)
                continue
            evidence = spec.evaluate(responses, ctx)
            outcome = AttackOutcome(
                spec.attack_id, spec.action, timestamp,
                success=evidence.success, reason=evidence.reason,
                facts=dict(evidence.facts), requests=requests,
                responses=responses)
            _emit(log_file, outcome, episode_id, seed)
            outcomes.append(outcome)
    finally:
        if log_file is not None:
            log_file.close()
    return outcomes


def summarise(outcomes: Sequence[AttackOutcome]) -> dict:
    executed = [o for o in outcomes if not o.skipped]
    return {
        "schema_version": SCHEMA_VERSION,
        "attacks": len(outcomes),
        "executed": len(executed),
        "skipped": len(outcomes) - len(executed),
        "successes": sum(1 for o in executed if o.success),
        "results": [
            {"attack_id": o.attack_id, "action": o.action,
             "success": o.success, "skipped": o.skipped,
             "reason": o.reason, "error": o.error}
            for o in outcomes],
    }


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url",
                   default="http://127.0.0.1:3000",
                   help="isolated lab base URL (loopback/private only)")
    p.add_argument("--episode-id", default="d6-manual")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--discovered", nargs="*", default=[],
                   choices=["application_discovered", "api_discovered"])
    p.add_argument("--param", nargs="*", default=[],
                   help="attack parameter key=value (e.g. idor_token=...)")
    p.add_argument("--log", default=None, help="JSONL evidence output path")
    p.add_argument("--timeout", type=float, default=10.0)
    p.add_argument("--allow-host", nargs="*", default=[],
                   help="explicit extra hosts allowed beyond private/loopback")
    p.add_argument("--list", action="store_true",
                   help="list attack modules and exit")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    specs = build_attacks()
    if args.list:
        for spec in specs:
            print(f"{spec.attack_id}\t{spec.action}\t"
                  f"{','.join(sorted(spec.requires))}")
        return 0
    params = {}
    for item in args.param:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--param needs key=value, got {item!r}")
        params[key] = value
    ctx = AttackContext(base_url=args.base_url,
                        discovered=frozenset(args.discovered),
                        params=params)
    transport = UrllibTransport(timeout=args.timeout,
                                allowed_hosts=frozenset(args.allow_host))
    outcomes = run_attacks(specs, ctx, transport, episode_id=args.episode_id,
                           seed=args.seed, log_path=args.log)
    print(json.dumps(summarise(outcomes), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
