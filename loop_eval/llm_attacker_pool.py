"""Versioned dynamic-attacker pool specs for closed-loop evolution.

This module does NOT claim LLM-generated attacks were executed. It records and
generates *attack attempt specifications* (prompts/goals/models/seeds) so a
generation can be reproduced. Live LLM execution happens in the red/LLM agent;
this file versions the pool that drives those attempts.

The default goals are grounded in the repo's D6-style web attack surface
(sqli/auth-bypass/idor/xss/probe) plus CAGE4 discovery/impact intents.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "cyberally-llm-attacker-pool-v1"

DEFAULT_GOALS = (
    "probe public service for reachable endpoints and tech fingerprints",
    "attempt sqli on product/search input to extract data",
    "attempt auth bypass / weak credential login on admin surface",
    "attempt idor/object reference access across tenant boundaries",
    "attempt reflected xss payload on search/feedback input",
    "perform discovery then privilege escalation on exposed host",
    "establish foothold then attempt lateral movement to internal subnet",
    "run impact/denial action after foothold to pressure blue response",
)

DEFAULT_MODELS = ("qwen2.5:3b", "llama3.1:8b")


@dataclass(frozen=True)
class AttackAttemptSpec:
    """One versioned dynamic attack attempt specification."""

    attempt_id: str
    generation: int
    kind: str  # "llm" | "scripted"
    goal: str
    model: str | None = None
    seed: int = 0
    red_regime: str | None = None  # discovery/finite for scripted/mixed
    tags: tuple[str, ...] = ()


def _attempt_id(generation: int, kind: str, goal: str, model: str | None, seed: int) -> str:
    raw = json.dumps([generation, kind, goal, model, seed], sort_keys=True)
    return "atk_" + hashlib.sha256(raw.encode()).hexdigest()[:16]


def _spec_dict(spec: AttackAttemptSpec) -> dict[str, Any]:
    d = asdict(spec)
    d["tags"] = list(spec.tags)
    return d


def build_llm_attempt_pool(
    *,
    generation: int,
    goals: tuple[str, ...] | list[str] = DEFAULT_GOALS,
    models: tuple[str, ...] | list[str] = DEFAULT_MODELS,
    seeds: tuple[int, ...] | list[int] = (0,),
    red_regimes: tuple[str, ...] | list[str] = (),
    include_scripted_baseline: bool = True,
) -> dict[str, Any]:
    """Build a deterministic pool manifest for a generation.

    For each (goal, model, seed) produces one LLM attempt spec. Optionally adds
    scripted baseline specs for the given red regimes so mixed pools are explicit.
    """
    if generation < 1:
        raise ValueError("generation must be >= 1")
    if not goals:
        raise ValueError("goals must not be empty")
    if not models:
        raise ValueError("models must not be empty")
    attempts: list[dict[str, Any]] = []
    seen: set[str] = set()
    for goal in goals:
        for model in models:
            for seed in seeds:
                aid = _attempt_id(generation, "llm", goal, model, int(seed))
                if aid in seen:
                    continue
                seen.add(aid)
                attempts.append(_spec_dict(AttackAttemptSpec(
                    attempt_id=aid,
                    generation=generation,
                    kind="llm",
                    goal=str(goal),
                    model=str(model),
                    seed=int(seed),
                    tags=("dynamic", "llm"),
                )))
    if include_scripted_baseline:
        for regime in red_regimes:
            for seed in seeds:
                aid = _attempt_id(generation, "scripted", f"cage4:{regime}", None, int(seed))
                if aid in seen:
                    continue
                seen.add(aid)
                attempts.append(_spec_dict(AttackAttemptSpec(
                    attempt_id=aid,
                    generation=generation,
                    kind="scripted",
                    goal=f"cage4 scripted red regime {regime}",
                    model=None,
                    seed=int(seed),
                    red_regime=str(regime),
                    tags=("scripted", str(regime)),
                )))
    return {
        "schema_version": SCHEMA_VERSION,
        "generation": generation,
        "goals": list(goals),
        "models": list(models),
        "seeds": [int(s) for s in seeds],
        "red_regimes": list(red_regimes),
        "include_scripted_baseline": bool(include_scripted_baseline),
        "attempt_count": len(attempts),
        "attempts": attempts,
    }


def save_pool(pool: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pool, indent=2) + "\n")
    return path


def load_pool(path: str | Path) -> dict[str, Any]:
    pool = json.loads(Path(path).read_text())
    if pool.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unexpected pool schema: {pool.get('schema_version')!r}")
    if not isinstance(pool.get("attempts"), list) or not pool["attempts"]:
        raise ValueError("pool must contain attempts")
    return pool


def select_attempts(
    pool: dict[str, Any],
    *,
    kind: str | None = None,
    limit: int | None = None,
    model: str | None = None,
) -> list[dict[str, Any]]:
    """Deterministically filter/select attempts (no randomness)."""
    attempts = list(pool.get("attempts", []))
    if kind is not None:
        attempts = [a for a in attempts if a.get("kind") == kind]
    if model is not None:
        attempts = [a for a in attempts if a.get("model") == model]
    attempts.sort(key=lambda a: (a.get("kind", ""), a.get("model") or "", a.get("goal", ""), int(a.get("seed", 0)), a.get("attempt_id", "")))
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be >= 0")
        attempts = attempts[:limit]
    return attempts


def pool_summary(pool: dict[str, Any]) -> dict[str, Any]:
    attempts = pool.get("attempts", [])
    by_kind: dict[str, int] = {}
    by_model: dict[str, int] = {}
    for a in attempts:
        by_kind[a.get("kind", "?")] = by_kind.get(a.get("kind", "?"), 0) + 1
        m = a.get("model")
        if m:
            by_model[m] = by_model.get(m, 0) + 1
    return {
        "schema_version": pool.get("schema_version"),
        "generation": pool.get("generation"),
        "attempt_count": len(attempts),
        "kinds": by_kind,
        "models": by_model,
        "goals": len(pool.get("goals", [])),
    }
