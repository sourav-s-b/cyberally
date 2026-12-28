"""D6 attack-module contract: deterministic HTTP probes with explicit checks.

Action names and prerequisites mirror the simulated OWASP vocabulary on
``origin/environment/owasp-juice-shop`` (``RedAction`` and ``VULNERABILITIES``).
They are duplicated here rather than imported because that module is not on this
branch yet; reconcile the strings when D4 lands.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

D4_ACTIONS = frozenset(
    {"sql_injection", "broken_authentication", "idor", "xss"})
D4_PREREQUISITES = frozenset({"application_discovered", "api_discovered"})


class PrerequisiteMissing(RuntimeError):
    """The attack cannot run without a required parameter."""


class UnsafeTarget(ValueError):
    """Refused: the target is not an isolated/private lab address."""


class TransportError(RuntimeError):
    """The transport failed before a response could be evaluated."""


@dataclass(frozen=True)
class HttpRequest:
    method: str
    url: str
    headers: Mapping[str, str] = field(default_factory=dict)
    body: str | None = None
    label: str = ""

    def __post_init__(self):
        if self.method.upper() not in {
                "GET", "POST", "PUT", "PATCH", "DELETE"}:
            raise ValueError(f"unsupported method {self.method!r}")


@dataclass(frozen=True)
class HttpResponse:
    status: int
    body: str = ""
    url: str = ""
    headers: Mapping[str, str] = field(default_factory=dict)
    elapsed_ms: float | None = None


@dataclass(frozen=True)
class AttackContext:
    base_url: str
    discovered: frozenset[str] = frozenset()
    params: Mapping[str, str] = field(default_factory=dict)

    def url(self, path: str) -> str:
        if not path.startswith("/"):
            raise ValueError("path must start with '/'")
        return self.base_url.rstrip("/") + path

    def param(self, key: str, default: str | None = None) -> str:
        if key in self.params:
            return self.params[key]
        if default is None:
            raise PrerequisiteMissing(f"missing attack parameter {key!r}")
        return default


@dataclass(frozen=True)
class AttackEvidence:
    success: bool
    reason: str
    facts: Mapping[str, object] = field(default_factory=dict)


RequestBuilder = Callable[[AttackContext], Sequence[HttpRequest]]
Evaluator = Callable[[Sequence[HttpResponse], AttackContext], AttackEvidence]


@dataclass(frozen=True)
class AttackSpec:
    attack_id: str
    action: str
    requires: frozenset[str]
    build: RequestBuilder
    evaluate: Evaluator

    def __post_init__(self):
        if not self.attack_id:
            raise ValueError("attack_id is required")
        if self.action not in D4_ACTIONS:
            raise ValueError(f"action {self.action!r} not in D4 actions")
        if not self.requires <= D4_PREREQUISITES:
            raise ValueError(
                f"unknown prerequisites {sorted(self.requires - D4_PREREQUISITES)}")
