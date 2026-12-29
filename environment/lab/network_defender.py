"""Network-tier defender policy for the isolated lab proxy.

The network defender sees only connection/source-IP metadata and HTTP status
class/path counts -- not payload signatures.  It detects request bursts,
error bursts and path scanning, throttles or blocks the source IP, and accepts
application-tier threat signals from ``app_defender.py`` over a control
endpoint.  It can also emit a network signal back to the application tier.

It is deliberately pure/deterministic so the thresholds and escalation rules
are fixture-testable without Docker.  ``proxy.py`` owns enforcement and writes
the JSONL defense events.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping


@dataclass(frozen=True)
class NetworkDefenderConfig:
    burst_limit: int = 20
    burst_window_s: float = 10.0
    throttle_limit: int = 5
    error_limit: int = 10
    scan_unique_paths: int = 8
    app_signal_threshold: int = 1

    def __post_init__(self):
        if self.burst_limit < 1 or self.throttle_limit < 0:
            raise ValueError("invalid burst/throttle limits")
        if self.burst_window_s <= 0:
            raise ValueError("burst_window_s must be positive")
        if self.error_limit < 1 or self.scan_unique_paths < 1:
            raise ValueError("invalid error/scan thresholds")
        if self.app_signal_threshold < 1:
            raise ValueError("app_signal_threshold must be >= 1")


class NetworkDefender:
    """Threshold + signal-fusion network defense logic."""

    def __init__(self, config: NetworkDefenderConfig | None = None, *,
                 clock: Callable[[], float] | None = None):
        self.config = config or NetworkDefenderConfig()
        self._clock = clock or time.monotonic
        self._entries: dict[str, deque[tuple[float, int, str]]] = defaultdict(deque)
        self._warned: set[str] = set()
        self._app_signals: dict[str, list[dict]] = defaultdict(list)

    def _prune(self, ip: str, now: float) -> None:
        cutoff = now - self.config.burst_window_s
        entries = self._entries[ip]
        while entries and entries[0][0] < cutoff:
            entries.popleft()

    def observe(self, client_ip: str, *, method: str, path: str, status: int,
                now: float | None = None) -> dict | None:
        """Record one response and return a containment decision if any."""
        if not client_ip:
            return None
        ts = self._clock() if now is None else float(now)
        self._prune(client_ip, ts)
        entries = self._entries[client_ip]
        entries.append((ts, int(status), str(path)))
        count = len(entries)
        errors = [(st, p) for _, st, p in entries if 400 <= st <= 599]
        error_paths = {p for _, p in errors}
        evidence = {
            "requests_in_window": count,
            "errors_in_window": len(errors),
            "unique_error_paths": len(error_paths),
            "window_s": self.config.burst_window_s,
        }
        if len(errors) >= self.config.error_limit:
            return {
                "action": "block_ip",
                "rule": "error_burst",
                "severity": "high",
                "score": min(1.0, len(errors) / max(1, self.config.error_limit)),
                "evidence": evidence,
            }
        if len(error_paths) >= self.config.scan_unique_paths:
            return {
                "action": "block_ip",
                "rule": "path_scan",
                "severity": "high",
                "score": min(
                    1.0,
                    len(error_paths) / max(1, self.config.scan_unique_paths),
                ),
                "evidence": evidence,
            }
        if count >= self.config.burst_limit:
            repeated = client_ip in self._warned
            if not repeated:
                self._warned.add(client_ip)
            return {
                "action": "block_ip" if repeated else "throttle",
                "rule": "burst_repeat" if repeated else "request_burst",
                "severity": "high" if repeated else "medium",
                "score": min(1.0, count / max(1, self.config.burst_limit)),
                "evidence": {
                    **evidence,
                    "throttle_limit": self.config.throttle_limit,
                    "throttle_window_s": self.config.burst_window_s,
                },
            }
        return None

    def on_app_signal(self, signal: Mapping[str, Any], *,
                      now: float | None = None) -> dict | None:
        """Fuse an application-tier detection into a network decision."""
        ip = str(signal.get("client_ip") or "")
        if not ip:
            raise ValueError("app signal needs client_ip")
        ts = self._clock() if now is None else float(now)
        item = {
            "timestamp": ts,
            "rule": str(signal.get("rule") or "application_detection"),
            "severity": str(signal.get("severity") or "high"),
            "source_event_id": signal.get("source_event_id"),
            "method": signal.get("method"),
            "path": signal.get("path"),
        }
        self._app_signals[ip].append(item)
        count = len(self._app_signals[ip])
        if count < self.config.app_signal_threshold:
            return None
        return {
            "action": "block_ip",
            "rule": "application_signal_escalation",
            "severity": "high" if item["severity"] == "high" else "medium",
            "score": min(
                1.0, count / max(1, self.config.app_signal_threshold)),
            "evidence": {
                "app_signal_count": count,
                "app_rules": [s["rule"] for s in self._app_signals[ip]],
                "source_event_ids": [
                    s["source_event_id"] for s in self._app_signals[ip]
                    if s["source_event_id"]
                ],
            },
        }

    def reset(self, client_ip: str | None = None) -> None:
        if client_ip is None:
            self._entries.clear()
            self._warned.clear()
            self._app_signals.clear()
            return
        self._entries.pop(client_ip, None)
        self._warned.discard(client_ip)
        self._app_signals.pop(client_ip, None)

    def snapshot(self) -> dict:
        return {
            "config": {
                "burst_limit": self.config.burst_limit,
                "burst_window_s": self.config.burst_window_s,
                "throttle_limit": self.config.throttle_limit,
                "error_limit": self.config.error_limit,
                "scan_unique_paths": self.config.scan_unique_paths,
                "app_signal_threshold": self.config.app_signal_threshold,
            },
            "warned_ips": sorted(self._warned),
            "app_signal_counts": {
                ip: len(items) for ip, items in sorted(self._app_signals.items())
                if items
            },
        }
