"""State container for the executable OWASP Juice Shop twin.

Fields without a leading underscore are truth/evaluation state. Blue must only
read the allow-listed log-derived projection in ``observations.blue_observation``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TwinState:
    # Service state (observable via health checks and request status codes).
    web_server_up: bool = True
    api_available: bool = True
    database_available: bool = True
    paused: bool = False

    # Red-side discovery / auth progress (not included in Blue observations).
    application_discovered: bool = False
    api_discovered: bool = False
    authenticated: bool = False
    user_access: bool = False
    admin_access: bool = False

    # Ground-truth vulnerability flags (never exposed to Blue).
    sql_injection_exposed: bool = True
    broken_auth_exposed: bool = True
    idor_exposed: bool = True
    xss_exposed: bool = True

    # Ground-truth compromise/attack outcome flags (never exposed to Blue).
    compromised: bool = False
    attack_detected: bool = False

    # Defender-owned state (visible to Blue because it is its own actuator state).
    blocked_ips: set[str] = field(default_factory=set)
    throttled_ips: set[str] = field(default_factory=set)
    revoked_sessions: set[str] = field(default_factory=set)

    # Active sessions held by the application (truth; blue sees aggregate traffic).
    sessions: dict[str, dict] = field(default_factory=dict)
    installed_xss: list[dict] = field(default_factory=list)

    # Observable request/action log. Entries deliberately use only server-side
    # fields (status/path/method/client_ip), not truth flags like ``success``.
    events: list[dict] = field(default_factory=list)

    # Episode bookkeeping / ground-truth history for evaluation and fidelity.
    step_count: int = 0
    reset_count: int = 0
    red_history: list[dict] = field(default_factory=list)
    blue_history: list[dict] = field(default_factory=list)

    def reset(self) -> None:
        """Restore the initial environment state (does not reset reset_count)."""
        count = self.reset_count + 1
        saved_rng = getattr(self, "_rng", None)
        self.__dict__.update(TwinState().__dict__)
        self.reset_count = count
        if saved_rng is not None:
            self._rng = saved_rng

    def add_event(self, **entry) -> dict:
        event = {"tick": self.step_count, **entry}
        self.events.append(event)
        return event
