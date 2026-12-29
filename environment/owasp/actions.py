"""Action vocabularies shared by the OWASP twin and the real-lab adapters."""

from __future__ import annotations

from enum import Enum


class RedAction(str, Enum):
    DISCOVER_APPLICATION = "discover_application"
    DISCOVER_API = "discover_api"
    SQL_INJECTION = "sql_injection"
    BROKEN_AUTHENTICATION = "broken_authentication"
    IDOR = "idor"
    XSS = "xss"
    PRIVILEGE_ESCALATION = "privilege_escalation"
    NOOP = "noop"

    # Older branch aliases retained for callers that imported them.
    DISCOVER_APP = "discover_application"


class BlueAction(str, Enum):
    MONITOR = "monitor"
    DETECT = "detect"
    BLOCK_IP = "block_ip"
    REVOKE_SESSION = "revoke_session"
    THROTTLE = "throttle"
    PAUSE = "pause"
    RESTART = "restart"
    UNPAUSE = "unpause"

    # Historical names from the first twin draft.
    NOOP = "monitor"
    BLOCK = "block_ip"
    RESTORE = "restart"


D4_ACTIONS = frozenset({
    RedAction.SQL_INJECTION.value,
    RedAction.BROKEN_AUTHENTICATION.value,
    RedAction.IDOR.value,
    RedAction.XSS.value,
})

LAB_ACTIONS = frozenset({
    BlueAction.MONITOR.value,
    BlueAction.DETECT.value,
    BlueAction.BLOCK_IP.value,
    BlueAction.REVOKE_SESSION.value,
    BlueAction.THROTTLE.value,
    BlueAction.PAUSE.value,
    BlueAction.RESTART.value,
    BlueAction.UNPAUSE.value,
})
