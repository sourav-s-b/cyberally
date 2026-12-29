"""Adapters between native CAGE4-style action names and OWASP lab actions.

These are pure mappings used by tests and the lab policy adapter; they do not
modify CAGE4 or import the simulator.
"""

from __future__ import annotations

from .actions import BlueAction, RedAction

CAGE4_BLUE_TO_OWASP = {
    "Monitor": BlueAction.MONITOR,
    "Sleep": BlueAction.MONITOR,
    "Analyse": BlueAction.DETECT,
    "Remove": BlueAction.BLOCK_IP,
    "Restore": BlueAction.RESTART,
}

CAGE4_RED_TO_OWASP = {
    "DiscoverRemoteSystems": RedAction.DISCOVER_APPLICATION,
    "AggressiveServiceDiscovery": RedAction.DISCOVER_API,
    "ExploitRemoteService": RedAction.SQL_INJECTION,
    "PrivilegeEscalate": RedAction.PRIVILEGE_ESCALATION,
    "Impact": RedAction.BROKEN_AUTHENTICATION,
}


def blue_action_from_cage4(name: str) -> BlueAction:
    if name not in CAGE4_BLUE_TO_OWASP:
        raise ValueError(f"unmapped CAGE4 Blue action {name!r}")
    return CAGE4_BLUE_TO_OWASP[name]


def red_action_from_cage4(name: str) -> RedAction:
    if name not in CAGE4_RED_TO_OWASP:
        raise ValueError(f"unmapped CAGE4 Red action {name!r}")
    return CAGE4_RED_TO_OWASP[name]
