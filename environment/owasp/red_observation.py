from ipaddress import IPv4Address, IPv4Network

from CybORG.Shared.Enums import TernaryEnum

import time


JUICE_SHOP_IP = IPv4Address("10.0.0.10")
JUICE_SHOP_SUBNET = IPv4Network("10.0.0.0/24")
JUICE_SHOP_HOSTNAME = "juice-shop"


def build_red_observation(
    state,
    success=TernaryEnum.UNKNOWN,
    action=None,
    evidence=None,
    test_action=None,
    endpoint=None,
    http_status=None,
    attack_evidence=None,
    timestamp=None,
):
    """
    Convert the internal OWASP Juice Shop state into
    the CAGE4-style observation expected by the existing
    PlannedRedAgent, with added real-app evidence fields.

    Added fields for real integration:
    - test_action: The safe Red action that was executed
    - endpoint: The HTTP endpoint tested
    - http_status: The HTTP response status code
    - attack_evidence: Summary of what was detected (if any)
    - evidence: Raw evidence string from the test execution
    - timestamp: When the test was executed
    """

    obs_inner = {
        "success": success,
        "action": action,
        "test_action": test_action,
        "endpoint": endpoint,
        "http_status": http_status,
        "attack_evidence": attack_evidence,
        "evidence": evidence or "",
        "timestamp": timestamp or time.time(),

        str(JUICE_SHOP_IP): {
            "System info": {
                "Hostname": JUICE_SHOP_HOSTNAME,
            },

            "Interface": [
                {
                    "ip_address": JUICE_SHOP_IP,
                    "Subnet": JUICE_SHOP_SUBNET,
                }
            ],
        },
    }

    # The existing PlannedRedAgent checks for a Sessions
    # field when the host has user access. Without this,
    # its session-removal logic can incorrectly mark the
    # host as lost.
    obs = dict(obs_inner)
    if state.user_access:
        obs[str(JUICE_SHOP_IP)]["Sessions"] = [
            {
                "session_id": 0,
                "agent": "red_agent",
            }
        ]

    return obs
