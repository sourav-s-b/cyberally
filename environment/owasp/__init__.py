"""Executable OWASP Juice Shop twin (layer 2 of the three-layer lab design).

The twin is deliberately small: it models the handful of service/session/action
states exercised by the scripted D6 attacks and D9 actions so lab-shaped
policies can be trained and replayed without a container. It is *not* a claim of
Juice Shop fidelity, and Blue observations are log-derived only. Use
``environment.owasp.env.OWASPJuiceShopEnv.ground_truth()`` only for evaluation.
"""

from .actions import BlueAction, RedAction
from .env import OWASPJuiceShopEnv
from .state import TwinState

__all__ = ["BlueAction", "RedAction", "OWASPJuiceShopEnv", "TwinState"]
