"""S5 lab Blue policy interface: rule baseline first, learned behind same API."""

from __future__ import annotations

from .actuators import ALLOWED_ACTIONS
from .cage4_adapter import LearnedLabDefender


class RuleLabDefender:
    """Rule baseline: contain on objective D6 attack-confirmation evidence."""

    def __init__(self, *, on_success: str = "restart",
                 confidence: float = 0.9):
        if on_success not in ALLOWED_ACTIONS:
            raise ValueError(f"on_success action {on_success!r} is not allow-listed")
        self.on_success = on_success
        self.confidence = float(confidence)

    def reset(self) -> None:
        return None

    def decide(self, outcomes, observation=None) -> dict:
        successes = [o for o in outcomes
                     if o.get("success") and not o.get("skipped")]
        if not successes:
            return {
                "action": "monitor",
                "reason": "no confirmed attack success",
                "confidence": 0.2,
            }
        kinds = sorted({str(o.get("attack_id")) for o in successes})
        return {
            "action": self.on_success,
            "reason": f"confirmed attack success: {', '.join(kinds)}",
            "confidence": self.confidence,
            "proposed": "restart_container" if self.on_success == "restart"
                        else self.on_success,
        }


def build_lab_defender(name: str = "rule", *, seed: int = 0):
    """Factory shared by runner/CLI/tests: ``rule`` or a catalog defender id.

    CAGE4 baselines are wrapped in ``LearnedLabDefender`` so they obey the
    same policy interface; they are negative controls, not lab rules.
    """
    if name == "rule":
        return RuleLabDefender()
    return LearnedLabDefender(name, seed=seed)


__all__ = ["RuleLabDefender", "LearnedLabDefender", "build_lab_defender"]
