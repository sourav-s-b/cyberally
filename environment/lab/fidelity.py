"""S11 twin-vs-lab per-attack outcome comparison (fixture-testable)."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping


def outcome_map(records: Iterable[Mapping]) -> dict[str, bool]:
    """Extract {attack_id: success} from lab rows or plain outcome dicts."""
    out = {}
    for row in records:
        if not isinstance(row, Mapping):
            continue
        if "attack" in row and isinstance(row["attack"], Mapping):
            attack = row["attack"]
            attack_id = attack.get("attack_id")
            if attack_id:
                out[str(attack_id)] = bool(attack.get("success")) and not bool(
                    attack.get("skipped"))
        elif "attack_id" in row:
            out[str(row["attack_id"])] = bool(row.get("success")) and not bool(
                row.get("skipped"))
    return out


def compare_twin_lab(twin_records: Iterable[Mapping],
                     lab_records: Iterable[Mapping]) -> dict:
    twin = outcome_map(twin_records)
    lab = outcome_map(lab_records)
    attack_ids = sorted(set(twin) | set(lab))
    rows = []
    agree = 0
    for attack_id in attack_ids:
        t = twin.get(attack_id)
        l = lab.get(attack_id)
        same = t is not None and l is not None and t == l
        agree += int(same)
        rows.append({
            "attack_id": attack_id,
            "twin_success": t,
            "lab_success": l,
            "agree": same,
            "divergence": None if t is None or l is None else int(t) - int(l),
        })
    shared = sum(1 for row in rows
                 if row["twin_success"] is not None
                 and row["lab_success"] is not None)
    return {
        "schema_version": "lab-fidelity-v1",
        "attacks": rows,
        "shared_attacks": shared,
        "agreements": agree,
        "agreement_rate": (agree / shared) if shared else None,
    }


def twin_outcome_rows(episode_result) -> list[dict]:
    """Convert twin ground_truth red_history into compare-able rows."""
    truth = episode_result.ground_truth() if hasattr(
        episode_result, "ground_truth") else episode_result
    rows = []
    action_to_attack = {
        "sql_injection": "sqli-product-search",
        "broken_authentication": "broken-auth-admin-login",
        "idor": "idor-user-object",
        "xss": "xss-product-review",
    }
    for entry in (truth.get("red_history") or []):
        action = entry.get("action")
        if action in action_to_attack:
            rows.append({
                "attack_id": action_to_attack[action],
                "success": bool(entry.get("success")),
                "skipped": False,
            })
    return rows
