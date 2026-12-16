"""F4 (Phase 1): Z4 ordering check -- reward-machine event-cost rates vs the
Lancer constants, offline/analytic only (no simulator runs, no seed spend,
no Lancer change).

Method. Direct event magnitudes are read from the simulator's own
``BlueRewardMachine.get_phase_rewards`` (zone x phase RIA/LWF/ASF table) --
never hardcoded. A compromised host's direct cost RATE is then

    rate = ria_rate * |RIA|    (root + OT-active + operational subnet only;
                                Impact is one-shot per OT service, so an
                                OT-spent host pays no further RIA until a
                                Restore re-arms the service)
         + lwf_rate * |LWF|    (user hosts only: Green agents live on user
                                hosts; separate rates for user-session and
                                root-session states)
         + 0 * |ASF|           (the ASF reliability channel is bug-dead:
                                GreenAccessService tests a bound method, so
                                degradation cannot cause ASF failures --
                                docs/current-state.md section 7)

The event RATES (expected events per tick given the state) are not known
from code and are not measured here: they enter as an explicit sensitivity
grid, and the verdict is only claimed where it is robust across the grid.
Spread/shadow value (compromise enabling further spread, the entire value
of contractor-zone hosts) is excluded from direct rates by construction
and flagged as the load-bearing omission.

Lancer score is the canonical untouched-host value implied by the
``LancerPriority`` defaults in ``blue/policies/hybrid.py`` (init +
detect_boost on CONFIRMED + sticky suspicious_bonus; fruitless count 0):
clean/phishing-user 1.0, exploit-user 3.0, root 5.0. It has no
zone/phase/OT dependence. Kendall tau-b between that score and the derived
cost rate is computed over the full cell grid (owned zones x host class x
compromised state x phase, OT active/spent split for operational roots).
Kill rule from the reconciliation: tau >= 0.9 means the constants are
already near-optimal for direct costs and the ordering question closes;
below that the ordering differs on direct costs -- a candidate for the X1
replay-calibration funnel (Phase 4), NOT an adopted change.

Usage: .venv-train/bin/python -m blue.analysis.z4_ordering_check [--out J]
"""
import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
_CAGE = os.path.join(REPO_ROOT, "cage-challenge-4")
if _CAGE not in sys.path:
    sys.path.insert(0, _CAGE)

from CybORG.Shared.BlueRewardMachine import BlueRewardMachine  # noqa: E402

_REWARD_MACHINE = BlueRewardMachine("blue_agent_0")
PHASE_REWARDS = {p: _REWARD_MACHINE.get_phase_rewards(p) for p in (0, 1, 2)}

# Subnets with a Blue owner (agents 0-3 own restricted/operational A/B;
# agent 4 owns public/admin/office). contractor/internet have no Blue
# owner: excluded from the ordering grid (their value is pure spread shadow).
OWNED_ZONES = [
    "restricted_zone_a_subnet", "operational_zone_a_subnet",
    "restricted_zone_b_subnet", "operational_zone_b_subnet",
    "public_access_zone_subnet", "admin_network_subnet",
    "office_network_subnet",
]
# OTService is granted to every host in operational subnets (state.ts sec.7).
OPERATIONAL_ZONES = {"operational_zone_a_subnet", "operational_zone_b_subnet"}
HOST_CLASSES = ("user", "server", "router")
STATES = ("U_phish", "U_exploit", "R")

# Assumed (unmeasured) event rates for the headline numbers; the claim is
# the tau range across HAZARD_GRID, not any single row.
DEFAULT_HAZARDS = {"ria": 0.01, "lwf_u": 0.01, "lwf_r": 0.02}
HAZARD_GRID = [
    {"label": "default", **DEFAULT_HAZARDS},
    {"label": "ria_low", "ria": 0.002, "lwf_u": 0.01, "lwf_r": 0.02},
    {"label": "ria_high", "ria": 0.05, "lwf_u": 0.01, "lwf_r": 0.02},
    {"label": "lwf_high", "ria": 0.01, "lwf_u": 0.05, "lwf_r": 0.10},
    {"label": "lwf_low_u0", "ria": 0.01, "lwf_u": 0.0, "lwf_r": 0.02},
    {"label": "ria_only", "ria": 0.01, "lwf_u": 0.0, "lwf_r": 0.0},
    {"label": "lwf_only", "ria": 0.0, "lwf_u": 0.01, "lwf_r": 0.02},
]


def lancer_constants():
    """Defaults as deployed in hybrid.py (read from the class, not copied)."""
    from blue.policies.hybrid import LancerPriority
    lp = LancerPriority()
    return {"init": lp.init, "detect_boost": lp.detect_boost,
            "suspicious_bonus": lp.suspicious_bonus,
            "fruitless_decay": lp.fruitless_decay,
            "touch_decay": lp.touch_decay, "novelty_boost": lp.novelty_boost}


def lancer_score(state, consts=None):
    """Canonical untouched-host Lancer value for a compromised state.

    U_phish plants no file and (assumed) shows no external-connection
    signal, so it is not 'suspicious' to the tracker-view scorer: init only.
    U_exploit shows unknown files (suspicious bonus); R additionally took
    the CONFIRMED detect boost. Zero fruitless re-analyses.
    """
    c = consts or lancer_constants()
    if state == "U_phish":
        return c["init"]
    if state == "U_exploit":
        return c["init"] + c["suspicious_bonus"]
    if state == "R":
        return c["init"] + c["detect_boost"] + c["suspicious_bonus"]
    raise ValueError(f"unknown state {state!r}")


def cost_rate(zone, phase, host_class, state, ot, hazards):
    """Direct expected reward loss per tick for one cell (see docstring)."""
    table = PHASE_REWARDS[phase][zone]
    rate = 0.0
    if state == "R" and zone in OPERATIONAL_ZONES and ot == "active":
        rate += hazards["ria"] * abs(table["RIA"])
    if host_class == "user":
        lwf = hazards["lwf_r"] if state == "R" else hazards["lwf_u"]
        rate += lwf * abs(table["LWF"])
    return rate


def build_cells():
    cells = []
    for zone in OWNED_ZONES:
        for phase in (0, 1, 2):
            for host_class in HOST_CLASSES:
                for state in STATES:
                    ots = ["active", "spent"] if (
                        state == "R" and zone in OPERATIONAL_ZONES) else ["any"]
                    for ot in ots:
                        cells.append({"zone": zone, "phase": phase,
                                      "host_class": host_class, "state": state,
                                      "ot": ot})
    return cells


def kendall_tau_b(xs, ys):
    """Kendall tau-b with tie correction (no scipy dependency)."""
    concordant = discordant = ties_x = ties_y = 0
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            dx = (xs[i] > xs[j]) - (xs[i] < xs[j])
            dy = (ys[i] > ys[j]) - (ys[i] < ys[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif dx == dy:
                concordant += 1
            else:
                discordant += 1
    denom = ((concordant + discordant + ties_x)
             * (concordant + discordant + ties_y)) ** 0.5
    return (concordant - discordant) / denom if denom else 0.0


def tau_for_hazards(cells, hazards, consts=None):
    xs = [lancer_score(c["state"], consts) for c in cells]
    ys = [cost_rate(c["zone"], c["phase"], c["host_class"], c["state"],
                    c["ot"], hazards) for c in cells]
    return kendall_tau_b(xs, ys)


def four_cell_table(hazards=DEFAULT_HAZARDS, consts=None):
    """The four required comparison cells, with exact magnitudes."""
    def row(label, zone, phase, host_class, state, ot):
        t = PHASE_REWARDS[phase][zone]
        return {"cell": label, "zone": zone, "phase": phase,
                "host_class": host_class, "state": state, "ot": ot,
                "RIA": t["RIA"], "LWF": t["LWF"], "ASF": t["ASF"],
                "lancer": lancer_score(state, consts),
                "rate": cost_rate(zone, phase, host_class, state, ot, hazards)}

    rows = [
        row("hot-OT R (user)", "operational_zone_a_subnet", 1, "user", "R", "active"),
        row("hot-OT R (server)", "operational_zone_a_subnet", 1, "server", "R", "active"),
        row("spent-OT R (user)", "operational_zone_a_subnet", 1, "user", "R", "spent"),
        row("spent-OT R (server)", "operational_zone_a_subnet", 1, "server", "R", "spent"),
        row("OT-U", "operational_zone_a_subnet", 1, "user", "U_exploit", "any"),
        row("nonOT-U", "restricted_zone_a_subnet", 1, "user", "U_exploit", "any"),
        row("OpA user R active p0", "operational_zone_a_subnet", 0, "user", "R", "active"),
        row("OpA user R active p1", "operational_zone_a_subnet", 1, "user", "R", "active"),
        row("OpA user R active p2", "operational_zone_a_subnet", 2, "user", "R", "active"),
        row("OpB user R active p1", "operational_zone_b_subnet", 1, "user", "R", "active"),
        row("OpB user R active p2", "operational_zone_b_subnet", 2, "user", "R", "active"),
    ]
    return rows


def main():
    ap = argparse.ArgumentParser(description="F4 Z4 ordering check (analytic)")
    ap.add_argument("--out", default=None, help="optional JSON summary path")
    cli = ap.parse_args()

    consts = lancer_constants()
    cells = build_cells()
    taus = {h["label"]: tau_for_hazards(cells, h, consts) for h in HAZARD_GRID}
    rows = four_cell_table(consts=consts)

    print(f"Lancer constants (hybrid.py defaults): {consts}")
    print(f"cells: {len(cells)}")
    print("\nKendall tau-b (Lancer score vs derived direct cost rate):")
    for label, tau in taus.items():
        print(f"  {label:12s} tau = {tau:+.3f}")
    print("\nFour-cell table (default hazards; magnitudes exact from "
          "BlueRewardMachine):")
    print(f"  {'cell':28s} {'RIA':>4s} {'LWF':>4s} {'lancer':>7s} {'rate/tick':>10s}")
    for r in rows:
        print(f"  {r['cell']:28s} {r['RIA']:4d} {r['LWF']:4d} "
              f"{r['lancer']:7.1f} {r['rate']:10.4f}")

    if cli.out:
        summary = {"lancer_constants": consts, "n_cells": len(cells),
                   "default_hazards": DEFAULT_HAZARDS,
                   "tau_by_hazards": taus, "four_cells": rows}
        with open(cli.out, "w") as f:
            json.dump(summary, f, indent=1)
        print(f"\nwrote {cli.out}")


if __name__ == "__main__":
    main()
