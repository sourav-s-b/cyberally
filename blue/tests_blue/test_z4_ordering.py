"""F4 (Phase 1): Z4 ordering check -- exact magnitudes from the reward
machine, tau robustness across the hazard grid, four-cell flips present.
No simulator episode is run and no Lancer constant is changed here.
"""
import blue.analysis.z4_ordering_check as z4


def test_magnitudes_come_from_reward_machine():
    pr = z4.PHASE_REWARDS
    assert pr[1]["operational_zone_a_subnet"]["RIA"] == -10
    assert pr[2]["operational_zone_b_subnet"]["RIA"] == -10
    assert pr[1]["operational_zone_a_subnet"]["LWF"] == -10
    assert pr[1]["restricted_zone_a_subnet"]["LWF"] == -2
    assert pr[0]["operational_zone_a_subnet"]["RIA"] == -1


def test_lancer_constants_match_hybrid_defaults():
    c = z4.lancer_constants()
    assert (c["init"], c["detect_boost"], c["suspicious_bonus"],
            c["fruitless_decay"]) == (1.0, 2.0, 2.0, 1.0)
    # Lancer is zone/phase/OT-blind by construction (score depends on
    # state only) -- the structural source of the ordering gap.
    assert z4.lancer_score("R") == 5.0
    assert z4.lancer_score("U_exploit") == 3.0
    assert z4.lancer_score("U_phish") == 1.0


def test_four_cell_flips():
    h = z4.DEFAULT_HAZARDS
    hot = z4.cost_rate("operational_zone_a_subnet", 1, "server", "R", "active", h)
    spent = z4.cost_rate("operational_zone_a_subnet", 1, "server", "R", "spent", h)
    assert hot > 0 and spent == 0.0  # spent one-shot: no direct cost left
    hot_u = z4.cost_rate("operational_zone_a_subnet", 1, "user", "R", "active", h)
    spent_u = z4.cost_rate("operational_zone_a_subnet", 1, "user", "R", "spent", h)
    assert hot_u > spent_u > 0  # user keeps LWF exposure after Impact
    ot_u = z4.cost_rate("operational_zone_a_subnet", 1, "user", "U_exploit", "any", h)
    nonot_u = z4.cost_rate("restricted_zone_a_subnet", 1, "user", "U_exploit", "any", h)
    assert ot_u == 5 * nonot_u  # LWF -10 vs -2 at phase 1
    # phase flip: OpA user-R urgency peaks in phase 1, OpB in phase 2,
    # while the Lancer score is identical in every phase.
    opa = [z4.cost_rate("operational_zone_a_subnet", p, "user", "R", "active", h)
           for p in (0, 1, 2)]
    opb = [z4.cost_rate("operational_zone_b_subnet", p, "user", "R", "active", h)
           for p in (0, 1, 2)]
    assert opa[1] > opa[0] and opa[1] > opa[2]
    assert opb[2] > opb[0] and opb[2] > opb[1]


def test_tau_below_kill_threshold_across_hazard_grid():
    cells = z4.build_cells()
    assert len(cells) > 100
    for hz in z4.HAZARD_GRID:
        tau = z4.tau_for_hazards(cells, hz)
        assert tau < 0.9, (hz["label"], tau)
