# F4 Z4 ordering check: reward-machine event-cost rates vs Lancer constants (2026-12-16)

Owner: Sourav (Blue lane), Phase 1 of `docs/plans/updated-task-list-20261216.md`.
Script: `blue/analysis/z4_ordering_check.py` (tests:
`blue/tests_blue/test_z4_ordering.py`, 4 passed). **Offline/analytic only:
no simulator runs, no seeds spent, no Lancer change made.**

## Method

Direct event magnitudes are read from the simulator's
`BlueRewardMachine.get_phase_rewards` (zone × phase), never hardcoded.
A compromised host's direct cost rate is

- **RIA**: `ria_rate × |RIA|` — only for root + OT-active + operational
  subnet. Impact is one-shot per OT service: an OT-spent host pays no
  further RIA until Restore re-arms it (and Restore itself costs −1).
  OTService is granted to all hosts in operational subnets (§7 verified).
- **LWF**: `lwf_rate(state) × |LWF|` — user hosts only (Green agents live
  on user hosts), separate rates for user-session vs root-session.
- **ASF**: 0 — the reliability channel is bug-dead
  (`GreenAccessService.py:176` bound-method test; §7 verified).

Event *rates* are unmeasured; they enter as a 7-point sensitivity grid
(ria ∈ {0, .002, .01, .05}, lwf_u ∈ {0, .01, .05}, lwf_r ∈ {0, .02, .1}).
Grid: 207 cells (7 Blue-owned zones × 3 phases × 3 host classes ×
{U_phish, U_exploit, R}, OT active/spent split for operational roots).
Contractor/internet excluded — no Blue owner; their value is pure spread
shadow (see caveats).

Lancer comparator is the canonical untouched-host score implied by
`blue/policies/hybrid.py` defaults read from the class itself
(init 1.0, detect_boost +2, suspicious_bonus +2, touch_decay 0.5,
novelty +1, **fruitless_decay 1.0**): U_phish 1.0 (plants no file ⇒ not
suspicious), U_exploit 3.0, R 5.0. It is zone/phase/OT-blind. Kendall
tau-b vs derived cost rate; kill rule (reconciliation F4): τ ≥ 0.9 ⇒
constants near-optimal, question closed.

Note the second Lancer implementation: `blue/policies/ordered.py`
`LancerValues` defaults to `fruitless_decay=0.5` (and deployed guard arms
pass 0.5 explicitly). The canonical score here has zero fruitless
re-analyses, so the decay value does not affect this check either way.

## Results (actual output of the committed script)

Kendall tau-b by hazard setting:

| hazards | tau |
|---|---|
| default (ria .01, lwf_u .01, lwf_r .02) | +0.188 |
| ria_low (.002) | +0.163 |
| ria_high (.05) | +0.212 |
| lwf_high (.05/.10) | +0.163 |
| lwf_low_u0 (lwf_u 0) | +0.489 |
| ria_only | +0.323 |
| lwf_only | +0.069 |

Robustness to the score canonicalisation at default hazards:
U_phish-as-suspicious (3.0) τ=+0.221; R without detect boost (3.0)
τ=+0.117. **Every variant sits far below the 0.9 kill bar.**

Four-cell table (default hazards; magnitudes exact):

| cell | RIA | LWF | Lancer | rate/tick |
|---|---|---|---|---|
| hot-OT R (user), OpA p1 | −10 | −10 | 5.0 | 0.300 |
| hot-OT R (server), OpA p1 | −10 | −10 | 5.0 | 0.100 |
| spent-OT R (user), OpA p1 | −10 | −10 | 5.0 | 0.200 |
| spent-OT R (server), OpA p1 | −10 | −10 | 5.0 | **0.000** |
| OT-U, OpA p1 user U | −10 | −10 | 3.0 | 0.100 |
| nonOT-U, RestrA p1 user U | −3 | −2 | 3.0 | 0.020 |
| OpA user R active p0/p1/p2 | −1/−10/−1 | −1/−10/−1 | 5.0 | 0.03/0.30/0.03 |
| OpB user R active p1/p2 | −1/−10 | −1/−10 | 5.0 | 0.03/0.30 |

The four disagreements, exactly as wave‑5 Z4 predicted:

1. **Hot-OT R** is the most expensive delay and Lancer scores it the same
   5.0 as every other root host in every zone/phase.
2. **Spent-OT R on a non-user host costs 0.000/tick directly** — the sticky
   +2 bonus (never decaying at `fruitless_decay=1.0`) keeps prioritising a
   spent one-shot; Restore there pays −1 to re-arm the opponent's Impact.
3. **OT-U vs nonOT-U** differ 5× through LWF magnitude (−10 vs −2 at p1);
   Lancer ties them at 3.0.
4. **Phase flips**: OpA urgency peaks at p1, OpB at p2 — a host's correct
   priority rotates 10× across phases while its Lancer score is constant,
   so any fixed ordering is wrong somewhere every phase boundary.

## Verdict and caveats

**τ < 0.9 under every hazard setting and score variant: Lancer's constants
are not near-optimal with respect to direct event costs; the ordering
question does NOT close.** Per the Phase‑1 task, **no Lancer change is
adopted here** — a reordered candidate goes through the X1
replay-calibration funnel (Phase 4: screen → branching → A/B) before any
claim, and replay wins are never quoted as improvements.

Load-bearing caveats, in order:

1. **Spread shadow is excluded.** Direct rates are 0 for non-operational
   server/router roots and all contractor hosts, but those hosts seed
   spread (and contractor starter compromise is reward-zero in p1/p2,
   §7). The shadow term s_h is estimable only via branching (F8/X1), so
   the derived ordering is a *direct-cost* ordering, not yet a full
   value-of-scan ordering.
2. **Rates are assumed, magnitudes are exact.** The τ range across the
   grid is the claim; no single hazard row is a measurement. Wave‑5's
   "≈0.125/tick" hot-OT figure implies ria≈0.0125 — inside the grid, but
   itself unverified against logs (needs the Phase‑4 logger).
3. **Framing**: Lancer's score orders the Analyse sweep; CONFIRMED-host
   remediation is rule-first in both `HybridBluePolicy` and
   `OrderedPolicy`. This check therefore indicts the sweep/suspicion
   ordering and the sticky-bonus persistence, not the remediation rules.
4. Restore-timing corollary (wave‑5 Z4, consistent with the table):
   Restore on OT-active hot hosts is strongly positive; on OT-inactive
   non-user roots it is negative-value. Not acted on here (X1 funnel).
