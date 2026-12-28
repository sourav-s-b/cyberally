# Layer-1 wave 2 — niche, derivation-first research (2026-12-16)

Owner: Sourav. Six parallel subagents, each given one piece of measured CAGE4
structure (ternary belief, 2/3/5-tick durations + lockout, phased per-tick
bills, `Remove ≠ clean`, disjoint zones, age-80 guard) and told to DERIVE a
method from mathematics, verify the maths literature by fetching primary
pages, and return one cheap falsifiable gate. Spot-checks by Sourav (fetched
this session): Akbarzadeh–Mahajan arXiv:2104.05151 ✓, De Angelis–Garg–Zhou
arXiv:2210.01844 ✓, Farzaneh–Simeone arXiv:2505.01783 ✓, Stooke et al.
arXiv:2007.03964 (PID Lagrangian, ICML 2020) ✓. Companion:
`layer1-parallel-search-20261216.md` (wave 1).

## Headline

Wave 2 found a **composable stack**, not six rival methods:

```
W3 CTMC filter ──► calibrated per-host belief p_i(t)
        │
        ├──► W1 two-bar thresholds (Remove bar < Restore bar, phase-varying,
        │            abandonment bar for VERIFY loops)
        ├──► W2 deferral-cost index Δ_i (which host to scan next;
        │            finite-horizon truncation kills worthless late scans)
        └──► W6 outcome grades for the investigation hook (stitching)

W5 wraps the whole policy: coverage as expected-excess CMDP constraint,
     PID-dual adapts per-(zone×phase) guard thresholds, hard shield retained.
W4 wraps the detector: episode-block conformal risk control (one loss only),
     FP price reported, never a second free guarantee.
```

Each layer has a no-training replay gate. The gates share ONE blocker: a
unified logging spec (below). Everything else is log analysis.

## Per-lane verdicts

### W1 — Optimal stopping per host (SPRT/Shiryaev → two-bar gate)
- Literature verified: Wald SPRT (via Fischer–Ramdas arXiv:2410.16076),
  Arrow–Blackwell–Girshick 1949 (posterior-threshold optimality), Ekström–Wang
  arXiv:2108.10866, Shiryaev via Pollak–Tartakovsky arXiv:0710.5935,
  De Angelis–Garg–Zhou arXiv:2210.01844 (costly inspections + false negatives
  — closest structural match to Analyse).
- Derivation: per-host belief propagated between scans (hazard a_p(Δ)) and
  updated by evidence matrix e_{x,y}; costs in native return units
  (phase-dependent delay c_p, false-Restore zone penalty F_{h,p}, scan
  opportunity cost κ). Affine losses ⇒ two posterior thresholds per phase:
  Remove bar b^RE_p, Restore-escalation bar b^RS_p > b^RE_p, plus abandonment
  bar b^LO_p. Hand rule = 1-bit quantisation (CONFIRMED ≡ above bar).
  Material divergences: single CONFIRMED may justify Remove but not Restore;
  repeated VERIFY can cross the Remove bar before any CONFIRMED; VERIFY loops
  get abandoned (hand rule has no abandonment criterion).
- Honest null case: if e_{0,CONF}≈0 and VERIFY/UNKNOWN weights ≈0, filter
  collapses to hand rule — gate tests exactly this. i.i.d. SPRT assumptions
  break (attacker between scans, adaptive timing, renewal after Remove);
  HMM filter is the fix, SPRT is not.
- Gate (log replay, decision-counterfactual): fit e, a_p, α_R, α_S, c_p, F on
  train episodes; success = false-Restore ↓≥25% rel., time-to-Remove not
  worse >2 ticks, VERIFY-loop scans ↓≥20%, proxy cost ↓≥2%. Kill if >90%
  decisions identical to hand rule.

### W2 — Index scheduling for the sweep (Whittle → deferral-cost index)
- Literature verified: Whittle 1988; Weber–Weiss 1990 (asymptotic optimality
  iff fluid equilibrium globally stable — 3-state case stable); Verloop 2016
  (priority policies optimal WITHOUT indexability under global attractor —
  our safety net); Niño-Mora 2020; Akbarzadeh–Mahajan 2021/23 (arXiv:2104.05151,
  partially-observable restless bandits — closest template); Tripathi–Modiano
  AoI 2019; cμ rules (parallel-server instability warning).
- KEY CORRECTION to my own brief: batch-submodular/q-EI apparatus does NOT
  apply — 5 agents on disjoint host sets choosing sequentially-adaptively is
  five separate single-server restless bandits, not one joint batch.
  Analyse is informational-only (value realised via subsequent Remove), so
  the right object is the PO-restless-bandit family, not canonical Whittle.
- Index: Δ_i = expected penalty accrued by deferring host i's scan (integral
  of w_i·[p_i(τ+s|no scan) − E p_i(τ+s|scan now)] to horizon end), ordering by
  Δ_i; age-80 retained as hard constraint on top. Fixes: fixation becomes
  evidence-driven not momentum-driven (priority stock can self-sustain);
  late-episode scans truncated (hand guard buys worthless final-tick scans);
  agent_4 near-saturation quantified (76-tick min cycle vs 80 guard = 5% slack).
- False assumptions named: independent arms, stationarity, perfect observation
  on pull, direct pull reward, fluid asymptotics — ALL false here; indexability
  unknown, likely false; Δ surrogate needs no indexability claim.
- Gate (offline replay vs logged onset timeline): success = p90 detection
  delay ↓≥15% AND age>80 host-ticks ↓≥20%, robust to ±50% (λ,w) perturbation.
  Kill <5% or vanishing under perturbation. (Parameter-free fallback: adopt
  only the late-episode truncation.)

### W3 — CTMC belief filter + graph pressure
- Literature verified: CTMC forward equation / Bäuerle et al. arXiv:1411.0849
  (discrete noisy observations of CTMC); Rabiner HMM; Pearl/Ihler loopy BP
  (do NOT iterate to convergence — echo/double-counting; one mean-field sweep
  per tick); Van Mieghem et al. N-intertwined mean-field epidemic model;
  Kazeminajafabadi–Imani 2023 Bayesian attack graphs (binary nodes, perfect-
  detection assumptions CAGE4 violates — our contrast case).
- Derivation: latent {C,U,R} per host (VERIFY = evidence-mode, NOT a latent
  state); generator with external pressure λ_ext(zone) + neighbour pressure
  β·p̄_inf over Blue-visible edges only; exact prediction b·exp(ΔQ) (predict
  to scan COMPLETION tick, not issue tick); emission matrix E over
  {CONFIRMED, VERIFY, UNKNOWN} estimated, UNKNOWN = noisy negative;
  Remove/Restore as stochastic matrices applied AT COMPLETION TICKS ONLY
  (pending ⇒ natural dynamics only; Remove cannot clear R; VERIFY exits only
  on new evidence) — formal `Remove ≠ clean`.
- IDENTIFIABILITY (the honest core): E identifiable from Blue logs up to label
  permutation under conditions; λ, α, β separately identifiable ONLY with
  privileged fitting labels (allowed offline under proposal; deployment uses
  Blue obs only). Per-edge β on privileged adjacency = fitting diagnostic
  ONLY — deployable form is zone-mean pressure (no leakage). Red-regime change
  = different Q; remedy = bank of per-regime filters, E frozen across regimes
  (emission is simulator property, Q is Red property); online self-calibration
  treated as research risk, not plan.
- Gate (causal replay, episode-split, per-regime): success = Brier ≤0.90×hand
  AND log-loss ↓≥0.05 nats AND AUC ≥hand+0.03 AND ECE ≤0.05, IN BOTH regimes,
  not worse on never-scanned stratum. Kill if either regime fails (1), or
  advantage <5% over IF/GBM risk score, or unscanned AUC <0.60 (drop graph term).

### W4 — Conformal risk control for the detector
- Literature verified: split conformal (Angelopoulos–Bates arXiv:2107.07511,
  marginal coverage iff exchangeable); CRC (arXiv:2208.02814, expected-loss
  bound, monotone loss, B correction); ACI (Gibbs–Candès arXiv:2106.00170,
  long-run only, needs true-label feedback every step); weighted conformal
  (arXiv:1904.06019, covariate shift only); beyond-exchangeability
  (arXiv:2202.13415, graceful degradation); Waudby-Smith–Ramdas CS
  (arXiv:2010.09686, monitoring only); Farzaneh–Simeone arXiv:2505.01783
  (online conformal FDR for IDS — different unit than ours); Prinster et al.
  conformal policy control (agent-reported arXiv:2603.02196 — NOT spot-checked
  by Sourav; verify before citing externally).
- Derivation: unit = whole EPISODE (rows within episode strongly dependent;
  per-row conformal fabricates precision). Controlled risk (proposed D11 unit):
  expected per-episode missed-compromise fraction ≤ α, CRC form. FP is a
  REPORTED PRICE CURVE, not a second guarantee (two-loss control needs
  α-splitting — state it, don't claim both free).
- THE WALL: n=32 calibration episodes ⇒ CRC correction 1/33≈0.030 against a
  0.10 target; quantile granularity ~3%; episode effective size a handful of
  observations under intraclass correlation. "We have tens of calibration
  units, full stop."
- Failure analysis: Red shift is CONCEPT shift (P(s|y) moves), not covariate
  shift — weighted conformal is theatre if s|y moved (KS diagnostic decides);
  marginal-over-regimes dilution = exactly our measured dev-reuse failure with
  a theorem-shaped veneer; ACI needs privileged labels per episode (not
  deployable) and the threshold changes the data it guarantees on (freeze τ
  within rollouts if ever used).
- Gate (both-direction cross-regime transport, α=0.10): success = cross-regime
  miss ≤0.15 both ways and ≤1.5× within-regime, FP/ep ≤2× current threshold's,
  τ interior. Kill: miss >0.20 or >2× within-regime either direction, or
  α infeasible at n_cal. Repair order: regime-blocked (Mondrian) CRC →
  weighted conformal only if s|y invariant → ACI as in-sim ablation only.

### W5 — Coverage as CMDP constraint (primal-dual guard)
- Literature verified: Altman 1999 (occupancy LP); CPO arXiv:1705.10528;
  RCPO arXiv:1805.11074 (three-timescale); PID-Lagrangian Stooke et al.
  arXiv:2007.03964 ICML'20 (integral-only λ oscillates — predicts our failure
  mode); MACPO arXiv:2110.02793; Neely drift-plus-penalty (virtual queues).
  Ding et al. is zero-sum only — do not cite for cooperative MAPPO.
- Derivation: constraint = per-(zone×phase) EXPECTED EXCESS of age over
  threshold τ_{z,p} (squared hinge) — not max-age (no gradient signal, one
  host dominates), not mean-age (gameable: one ancient host averaged away =
  the fixation catastrophe). Hard guard RETAINED as shield; dual (PID, slow
  timescale) adapts τ. Quantitative driver: at τ=80 agent_4 (38 hosts) spends
  ~47% of actions on pure coverage vs ~11% for 9-host agent; feasibility floor
  τ≥|H|; slack 2.1× vs 8.9× — one uniform 80 cannot be right for both.
- Failure modes designed against: dual oscillation (PID + bounded τ∈[20,150]),
  gaming-the-letter (compliant-but-blind stale-host scanning — mitigated by
  criticality-weighted excess + forced-visit share cap + privileged audit),
  non-stationarity (133-tick phases vs dual settling time = binding constraint,
  empirically testable).
- Messaging half (drift-plus-penalty trigger): honestly PREMATURE — no channel,
  Δ_ij counterfactual unidentifiable from current logs. Log oracle benefit
  only after S6 defines message content.
- Gate (no training, threshold sweep on logs): fixed-80 vs scaled
  τ=clip(α_p·|H_i|,25,110). Success = ≥+40 paired return (≈5% of measured +776
  guard value), agent_4 forced share ↓≥20%, no zone-phase p99 age worse >10%.
  Kill: within ±15 of fixed-80 or any age tail worse >20% → primal-dual is
  unjustified complexity, keep fixed-80 (clean negative).

### W6 — Investigation hook as single-slot slate
- Literature verified: ListNet (Cao 2007), ListMLE (Xia 2008, needs total
  order), LambdaRank/LambdaLoss (Burges lineage; Wang 2018 CIKM), slate PI
  (Swaminathan arXiv:1605.04812), DR-LTR (Oosterhuis arXiv:2203.17118),
  delayed-feedback censoring (Chapelle 2014), Deep Sets (arXiv:1703.06114),
  Pearce-Crump Aut(G) equivariance (ICML 2024), Kaba canonicalisation (2024).
- Derivation: hook = single-slot contextual bandit with cascade-truncated
  partial feedback — unchosen hosts are CENSORED, not negatives (naive
  pointwise BC imports label bias ∝ teacher error). Composite loss =
  listwise CE vs teacher + ΔNDCG-weighted pairwise on OUTCOME grades
  (CONFIRMED ≻ inconclusive ≻ clean from scan completions only, censoring-
  aware: pending-at-cutoff scans excluded/up-weighted, never coded clean).
  Stitching-to-exceed-teacher argument stated with its support-shift failure.
- HONEST KILL of own tools: deterministic logging (π₀≈1) voids IPS/DR slate
  estimators (need ρ_d≥τ>0 ∀items) — available only after ε-greedy randomised
  logging over teacher top-5 with logged propensities. Direct-method outcome
  learning until then, labelled biased.
- Permutation safety rule: presentation permutations (joint row permutation)
  always safe; identity swaps only within (zone × host-class) cells;
  Aut(G)⊊S_n when adjacency matters — architectural equivariance (Deep Sets)
  preferred over augmentation; S_38 group averaging intractable, sampled
  permutations = Monte-Carlo approx, not exact invariance.
- Gate (offline bake-off, episode-split, per-regime): success = ≥3pp NDCG@3
  AND ≥0.03 AUC / ≥5pp outcome@1 vs pointwise BC, CI excludes 0, in ≥2 regimes.
  Kill: gains vs-teacher but not vs-outcome (better mimicry trap), or Finite-only.
  BLOCKED TODAY for NDCG@3: full candidate sets + all b_j not logged → logging
  patch required (below); top-1/outcome-AUC partial gate runnable now.

## The unified logging spec (single blocker for W1/W2/W3/W4/W6 gates)

One patch, owned by Esther (D2 contract) + Sourav (writer), serves every gate:
- Per decision epoch (agent free): episode/step/agent id, full candidate
  host-id list, per-candidate feature vector + heuristic score b_j, mask +
  exclusion reason (busy/pending), CHOSEN host, logging propensity π₀(chosen)
  (=1.0 deterministic; ε-randomised after W6 patch).
- Per action: start tick, type, target; completion tick + simulator result;
  pending attribution (which decision it belongs to).
- Per scan completion: outcome Y ∈ {CONFIRMED, VERIFY, UNKNOWN}, grade fields,
  censoring flag (pending at episode end / log cutoff).
- Privileged EVALUATION STORE ONLY (never policy input): per-host per-tick
  true session state (onset/clear times), reward decomposition per tick
  (compromise penalty per host, LWF per zone), used for fitting e/Q/costs and
  all gate metrics, episode-split.
- Detector: frozen version id + score s_{h,t} per host-visit (W4).

## Gate queue (all log-replay; no training, no new seed spend beyond logging)

| # | Gate | Needs from unified log | Kill bar |
|---|---|---|---|
| G-W3 | Filter calibration replay (both regimes, never-scanned stratum) | obs + completion ledger + privileged store | Brier >0.90×hand in either regime |
| G-W1 | Two-bar counterfactual replay (uses W3 belief or tracker approx) | + reward decomposition for c_p, F | >90% decisions = hand rule |
| G-W2 | Index-ordering replay vs onset timeline | + onset times, priority values | <5% p90 delay gain / vanishes at ±50% params |
| G-W5 | Guard threshold sweep (rows likely already loggable) | ages + returns per zone-phase | within ±15 of fixed-80 |
| G-W4 | Cross-regime CRC transport (both directions) | frozen s_{h,t} + privileged y, ≥24 cal eps/regime | miss >0.20 cross-regime |
| G-W6 | Ranking bake-off (partial now; full after patch + ε-logging) | candidate sets + b_j + completion grades | teacher-only gains / Finite-only |

Run order: G-W5 first (cheapest, likely unblocked), then G-W3 (belief engine
everything else consumes), then G-W1/G-W2 on W3's belief, G-W4 in parallel
(detector track), G-W6 after the logging patch. Any gate passing ⇒ simulator
A/B prereg (fresh seeds, Esther's ledger); any gate failing ⇒ recorded null,
no training spend. Owners: Sourav (W1/W2/W3/W6 gates), Esther (log spec +
W4 curation with Sourav), W5 sweep Sourav. Wave-1 queue (CMA-ES pilot, Red
pool v2, OP3-rewrite, switching protocol, R6) is unchanged and now stacks:
pool v2 supplies regime diversity for W3/W4 per-regime fits; OP3 logging pass
SHOULD BE the unified logger above.
