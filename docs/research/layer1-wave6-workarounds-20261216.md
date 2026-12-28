# Layer-1 wave 6 — workarounds: paths around every identified blocker (2026-12-16)

Owner: Sourav. Six lanes, each ordered to iterate internally (blocker →
circumvention search → old-gems/new-tested search) instead of restating the
problem. L6's premise corrections spot-checked locally: `blue/training/
log_transitions.py` exists (hardcodes `red_agent="finite"` :130),
`blue/training/op3_offline.py` exists, `blue/policies/eval_parallel.py` exists.

## Headline: most "blockers" from waves 1–5 have a runnable-now path

1. **L6 (runnable-now pilots):** three of four stated blockers were stale.
   The parallel evaluator exists (`eval_parallel.py`, content-hash cache,
   manifest writer). An OP3 transition logger already exists
   (`log_transitions.py`, with tests + `op3_offline.py` consumer) — it needs
   a small patch (+pending flag, +behaviour prob, +ε-arm, `--red-agent`),
   not a build. G0 runs TODAY via ESG subclass constants (host counts +
   bandwidth are class attributes; phase lengths via one method override),
   needing only one Blue-side optional constructor parameter. R12 generation
   needs only the Red adapter commit importable (branch dependency, Abhinav).
   **The only shared remaining blocker is Esther's seed audit** — and the
   documents conflict (7809–8200 granted; 8401+ "ledger conflict"; OP3 prereg
   authorises 8433–8500 apparently later, never reconciled). Month budget for
   all four minimal pilots ≈2,400 episodes ≈3h on 4 workers. Sequence:
   seed audit → G0-min ∥ R11-Gen0 → R11 pilot ∥ OP3 logging → R12 gen‑1.
2. **L1 Stackelberg:** dissolved by code inspection — Red's FSM choice kernel
   is payoff-blind and cannot observe Blue posture (η≡1 for posture). The
   attacker response is a controlled Markov chain to COMPUTE (stationary
   occupation under removal hazards), not a best response to elicit:
   model-predictive allocation in milliseconds, no MILP/seeds/priors.
   Collapse is precise: exogenous choice + endogenous occupation ≠ SSE ≠ W5.
   Decisive test intervenes τ (3 regimes) and compares predicted vs realised
   Red target shares (TV≤0.06) — immune to replay-deterrence bias.
   LLM Red: collapse conditions X1–X3 stated, τ-grid test measures them.
3. **L2 fusion:** pressure consensus stays dead, but the shared object was
   wrong. **Regime-posterior sharing survives**: pooling multiplies
   regime-informative events ~5× (SE 0.125→0.056; decisive support-echo
   probability 18%→63%/episode; switch lag ÷~3) — converts Z1 event
   starvation into identifiability and rescues W3-bank/W4-calibration.
   Pivot alerts (first-root-in-zone, legally redefined — no agent owns the
   contractor zone) ride along at ~zero cost, benefit 0–20 ticks preparation
   lead on a minority of episodes. Chair–Varshney collapses into (a)+(b)
   (disjoint hypotheses; degenerate weights). Published CAGE comms ablations
   (MILCOM'26, CEUR'25) confirm generic messages don't help — nobody has
   tested regime sharing.
4. **L3 switching:** regret bounds are the wrong warrant — offline schedule
   distillation (context→expert map learned on BRANCHED counterfactuals,
   complexity-capped, A/B-validated like any frozen policy) needs no bound.
   Contextual bandits killed by arithmetic (~3,000 episodes). Uncertainty-
   gated per-decision fallback (Neggatu port, verified from full text) is
   legal under pending-action semantics but capped by hook quality.
   Correction: "existing paired per-expert logs" don't exist in usable form
   (episode-totals for ordering variants only) — Screen 0 (today) + Screen 1
   (256-episode paired matrix, cross-fitted headroom) specified instead.
5. **L4 drift:** tick-level detection does NOT beat the information bound
   (delay≈logARL₀/KL-rate is granularity-invariant; reunitizing re-denominates
   the threshold — anyone claiming otherwise divided wrong). The bypass is
   changing the ACTION: soft bank reweighting inside W3 (IMM-style, no
   threshold/ARL at all) for within-episode adaptation. For generation timing:
   manifest-diff alarm dominates (≥95% of in-sim drift causes manifest-visible,
   zero delay/false alarms) + Dasari 2026 (periodic beats reactive for
   high-latency non-incremental retraining). Build alarm + soft bank; skip trigger.
6. **L5 adversarial audit power:** no trick repeals σ_d/√n. CUPED (amortised
   Sleep covariate per block) + stratification ⇒ σ_d≈240-255 purchasable;
   keyed-v2 later ⇒ ~231. Surrogate search not worth it at this noise
   (fractional-factorial steepest descent instead, Box–Wilson). KN/OCBA
   sequential screening buys ~30-40% screen cost. The order-of-magnitude lever
   is the ESTIMAND: audit for catastrophic ≥120-pt weaknesses (600 eps IS
   powered: MDE≈119 at confirm) — a 20-pt audit is a ~2,000-pair programme,
   fund it as such or don't claim it. Redesigned pilot ≤600 eps with exact
   claim hygiene (what it can/cannot support stated).

## Per-lane buildable paths

### L1 — Analytic-response MPC allocation (Finite/Discovery)
Inputs code-known: both FSM kernels, durations, success structure, reward
table, subnet locks. Fit-only: phishing share, known-set growth, s_h shadows,
regime mixture (Z1 posterior or worst-case). Per Red agent: stationary
occupation occ(s,h;τ) under removal hazards induced by effort shares (renewal
approx of guard process); loss rate = Σ occ × Z4 event rates; optimise shares
per Blue agent by projected gradient (cells decouple across agents); emit
τ_{z,p} in W5 format. Coincides with SSE iff follower modelled as BR; beats SSE
when follower is payoff-blind (Finite) or limited-observation (LLM, k=4 history
— Lazy-Defenders O(ln(mdk)/k) bound small only for large k). Blotto rejected
(flow budget ≠ allotment; no pure equilibria ≥3 fields). ERASER rejected as
solver (unimplementable marginals; payoffs presumed). Quantal-MLE kept for LLM
only (SUQR features); Finite λ≡0 by construction — fitting it would misattribute.
Decisive test: 3 τ regimes intervened in simulator, predicted vs realised
target shares per (zone×host-class): pass TV≤0.06 AND max|Δ|≤0.04 AND Kendall
τ≥0.8, both regimes (~2,000 Red decisions/regime). Fail ⇒ EGTA fallback or close.

### L2 — Event-regime sharing protocol (<1 KB/episode)
On regime-informative events (first-CONFIRMED epochs, echoes): broadcast
event-type 2b + zone 3b + pivot flag 1b + quantised LLR increment (origin-
tagged, cavity discipline, correlation shrinkage ρ≈0.7); next tick, no
consensus iterations; fits CAGE4's 1-byte/tick/agent comms vector at
~0.2 events/tick. Fusion: pooled Hamilton posterior weights W3 bank + W4
calibration identically at all agents; pivot flag only reorders receiver's
scan queue (no auto-BlockTrafficZone). Gate (log-replay): pooled lag ≤60 ticks
AND bal-acc ≥0.80 (lower CI>0.65) with median lag −50% vs local while local
fails ≥1 bar; pivot lead ≥10 ticks on ≥20% of qualifying episodes. Kill =
bar (1) fails (pivot alone doesn't justify). Level-triggered sampling
(Yilmaz et al.) is the tested mechanism; MILCOM'26/HierMARL evidence cited.

### L3 — Schedule distillation (bounds-free warrant)
Context at segment epochs (67-tick aligned): phase, Z1 fingerprint posterior,
zone pressure θ — zero-delay, reward never consulted at deployment. Map:
depth-≤2 rules, ≤3 expert assignments, ≤4 features, leaf ≥30 branched
instances, episode-level splits, "no-switch" as default label. Training labels
from BRANCHED counterfactuals (deepcopy at epoch, run each expert 1 segment +
lookahead tail; label only if margin > noise margin) — whole-episode spliced
returns are screen-only (X1 bias). Gate: paired A/B vs PRE-REGISTERED best-fixed
on fresh block; success lower-CI>0 (OBF/e-value), kill upper-CI≤0 or degenerate
schedule (>95% best-fixed epochs) or age-tail degradation >20%. Screen 1:
4 scorers × 32 seeds × 2 regimes = 256 eps, cross-fitted headroom ≤0 ⇒ close.
Path (c) uncertainty-gated fallback: disagreement<τ ⇒ hook pick else Lancer;
legal (ranking only at free epochs; sync both scorers every tick); rank 2nd.

### L4 — Manifest alarm + soft bank (see headline)
Scan-level KL: D_ep≈1-3 nats team-wide Finite-vs-Discovery (F1 ~0.08/event,
F2 support violations sharp but brittle, F3 ~0.2-0.4/echo correlated);
D≥5 needs early support violations. Soft reweighting: w_r updated per scan
completion via stratified predictive LLR; beliefs = mixture; hard switch only
>0.9 sustained + dwell ≥20 ticks/≥5 events; LLR caps for support echoes;
E frozen; pending untouched; learned-actor consumption gated on Lane-E
training (OOD mid-episode belief switch). Manifest alarm fields: suite id,
θ hash, Red config hash, source commit, Green overrides, checkpoint SHA,
RNG mode+reset_index, LLM model hash. Residual ≥95% claim with named
exceptions (uncommitted changes, external LLM server, no-seed reset history).

### L5 — Redesigned adversarial pilot (≤600 eps, δ*=120)
Phase 0 calibration 24 eps (σ_d, ρ_D,Sleep, CUPED θ̂) → screen ≤300 eps
(60 niches × 3 seeds, KN-style elimination, OCBA top-ups, promotion rule
frozen: point harm>60 or UCB>150; all screen numbers BIASED) → descent 36 eps
(fractional factorial → 12 configs) → confirm ≤160 eps (≤2 niches, 40 pairs
each, untouched seeds, Bonferroni K=2; MDE≈119 at σ_eff=245) → reserve ~80.
Secondary α-split estimands: worst-decile harm, McNemar. Claims enumerated
exactly; simultaneous absence across all 72 configs explicitly NOT claimable
(needs ~59 pairs/config). Mazouni QD-fault evidence supports MAP-Elites shape.

### L6 — Runnable-now matrix (see headline)
G0-min: subclass {3,10}×{1,6} × 4 policies × 20 paired seeds = 320 eps,
20 ledger seeds; one Blue-side `scenario_generator_class` param (default
upstream, bit-exact θ₀). Phase-length axis = method override (optional cell
2). R11: 7-dim genome already constructor args (OrderedPolicy/LancerValues);
Gen-0 288 eq-ep kills/keeps ladder; pilot pop12×5gen ≈1,150 + confirm 192,
88 distinct seeds requested. R12 gen-1: ~550 eps, 44 seeds requested; blocked
only on Red adapter commit (Abhinav) + switch-config hook (Environment).
OP3 v2: patch existing writer (pending via env._awaiting, π_b computable,
ε-arm, --red-agent; schema_version=op3-logs-v2, freeze-don't-migrate per
Minari practice) → 120 eps ≈50min serial. EoH repo seam noted for Stage-2
only (don't import); pyribs archive/emitter steal-able for R12.

## Updated queue (post-wave-6)

This week, no blockers (Sourav lane): F2 bilinear fix, F3 capacity assertion,
F4 Z4 ordering check, F7-lite OP3 writer patch, G0-min subclass param,
R11 Gen-0 specification. Tickets out: Esther seed audit (reconcile
7809-8200/8401+/8433-8500 conflict FIRST — it gates every pilot's seed ask);
Rohit: deepcopy test (F8), Z2-P0 decision; Abhinav: Red adapter commit pin +
planner-config confirm. Then: G0-min (320 eps) ∥ R11 Gen-0 (288 eq) ∥ OP3
logging (120 eps) → R11 pilot ∥ R12 gen-1 ∥ gated log-replay suite (W3/W4/Z1
on OP3-v2 + unified-logger streams) → confirmations per X4/X6.
