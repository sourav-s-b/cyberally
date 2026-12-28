# Layer-1 wave 5 — proposals & remaining-doubt closures (2026-12-16)

Owner: Sourav. Six lanes: Z1 regime fingerprinting, Z2 ESG hook/manifest
proposal, Z3 snapshot/RNG refactor design, Z4 reward-machine-optimal
priorities, Z5 drift-triggered generations, Z6 adversarial Red search.
Z4 spot-checked locally: event-only reward machine
(`BlueRewardMachine.calculate_reward`) ✓; Lancer defaults incl.
`fruitless_decay=1.0` at `blue/policies/hybrid.py:175-177` ✓.

## Headline findings

1. **Z4 derives the optimal ordering from code — and Lancer's constants are
   materially wrong in four cells.** Reward is event-only; per-(state×type×
   phase×regime) cost RATES are computable: R on OT-active hot phase
   (OpA/p1, OpB/p2) ≈0.125/tick is the system's most expensive delay (capped
   at 10, one-shot Impact); R on OT-inactive non-user ≈0 direct (Lancer's
   sticky +2 bonus chases a spent one-shot — sign flip); Discovery-regime R
   hosts are reward-silent early (π_Impact=π_Degrade=0 and zero host-choice
   weight); server/router compromise is reward-free except via OT-RIA and
   spread (ASF channel is bug-dead). Derived Δ index differs from Lancer
   exactly where: hot-OT R, spent-OT R, OT-U vs user-U, phase-boundary flips.
   One load-bearing unknown: spread shadow s_h for starter/server/router R
   (contractor zone is reward-free p1/p2 — its value is entirely shadow;
   estimable only via branching).
2. **Z2/Z3 are file-ready Environment proposals** (below). Z2: P0-only
   recommendation (counts + phase lengths + manifest v1, bit-exact θ₀ via
   golden-hash gate; dead `prob_vuln` draw preserved at defaults). Z3:
   snapshot now; counter-keyed RNG v2 gated on ONE measured number,
   legacy post-branch ρ(τ≥100) — ≥0.55 defer, ≤0.55 adopt at contract freeze
   (planning ρ→0.65 ⇒ ~33% fewer pairs on every paired claim).
3. **Z1**: regime ID is locally event-starved; support violations (actions
   with P=0 under Discovery) are the sharp signal; kill branch (local
   accuracy <0.65) forces W3 bank team-level or regime-free — architectural.
4. **Z5**: trigger statistic sound (SR/e-detector on stratified predictive
   LLRs, ARL₀≥B), economics harsh (B* hundreds–thousands; needs
   D_ep ≥~3 nats/episode for ≤2-episode delay) — splice-replay gate decides;
   until then shadow-mode only, never auto-spend seeds.
5. **Z6**: adversarial audit protocol with honest power arithmetic (600 eps
   detects ~120-pt weaknesses only; δ=20 confirmation = ~1,200–2,400 pairs);
   deliverable = per-niche failure map or scoped "no ≥δ weakness in space".

## Per-lane detail

### Z1 — Regime fingerprinting from Blue-visible streams
Code-derived statistics (host choice is state-first, then uniform in state;
75% server bias within state only): F1 server-share of first-CONFIRMED epochs
(allocation-conditioned); F2 escalation latency/support — base S→DiscDeception
(.25) and U→DRS (.5) have P=0 under Discovery ⇒ one attributable echo is
near-decisive against Discovery; F3 Monitor discovery echoes (aggressive
1-tick vs stealthy 3-tick); F4 spatial concentration trajectory; F5 inter-
CONFIRMED intervals + R-row Impact echoes. Reuse W1 Shiryaev machinery with
regime predictive likelihoods (Hamilton filter, switch hazard) — no separate
detector. Precision: Δ=0.2 needs ~90 independent first-positives/arm —
single agent/episode plausibly far fewer ⇒ Monitor echoes carry short-horizon
ID; report ARL-vs-delay curves, never lone accuracy. Gate G-Z1: local
Discovery-vs-Finite balanced acc ≥0.80 (lower CI >0.65), switch lag ≤60 ticks,
≤1 false alarm/400; LLM-spread-vs-Discovery + <10-event cells pre-declared
near-chance. Kill ⇒ W3 bank team-level (contract change) or regime-free;
W4 per-regime calibration collapses to marginal. Loose end: LLM planner code
defaults (interval 12, max 4 plans) disagree with dashboard caps (2/~20) —
flagged for Red owner. Splice caveat: true switch needs simulator matrix-swap
hook (propose to Environment/Red).

### Z2 — ScenarioConfig + manifest proposal (Environment)
Draft ready to file as coordination proposal (TEMPLATE format in lane output).
P0: user/server ranges+fixed (lo≥1 invariant), mission_phase_lengths (Σ=steps,
each ≥10; None→divmod thirds), manifest v1. P1 deferred: bandwidth (safe),
OS prob, addon range, OT mode, NACL + allowed-pairs overrides WITH separate
reachability validation (green comms graph ≠ Red traversal graph; contractor→
restricted reachability required; NACL direction semantics must be confirmed
by Environment in review — a P1 gate). P2 out of scope: template/topology,
keyed RNGs (with Z3), prob_vuln<1.
Bit-exactness strategy: default path takes literal current code (same calls,
endpoints, order, eager PID generation, dead random() preserved); non-default
θ is a different scenario under theta_hash, historical seeds comparable only
at θ₀. Regression gate: golden hashes (hostnames/IPs/OS/services/PIDs/sessions/
phases/initial obs + Sleep trace) at steps {100,400} — precondition of merge.
Manifest: canonical-JSON theta_hash (θ+version+steps only), realized tallies
from generated Scenario, reset_index (seed alone doesn't identify episode),
config_block assigned by Evaluation (CB disjointness checked over ledger).
Blue consumer duty: loud capacity assertion (user_hi>10 / server_hi>6 must
raise naming the bound — never truncate), theta_hash in run manifests.
Decision for Environment: (a) P0 only [RECOMMENDED] or (b) P0+P1. Rollout:
P0 additive on environment/scenario-config → Blue assertion + Red provenance +
Eval ledger → P1 follow-up citing G0.

### Z3 — Snapshot API + counter-keyed RNG design
Audit: ONE aliased generator everywhere (State.hosts IS scenario.hosts;
_create_agents rebinds all agents; msg_space too); draw order per step =
NPC get_action → shuffle → executions with variable conditional counts ⇒
stream-CRN decay is structural. Consumer map by purpose (scenario/red/green/
reliability/exploit/action-internal) in lane report. Breaks: PCG64 Lock
deepcopy behaviour (test item; fallback = bit_generator.state restore),
logger FileHandlers (rebuild), LLM opener (re-instantiate), wrapper trackers
OUTSIDE env object (snapshot at wrapper level or contract excludes them —
recommend wrapper-level supported path). No-set-seed reset continues stream
(history-dependent episodes).
Design: Layer-1 per-purpose Philox streams spawned at reset(seed) (stops
cross-purpose desync); Layer-2 counter-keyed draws u=f(purpose,tick,agent,
action,host,ordinal) packed into Philox counter words (logical identity ⇒
CRN survives divergent draw counts). Dual-mode rng_mode ∈ {legacy-v1 bit-exact,
keyed-v2} recorded in manifests/ledger (suite-legacy1 vs suite-keyed2, never
pooled); v2 requires re-baselining Sleep/heuristic (hours). Snapshot contract:
atomic whole-env deepcopy (never component-wise), deepcopy on capture AND
install, pending actions+0025 remaining ticks explicitly included, logger
rebuilt, torch policy state caller-owned, τ tests at {0,50,199,399} +
independence + wall-time ≤1s budget + file/LLM failure probes.
Decision rule: measure legacy ρ_eff(τ≥100) on branched pairs first —
≥0.55 defer Layer-2; ≤0.55 adopt keyed-v2 at contract freeze (2-4 days,
~25-30 files mostly 1-3 lines; ρ 0.48→0.65 planning figure ⇒ ~33% fewer
pairs; 0.8 bound ⇒ 62% but NOT claimed achievable — monotonicity violated).

### Z4 — Reward-machine-optimal priorities (see headline)
Corrections to Y1: OT granted to ALL hosts in operational subnets (user+
server+router ⇒ "operational non-OT" empty cell; real distinction OT-active
vs spent); LWF −10 only on operational USER hosts (Green agents user-only);
phishing hazard = (1/3)(1−P_fail)·0.01 (failure returns before phishing roll);
Discovery R reward-silent (C2). Derived Δ_i with event rates; remediation
queue should use ρ_R ordering too (current tracker order = free improvement).
Restore timing: OT-active hot strongly +; OT-inactive non-user NEGATIVE
(pays −1 to re-arm opponent's one-shot; deliberate delay past horizon saves
−1 in cold phases); user degraded k≥2 almost always +. Scan value discounted
by phishing share π_ph on user hosts (unmeasured — measure from route labels).
Gate: X1 funnel — replay screen (kill-only until calibrated) → branching
(scripted Red, ≤8 disagreement pts) → success = paired Δ > max(calibration
error, 2SE), no significant loss other regime; kill = Kendall τ≥0.9 with
Lancer ordering (constants already near-optimal — closes tuning question).
Quirks banked: ASF dead channel; post-Impact safety window; degraded hosts
spawn LESS phishing; contractor p1/p2 reward-zero (shadow decides).

### Z5 — Drift-triggered generations
Statistic: stratified GLR on predictive LLRs (action-conditioned), SR/
e-detector accumulator with MIXTURE over regimes (hard max breaks martingale),
ARL₀≥B (Shin–Ramdas–Rinaldo e-detectors arXiv:2203.03532 — correct lineage;
Waudby-Smith–Ramdas attribution in earlier docs is WRONG, do not propagate).
Delay ≈ log B / D_ep ⇒ ≤2 episodes at ARL20 needs D_ep≥1.5 nats/ep.
Attribution: θ-change ⇒ re-baseline never fire; π-change ⇒ confounded
(stratify + paired probe episode; simultaneous switch = non-identified,
monitor must SAY unattributed). Economics: B* = C·D/(λΔ), Δ≈25pts/ep
(specialist evaporation Finite→Discovery, NOT regime difficulty); B* lands
hundreds–thousands ⇒ honest role = detecting UNINTENDED mismatch, not
replacing schedule. Gate: splice-replay ROC + policy-change negative controls
(stratified stat must NOT fire); pass = delay≤2 @ ≤1 false/20 + clean controls;
<100 null eps ⇒ "inconclusive" not pass. Integration: Eval-owned monitor,
TRIGGER_PROPOSED only — never auto-allocates seeds/freezes/launches; manifest
records statistic version, B, ÂRL, posterior, D̂_ep, attribution state, hashes.

### Z6 — Adversarial Red search (see headline)
Random+MAP-Elites mutation chosen over CMA/BO (categorical space, map
estimand, noisy-CMA SNR problems); fitness = CRN-paired Δ vs baseline config
(same seeds both arms, baseline reused per block); per-generation fresh screen
blocks, elites never carry scores across blocks; confirm ≤3-4 niches on
untouched seeds (selection bias lives in search numbers, labelled BIASED).
Pilot ≤600 eps: Gen-A 40cfg×4 (=164) → mini-confirm 20 seeds (80) → KILL if
best harm <20 → Gen-B 24×4 (100) → final confirm 48 seeds (192) + reserve 64.
Confirmed niches feed next Lane-D pool capped 30-50% slots (arms-race brake).
σ_Δ re-measured on pilot ⇒ recompute §3 numbers pre-claim.

## Updated master queue (post-wave-5)

Entry (no ledger seeds):
1. Env deepcopy determinism test (Z3 §3b spec) — Rohit. Blocks branching.
2. ρ_eff(τ) measurement on branched pairs — decides Z3 keyed-v2 at freeze.
3. Unified logger + ε-propensity (waves 2-4 spec) — Esther+Sourav.
4. X2 estimator recovery test; Y1 cross-checks on first logged episodes.

Proposals to file (Environment, via coordination):
5. Z2 ScenarioConfig P0 + manifest v1 (+ golden-hash gate).
6. Z3 snapshot API + dual-mode RNG (decision after #2).

Gates (log-replay, X1-screen-grade unless prediction-only):
7. G-W3 calibration, G-W4 CRC transport, Z1 fingerprint gate, Z5 splice gate,
   Y2 PU gate, Y3 invariance map, X3 oracle-headroom, G0 config factorial.
8. X1 replay calibration (certifies screens) → Z4 branching confirmation.

Simulator campaigns (X4-powered, fresh blocks):
9. G0→(if kill) CB-TRAIN DR prerequisite; Lane-C CMA pilot (X6 racing,
   Gen-0 kill switch); Lane-D pool v2 + league experiment; Z6 adversarial
   audit pilot (≤600 eps, δ≈120 resolution); OP3-rewrite on unified logs;
   switching protocol (needs Z1 posterior + D pool switch configs);
   R6 retention (needs gen-2; gen-1 verdict still owed, D14).

Standing rules: MDE printed with every effect; replay wins never quoted as
improvements; confirm blocks single-use; no auto-seed-spend triggers (Z5).
