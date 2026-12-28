# Layer-1 wave 3 — closing the doubts wave 2 opened (2026-12-16)

Owner: Sourav. Six parallel lanes, each assigned a specific unresolved doubt
from waves 1–2 (`layer1-parallel-search-20261216.md`,
`layer1-wave2-niche-20261216.md`). Spot-checks by Sourav (fetched this
session): Talts et al. arXiv:1804.06788 ✓, Neggatu et al. arXiv:2503.12222
(AAMAS 2025) ✓, Agarwal et al. arXiv:2108.13264 ✓. X2 additionally closed
wave 2's Prinster loose end: "Conformal Policy Control" arXiv:2603.02196v4,
ICML 2026 — verified for external citation. X6 closed wave 1's ACAC loose end
from official code (`LGAI-Research/acac`, `_get_gae`): squeezed macro-decision
GAE, `δk = rk + γ^{Δk}V(next) − V(prev)`, `Ak = δk + γ^{Δk}λA(k+1)` — one
γ^Δ per macro-decision, NOT per micro-step. Wave-1 Lane B's spec stands.

**UNVERIFIED — do not cite:** X3 referenced "arXiv:2611.14068 (Nov 2026 audit,
discarded Restores charged)" — not fetched to a primary page; treated as
unverified in this synthesis. The underlying local fact (actions asserted
while busy are discarded) is in our own wrapper audits; the reward-charge
claim needs local verification before use.

## Headline: wave 3 invalidates parts of wave 2's gate queue — by design

Two lanes (X1, X4) turned their scepticism on the earlier waves' own
evaluation machinery, and both found load-bearing problems:

1. **X1: fixed-trajectory replay gates (W1/W2/W5 as specified) are biased
   with unsignable net direction**, because changing an action changes later
   evidence and Red's FSM path (`_session_removal_state_change`). Replay is
   legitimate only (i) for non-interventional prediction tasks (W3 belief
   calibration, W4 conformal transport — exempt, gates stand), or (ii) as a
   kill-only screen after passing a replay-vs-simulator calibration (§X1).
   Deterministic logging additionally voids all IPS/DR (π_b ∈ {0,1}); at
   H=400 even ε-randomised sequential DR has vanishing ESS
   (0.99^400 ≈ 0.018). MAGIC's correct ID is arXiv:1604.00923 — wave-1/2 docs
   citing 1601.01895 for MAGIC would be wrong (checked: ours do not).
2. **X4: our standard designs were never powered for the effects chased.**
   At measured paired σ_d≈282: δ=10 needs ~7,000 pairs/regime; δ=40 needs
   ~490. A 32-seed×5-RNG design has MDE ≈66–88. The dev-win→held-out-null
   graveyard is exactly what underpowered selection produces. This does not
   prove past effects are zero — it proves those screens could not have
   distinguished 0 from +40.

Consequence: every wave-1/2 "success ≥ +X" bar must be re-read against X4's
MDE table, and every confirmation claim must use X1's funnel
(screen→branch→paired A/B) with X4's sequential-validity protocol. The
revised queue is at the end.

## Per-lane verdicts

### X1 — Counterfactual gate validity
- Verified: Li et al. replay (arXiv:1003.5956, needs uniform logging + no
  carryover — both fail here); Precup et al. IS (needs soft π_b); sequential
  DR Jiang–Li (arXiv:1511.03722, cumulative-product variance); MAGIC
  (arXiv:1604.00923, escapes only by truncating to model = bias back in);
  Glasserman–Yao CRN guarantees need monotonicity CAGE4 violates (Remove
  pre-empts Red plans) — measure ρ, never assume.
- Bias direction for replay: biased TOWARD the logging policy (survivorship).
  W1-specific: a *more conservative* candidate looks artificially good
  (false-Restore drops real, delayed-Remove cost understated because logged
  timelines already contain the logger's earlier removals).
- Branching (scripted Red): feasible in principle — ONE atomic deepcopy of
  whole `CC4MARLEnv` (alias graph: State.hosts IS scenario.hosts; never
  deepcopy components separately). No checkpoint API exists in CybORG.
  Single shared RNG stream (controller `_create_agents` rebinds all agents to
  the same generator) ⇒ stream-CRN without synchronisation: unbiased,
  ρ decays after divergence — measure ρ(τ-lag); if ≈0 by ~20 steps, drop
  branching for paired A/B. LLM Red: not deepcopyable (urllib opener) and
  not coupleable — re-instantiate per branch, independent draws, or exclude
  from Stage 2. Cost: ≤8 disagreement-point branches/episode ≈70 s/episode.
- Calibration entry ticket (~30 min, before trusting any replay): replay of
  logger itself must reproduce logged returns exactly; then 4 known variants
  (guard 80→40, 80→160, never-Restore, Remove-needs-2×CONFIRMED) — replay
  Δ vs fresh paired-simulator Δ on 24 seeds. Certify as screen iff sign
  agreement on all |Δ|>2SE variants, |error| ≤ max(0.25|Δ|,1SE) on ≥3/4,
  Spearman ≥0.8. Any sign flip ⇒ kill-only screen forever. Per-regime.
- Environment prerequisite (~1h, no seeds): deepcopy determinism test
  (checkpoint, step both copies 50 ticks identical actions ⇒ identical obs/
  rewards; diverge ⇒ independence; measure deepcopy wall-time; confirm no
  pygame display handle). True synchronised CRN needs per-purpose RNG
  streams = shared-contract refactor, out of gate scope.

### X2 — Estimation toolkit (fit e, hazards, costs honestly)
- Principle: privileged panel labels (per-tick true state) for FITTING on
  training episodes; deployment on Blue obs only. Template: Kalbfleisch–
  Lawless 1985 (panel CTMC likelihood, embeddability/aliasing warning — for
  large gaps only stationary mix π is estimable) + Jackson `msm` (hidden-
  Markov extension, piecewise covariates zone×phase).
- Key MNAR resolution: scan choice is deterministic in Blue-visible history,
  so conditional on true state X, e_{x,y} is estimable from scanned hosts
  with NO weighting; but positivity fails (π∈{0,1}) ⇒ no IPW extrapolation
  to unscanned hosts — CTMC propagation carries that load. Blue-only EM
  (Allman–Matias–Rhodes identifiability needs regular consecutive obs —
  fails literally here) = cross-check only, multi-start, permutation-checked.
- Per-parameter spec (counting estimators + bounds) in lane report; precision
  arithmetic: e_{0,CONF} to ±0.02 needs N0≈188 (p=.02) to 2,401 (p=.5) clean
  scans; 0 events in 300 ⇒ p<0.01 (rule of three). Hazards: ±20% needs ~96
  events PER zone×phase×regime cell — **this, not scan count, binds W3's
  per-regime Q**. Cells <30 events ⇒ report Manski bounds, not points.
- Validate-the-estimator: synthetic recovery test (≥200 replicates, known
  params, MNAR by construction) BEFORE trusting any real fit; tolerances
  |ê0−e0|≤0.02, |ê1−e1|≤0.05, λ̂/λ within 20%, 95% CI coverage 90–97%.
  Fail = stop. Catches completion-tick state-timing bugs real data cannot.
- FIRST cheap step: clean-row e_{0,·} + VERIFY/UNKNOWN likelihood ratios
  (N0≥300 likely in a handful of episodes). Kills W1 if e_{0,CONF} upper CI
  <0.005 AND LR_VERIFY, LR_UNK ∈[0.8,1.25]; justifies W1 if e_{0,CONF}≥0.02
  OR LR_VERIFY ≥2 / ≤0.5 excluding 1.

### X3 — Online expert switching (Hedge/Fixed-Share over variants)
- Bounds vacuous at our horizon: segment-level EXP3 (T=8,K=4): bound 13.3 vs
  max loss 8. Only per-tick FULL-INFORMATION Fixed-Share is non-vacuous
  (16.2/400) — but Blue has neither full-info counterfactual losses (playing
  E1 changes the state E2 faces; oblivious-adversary assumption fails) nor
  undelayed feedback (135/400 ticks reward-free). Cite bounds as design
  motivation only, never evidence.
- Defensible form: belief-hinted (W1 posterior as prior/hint — Bhaskara–
  Munagala framework), segment-level (≈67-tick phase-aligned segments, T=6),
  guard UNSWITCHABLE floor, experts as stateless rankings over shared state
  (private-memory experts make switches cold restarts), switches only at
  segment epochs with pending queue surviving (drain/handover). Fixed-share
  α*≈0.20 at T=6,S=1 — "tracking" at this scale mostly means aggressive
  forgetting; diagnostic, not a detail.
- Gate BEFORE building anything: oracle-headroom screen on existing paired
  per-expert logs (optimistic upper bound; if upper CI ≤0, X3 closes — the
  optimistic bias is fine for a kill gate). Then paired-seed simulator A/B
  vs PRE-REGISTERED best-fixed expert; kill = upper 95% CI ≤0.

### X4 — Evaluation power & sequential validity
- MDE (80% power) of standard designs at σ_w=280: 16×2 → 144–170; 24×3 →
  98–123; 32×5 → 67–88 (σ_b=20–50). Even σ_b=0: 149/99/66. Algorithm-level
  δ=10 needs 49–785 training RNGs unless σ_b≤15. **Purchasable claim =
  artifact-level only** (this frozen checkpoint vs guard, per regime);
  algorithm claims over R RNGs are descriptive with MDE printed.
- Variance reduction, honestly quantified: CRN already buys ρ≈0.48 (factor
  ~2, in σ_d=282); CUPED on the DIFFERENCE (shared-covariate terms cancel
  arm-wise — valid object is D's covariate, ρ_{D,Sleep} plausibly 0.2–0.5 ⇒
  4–25% variance cut); difficulty stratification similar. Combined realistic
  σ_d≈250. **No menu item plausibly delivers σ_d≤100** — size designs
  accordingly. CRN must use per-purpose synchronised/counter-keyed streams;
  measure ρ̂ per contrast, abandon if ≤0. FiniteStateRed may have no Red
  stream to couple (deterministic given obs) — coupling decays after divergence.
- Sequential protocol: pick ONE pre-registered regime — (A) alpha-spending
  (Lan–DeMets OBF: 2-look z=2.78/1.97; screen+confirm = one design, α spent
  jointly) or (B) e-value/CS monitoring (valid at any stopping via Ville;
  confirm-block release gated on pre-set rule, not e-crossing). 5 unadjusted
  looks → Type I ≈0.14. Multiplicity: 6 cells highlighted-best ⇒ FWER 26.5%;
  Holm (×1.54 n) for "wins somewhere" vs intersection–union (no penalty, but
  power = product) for "wins in both" — decide BEFORE data.
- Definitive δ=10 design (artifact): pilot-estimate σ_d^eff first; if >200,
  δ=10 needs >3,140 pairs/regime ⇒ raise δ to 20 or report MDE only. At
  σ_d^eff=150: 1,800 pairs/regime ≈ 52.8h serial (7,200 arm-eps + 3,600 Sleep
  CUPED covariate eps). Secondary: R=12 RNGs × 64 shared seeds, MDE≈40,
  labelled non-confirmatory. Analysis: hierarchical bootstrap (RNG clusters)
  secondary; artifact paired CI primary, labelled as such. (OBF boundary
  values via fetched secondary tables — originals not fetched; recompute
  from spending function at prereg time.)

### X5 — Topology inference & zone concentration (code-grounded)
- FACT (from simulator code): Blue obs exposes zone membership (hostname
  prefix + Interface CIDR), host type INCLUDING router (hostname suffix +
  persistently zero processes/files), counts, and own-host connection
  endpoints (Monitor/Analyse process connections, own-IP-mapped). It never
  exposes adjacency, NACLs, inter-zone edges, allowed pairs, or other
  agents' hosts. `State.link_diagram` is privileged.
- Inter-zone topology is STRUCTURALLY UNIDENTIFIABLE for one agent (never
  jointly observes both endpoints; no probe action; tomography conditions
  fail). Intra-subnet router-star is a fixed public-code prior, not
  inference — declare it as such. Honest Environment proposal: expose
  subnet_id + host_type one-hots derived from EXISTING obs keys (zero new
  information; fixes NN blindness) and/or timestamped observed-connections
  adjacency (own-mapped, else external bucket). True data_links exposure =
  redefinition of observability = coordination proposal, never "inference."
- Zone-concentration detector: allocation-conditioned Bernoulli scan LLR on
  FIRST-POSITIVE host-epochs (raw positive scans mechanically fake
  concentration under adaptive re-scanning), offset null q_i (host type ×
  time-since-scan × tracker state) or CUSUM, permutation calibration
  preserving allocation (ARL ≤1 alarm/episode). Gate: causal computation vs
  privileged future compromises (eval labels), success AUC≥0.70 AND ≥naive
  +0.05, lead ≥10 ticks, agent_4 reported separately (pooled pass driven by
  single-zone agents 0–3 does not validate "which zone" claims).

### X6 — Simulator-efficient selection (racing/multifidelity)
- 100-step rung is USELESS (first reward ~135; phases 134/133/133 — return
  ≈ pure noise; keep only as crash smoke). 200-step covers phase 0 + ~65
  ticks of phase 1 — elimination-only with generous δ, never ranking.
  Discovery-only is an ANTI-screen (cannot punish broken policies).
  ρ(Disc,Finite) not derivable from current logs (no paired per-candidate
  table) — Gen-0 calibration must measure it.
- Racing-inside-CMA-ES (F-Race lineage + ICML'09 racing-CMA precedent):
  regime-balanced rungs at EVERY rung, CI-based elimination vs rung incumbent
  (never raw-rank halving), CRN pairing with measured ρ (drop if ≤0.05),
  OCBA top-ups, empirical-Bayes shrinkage of fitness, seed-block ledger
  (blocks single-purpose; confirm block sealed/single-use; only confirm
  numbers are claims). Costed: 8 gens ≈1,184 eq-episodes ≈5.8h serial
  (vs 1,216 full-fidelity fallback — racing buys error control, not raw
  savings, against an already-cheap screen).
- Gen-0 kill switch: Spearman ρ(rung1 ranks, full-fidelity ranks) and
  ρ(Disc,Finite) over ≥12 calibration candidates; either ρ<0.5 (or lower CI
  <0.2) ⇒ abandon ladder, pay full fidelity. ρ∈[0.5,0.7] ⇒ drop rung 1.

## Revised master gate queue (waves 1–3 stacked, X1/X4-corrected)

Entry conditions first (no seeds spent):
1. **Env deepcopy determinism test** (X1 §5) — Rohit. Blocks all branching.
2. **Unified logger** (wave-2 spec) + ε-randomised propensity logging
   (W6/X1: buys IPS identifiability later; deterministic until then) —
   Esther (D2) + Sourav.
3. **Estimator recovery test** (X2 §3) before any parameter is trusted.

Log-replay gates (non-interventional — honest today):
4. **G-W3** belief calibration replay (both regimes, never-scanned stratum).
5. **G-W4** cross-regime CRC transport.
6. **G-W5-replay-screen only**: guard sweep as screen, bias direction stated,
   paired with calibration error — a win nominates NOTHING until step 8.
7. **X2 first estimate**: e_{0,·} clean row + LR_VERIFY/UNK (decides W1's fate).

Calibration + screens:
8. **X1 replay calibration** (4 known variants, 24 seeds, per regime) —
   certifies or demotes all replay screens. ~15 min on 4 cores/variant set.
9. **X6 Gen-0 correlation check** (12 candidates × fidelities/regimes) —
   decides racing ladder vs full fidelity for Lane-C pilot.
10. **X3 oracle-headroom screen** (existing paired per-expert logs) — decides
    whether expert switching exists at all.

Simulator confirmation (fresh ledger seeds, X4-powered, OBF/e-value protocol):
11. **W1/W2/W5 survivors** via sparse branching (scripted Red, ≤8 branches/ep)
    → paired A/B finalists. Quote improvements ONLY from this stage.
12. **Wave-1 queue unchanged in substance**: CMA-ES Stage-1 pilot (now
    X6-racing budget, Gen-0-gated), Red pool v2 (~550 eps/gen), OP3-rewrite
    on unified logs, switching-belief protocol (needs W3 belief + pool
    switch configs), R6 retention (needs gen-2). All sized by X4: artifact
    claims at δ=20–40 are purchasable; δ=10 algorithm claims are not —
    pre-register MDEs and report them.

Standing rule from X4, to apply retroactively in every status doc:
**every reported effect carries its design's MDE; "win" language requires
the CI to exclude 0 under the pre-registered sequential protocol.**
