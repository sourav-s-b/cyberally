# Layer-1 wave 4 — code-analytic parameters & structural reinterpretations (2026-12-16)

Owner: Sourav. Six lanes: Y1 code-analytic derivation (read-only simulator
audit), Y2 PU learning, Y3 invariant features, Y4 Stackelberg allocation,
Y5 distributed consensus, Y6 scenario-generator randomization. Y1's two most
load-bearing claims spot-checked locally by Sourav: `detection_hit` UNKNOWN-file
rule at `blue/core/masking.py:15` ✓, `BlueRewardMachine.get_phase_rewards` ✓,
`cmd.*` planting in `ExploitAction.py:231` ✓.

## Headline: Y1 changes the wave-2/3 modelling basis

Reading the simulator source determines most of what waves 2–3 planned to FIT.
Several wave-2 assumptions are contradicted by code and must be rebuilt:

1. **Emission is degenerate and file-flag-driven, not a fitted matrix.**
   Clean hosts have zero files, so `e_{C,CONF}=0` exactly. Every successful
   exploit plants `cmd.{sh,exe}` (density 0.9, unsigned → UNKNOWN file type →
   CONFIRMED); every successful escalation plants `escalate.*` likewise.
   Therefore: root-compromised ⇒ P(CONFIRMED)=1; exploit-route user ⇒ 1;
   **phishing/abstract-route user ⇒ 0** (PhishingEmail plants no file — the
   only invisible compromise class, fed by a Green-agent background hazard
   λ_phish ≈ (1/3)(0.01) ≈ 0.00333/tick/user-host that waves 2–3 missed).
   Latent state must be augmented with (file-flag, acquisition-route) or
   split C into C_never / C_post-Remove. Fit-only residue: the exploit-vs-
   phishing mixture weight (countable from privileged route labels, not EM).
2. **VERIFY is not an emission.** Per-scan outcome is binary {CONFIRMED,
   empty}; UNKNOWN is a tracker state after 2 consecutive empty scans;
   VERIFY is emitted post-remediation by the tracker. Wave-3 X2's "LR_VERIFY
   kill/justify" first step is VACUOUS — replace with route-mixture estimation.
3. **There is no per-tick compromise bill c_p.** Reward pays only on events:
   RIA (Red Impact/GR: requires root + active OTService on operational host;
   table values −1…−10 by zone×phase in `BlueRewardMachine`), LWF (failed
   GreenLocalWork: reliability draw vs service reliability; DegradeServices
   −20/hit), ASF (with a code bug: bound-method truthiness at
   `GreenAccessService.py:176` means degradation never causes ASF failures).
   A root host Red never Impacts costs ~0. W1's delay cost must be rebuilt as
   event-rate × table — urgency becomes HOST-TYPE dependent (operational+OT
   hosts expensive; root elsewhere cheap until Red acts). This also lowers the
   Restore bar (next point).
4. **False-Restore penalty F = 1, constant.** Restore costs exactly −1
   (`Restore.cost`), resets services to reliability-100 backup, triggers no
   LWF. Wave-2's zone/phase-varying F_{h,p} does not exist. α_S = 1 for all
   acquired sessions/files (except contractor-starter privileged-label
   resurrection, emission still empty). α_R is conditional-determined:
   1 if exploit-session pid was Monitored (0.95 generic / 1.0 SSH), 0 for
   root procs, 0 for phishing-abstract sessions; files NEVER deleted ⇒
   post-Remove re-Analyse is CONFIRMED w.p. 1 until Restore — the heuristic's
   Remove→Restore escalation is forced by code, not a design choice.
5. Hazards remain fit-only as MARGINALS over Red's private FSM state and
   known-port sets: λ,α closed forms given Red-internal state
   (base FSM vs Discovery weighted/server-biased matrices quoted in lane;
   exploit σ ∈ [~0.17,1], =1 iff SSH-only known — selector bug excludes top
   choice; escalation success = 1 on Linux). Post-Remove λ drops (Red FSM
   resets host to KD) — policy-dependence confirmed at code level (X1).

Y3 independently converged: binary artefact indicators
`[n_unknown_files>0]`, `[max_density≥0.9]` are simulator-hardcoded effects ⇒
emission-invariant; counts/external-connections/root-session are tempo/route/
stage correlates that should break across regimes. Transportable object =
emission/LR per stage, never P(Y|F) (base rates move). IRM explicitly NOT
recommended (Rosenfeld/Kamath vacuity); explicit subset testing on 10 hand
features + non-invariance map as deliverable either way.

## Other lanes

### Y2 — PU learning (detector labels are contaminated negatives)
Supervised training learns g(x)=P(CONFIRMED|x), shrunk exactly on stealthy
compromises — consistent with "PR-AUC up, return null." Corrections verified:
Elkan–Noto g/c scaling, unbiased PU risk (du Plessis), nnPU (Kiryo),
SAR-EM (Bekker–Davis), Kato partial identification (ranking only under SAR).
Our mechanism is SAR-with-SNAR-component (scan factor × emission factor),
degenerate under deterministic sweep ⇒ ε-randomised propensity logging turns
assumption into measurement (already in unified-logger plan). Y1 caveat:
post-Remove CONFIRMED on now-clean hosts are FALSE positives vs privileged
label — PU positive set must exclude post-Remove hosts or augment state.
Gate: PU arms vs supervised, episode-split, Brier/calibration PRIMARY,
cross-regime both directions; success = cross-regime AUC drop ≤½ supervised's
AND cross-regime Brier −10%; kill = π̂ off >2× privileged π.

### Y4 — Stackelberg allocation (W5 = SSE minus best-response constraints)
Per-agent capacity (zone-locked, untransferable) ⇒ five coupled commitment
problems, not one simplex; equilibrium equalizes attacker utility across
(zone×phase) cells = deterrence-valued coverage, possibly sacrificing cells.
Coincidence result: exogenous attacker ⇒ water-filling = W5 scaled thresholds;
commitment dominates only if Red actually observes posture (η small — the
load-bearing unknown) and best-responds (LLM planner does neither cleanly →
quantal response; Finite budget ⇒ Blotto flavour). Gate: τ_SSE vs τ_W5 within
calibration error ⇒ game adds nothing, keep W5. Replay screens are biased
AGAINST SSE (deterrence invisible in frozen Red streams) — pass licenses A/B.

### Y5 — Distributed consensus (banked maths, likely-killed gate)
n=5: topology free (star worst-case ~21 ticks = 5% of episode; origin-tagged
tables ~1 tick post-delivery); bytes trivial (≤2.4KB/episode at δ=0.01; headers
dominate, trigger rate is the only lever); binding constraint is VALUE.
Origin-tagged cavity discipline (exclude own evidence by construction; natural-
parameter fusion with correlation discount ρ) fixes data-incest double-counting.
Expected benefit 0–5 ticks detection lag, 0 credible (agent_4 already spans
3 zones; simultaneous Red pressure ⇒ τ_lead≈0). Gate kill: <2 ticks at every
(δ,ρ). Transferable to lab scale where n and τ_lead grow; deck promise must be
reworded to a measurable dissemination claim, re-gated at that scale.

### Y6 — Scenario-generator randomization (config is an axis nobody tested)
Code audit: unseen seeds_draw_ host counts U{3..10}×U{1..6} but template,
phase split (equal thirds), NACLs, router topology are FIXED constants with
no override points; `prob_vuln_proc_occurs=1.0` ⇒ RFI/Haraka paths DEAD
(never fire — don't build on them); Red params live outside ESG (Lane D
orthogonal). CAGE4's own constant-size experiment flipped rankings.
Gate G0 (no training, ~320 eps): host-count factorial {3,10}×{1,6} × ≥4
policies; kill/major-finding = top-1 flip OR ρ<0.8 OR anchor-normalized swing
>25% (raw return variation alone doesn't count — mechanical confound).
Hooks needed (Environment P0/P1/P2): count ranges, phase-length tuple,
service/OS/bandwidth axes, NACL/allowed-pairs with reachability validation;
wrapper capacity audit (>10 users breaks BlueFlatWrapper indexing).
Config blocks CB-TRAIN/ID/OOD/TWIN disjoint in θ-space + scenario manifest
with REALIZED θ (ranges ≠ draws). Sim2sim leg: SIMPLER-style pairing +
MMRV supplement to Spearman; κ≥0.6/ρ≥0.8/no-top1-flip = decision-faithful
(lab conventions, extended from wave-1 F).

## Corrections to propagate into wave-2/3 designs (errata)

- **W1**: rebuild cost model event-driven (RIA/LWF event rates × exact table;
  F=1); host-type urgency (OT-operational ≫ generic root). Two-bar structure
  survives; bar VALUES change, Restore bar drops in most cells.
- **W3**: latent state += file-flag × route; emission FIXED from code (no
  fitting, no LR_VERIFY); per-regime Q marginals still fit (X2 counting on
  privileged panel; event-starvation bounds apply). Gate unchanged in form,
  baselines now include code-derived emission.
- **X2 first step** replaced: estimate route mixture (exploit vs phishing
  share of U) + marginal hazards; e-row estimation deleted.
- **W4/Y2**: PU positive set excludes post-Remove file-carrying hosts
  (state-augmented), or P is contaminated by construction.
- **W2**: index urgency weights become event-rate×table (OT hosts dominate);
  late-scan truncation argument unchanged.
- **Y3**: binary artefacts are the frozen emission channels; counts/route/
  stage features per-regime or dropped (map decides).

## Revised queue additions

- **Y1 cross-checks on first unified-log episodes** (any failure falsifies
  code reading): e_{C,CONF}=0/N never-infected; post-Remove re-Analyse
  CONFIRMED rate =1.00; phishing hosts CONFIRMED=0 pre-escalation; zero
  VERIFY Analyse outcomes; every Restore −1; RIA only root+OT operational.
- **G0 config-sensitivity audit** (~320 eps, existing policies) — run BEFORE
  any DR investment; if config flips rankings, CB-TRAIN randomization becomes
  prerequisite for all training claims (incl. wave-1 CMA pilot: genome fitness
  across randomized configs or it overfits default config).
- **Y4/Y5 gates** as specified (both likely-kill, cheap); **Y2/Y3 gates** ride
  the same unified logs + X2 estimators.

Net: wave 4 shrank the fitting problem to marginal hazards + route mixture,
corrected the cost model W1/W2/Y4 consume, and added configuration as a
first-class generalization axis. The remaining unknowns are now mostly
*measurements on logs that don't exist yet* — the unified logger is the
critical path for waves 2, 3, and 4 alike.
