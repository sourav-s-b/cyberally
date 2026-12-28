# CyberAlly — Project Brief for External Review (2026-12-16)

**Audience:** an external reviewer (Claude on the web) with no access to this
repository. This brief is self-contained: project structure, honest current
results, and a condensed history of all research to date. It is meant to be
read together with the five wave documents listed in §8. All numbers below
were produced by running code in this workspace; targets from the original
review deck are explicitly separated from measured results (§5).

---

## 1. What the project is

CyberAlly is a student-team research project (4 people) building and honestly
evaluating a **simulation-based autonomous cyber-defence system** on **CAGE4**
(CybORG-based multi-agent cyber defence benchmark): a Blue defender team must
detect and remediate a simulated Red attacker across an enterprise network,
using only defender-visible observations.

Reference frame from the official CAGE4 study (Kiely et al., AAAI-25 workshop):
top heuristic submissions scored ≈ −113…−142 (base scenario, 100 episodes ×
500 steps, FiniteStateRed) while the best MARL entry scored ≈ −193. **No RL
submission beat the top scripted heuristics.** Our programme has reproduced
that pattern locally, repeatedly (see §4).

The original project deck ("the Zeroth deck") promised, among other things:
RL Blue agents beating heuristics, LLM-driven Red mutation / zero-day
discovery, sub-100 ms actions, MTTR < 5 s, >90% false-positive reduction,
Docker/eBPF containment, federated MARL, and demonstrated Blue–Red
co-evolution. **None of these is an achieved result.** A tiered feasibility
audit (`docs/plans/layer1-feasibility-task-list.md`) reclassified them:
Tier 1 doable engineering, Tier 2 integration work, Tier 3 open research
(R1–R13), Tier 4 to reword/drop. The research waves summarised in §6–§7 all
serve Tier 3.

**Three-layer architecture (settled design, not yet built beyond layer 1):**
(1) CAGE4 simulator — train RL here; (2) a simulated app-layer "twin" of a
real lab (OWASP Juice Shop shape, hand-coded state machine on an unmerged
branch — must have ground-truth flags stripped from Blue observations before
any training); (3) a real isolated Docker lab — demonstrate and measure real
seconds/false alarms. `cage-challenge-4/` stays pristine upstream; one shared
observation/action/log contract (`docs/contracts.md`, still *proposed*) is
intended to span layers. CAGE4-trained weights do **not** transfer between
layers (different observations/actions/timescales) — expected negative,
measured as R10 when the lab exists.

## 2. Team and ownership

| Person | Lane | Owns |
|---|---|---|
| Sourav | Blue + RL research | `blue/` (core, policies, training, XAI), evolution pilot |
| Rohit | Environment / real lab | `environment/`, runtime packaging, ESG/simulator seam |
| Abhinav | Red + co-evolution | `red/`, attacker configs, Red-side generation |
| Esther | Evaluation / loop / audit | `loop_eval/`, metrics, seed ledger, SIEM/XAI reporting |

Hard rules (AGENTS.md): only Blue-visible observations enter actors/masks;
privileged simulator state only as separated evaluation labels; a successful
`Remove` does **not** prove a host clean (record completion, observed
verification, and privileged truth as distinct facts); Sleep/random/strong-
heuristic baselines mandatory before any RL claim; training/dev/confirm seed
blocks separated (confirm blocks open only past pre-registered gates);
on-policy retraining must use fresh rollouts (no naive replay); weights/logs
outside Git, manifests inside.

## 3. Repository structure (as of 2026-12-16)

```
cyberally/
├── AGENTS.md                  # governing rules (read first in-repo)
├── cage-challenge-4/          # PRISTINE upstream CybORG/CAGE4 (154 files, unmodified)
├── blue/                      # Sourav: Blue agent
│   ├── core/                  # wrapper.py (5-agent env), masking.py (evidence tracker),
│   │                          # baselines.py (Sleep/random/heuristic controls), telemetry.py
│   ├── policies/              # hybrid.py Lancer-style heuristic; policy classes
│   ├── harness/               # SetActor/attention actors, planners, scorers
│   ├── training/              # MAPPO/PPO harness, BC, event-time, seed_audit, llmred_eval
│   ├── analysis/  configs/  assets/ (dashboard model bundles)
│   ├── xai.py, xai_capture.py # factual XAI (on xai branch, §4)
│   └── results/               # gitignored artifacts (many experiment dirs)
├── red/                       # Abhinav: strategy_adapter (scripted Red factory),
│                              # planned_agent/llm_agent (bounded LLM planner, Ollama),
│                              # blue_env comparison runners
├── loop_eval/                 # Esther: closed_loop.py generation driver + gate,
│                              # analysis, seed-plan validation (on xai branch)
├── environment/               # Rohit: runtime pins; owasp/ twin design on separate branch
├── frontend/                  # React+Tailwind dashboard (host graph, logs, Red/Blue traces,
│                              # SIEM NDJSON export; bundled model picker)
├── docs/
│   ├── current-state.md       # measured simulator behaviour + known traps (newest truth)
│   ├── plans/layer1-feasibility-task-list.md   # deck promises tiered T1–T4, R1–R13, 4-person plan
│   ├── research/              # ~24 pre-session research docs + 5 wave docs (§8) + this brief
│   ├── proposals/             # numbered design proposals 01–18 + experiment manifests
│   ├── status/                # role status incl. blue-session.md (3300-line lab log)
│   ├── coordination/          # cross-role proposals/reports (red factory, telemetry, seeds…)
│   └── archive/               # blue-agent-plan, handoff (historical, partly superseded)
├── scripts/  ops/  runs/  results/  third_party/  worktrees/
```

**Branch stack (important, messy):** `main` is stale (last commit Oct 27,
`926e7c3`). The living stack is
`main ← phase-one-final-review (7210506, dashboard) ← blue/xai-factual-slice (ae372c1,`
`XAI + loop_eval closed-loop driver + gen-1 freeze)`. This brief was written on
`phase-one-final-review`. Nothing has landed on `main` since Oct 27 —
integration is task D1. Unmerged inputs: `origin/environment/owasp-juice-shop`
(simulated twin design), `origin/ml-anomaly-scoring` (Esther's SIEM/metrics,
old paths), `origin/blue/telemetry-schema`. One uncommitted frontend change
and untracked user-guide PDFs exist in the working tree (preserved, not ours
to decide).

**Verification state (2026-12-16):** this checkout — foundation + dashboard +
LLM-trace + Red-planner tests 39 passed, `npm run build` passes. xai branch —
`loop_eval/tests` + `test_xai.py` 23 passed; author-recorded full suite
465 passed/9 skipped (Windows, not rerun here). Not verified: gen‑1 verdict
(outputs gitignored on author's Windows machine), OWASP-sim branch tests,
any Docker/eBPF (none exists).

## 4. Measured simulator facts (the physics everything else obeys)

From `CC4MARLEnv` + built-in Reds, masked-random unless stated:

- Joint step ≈44 ms; 400-step episode ≈18 s; parallel rollouts not yet built.
- **Blue cannot see compromise directly:** over 399 steps × 3 seeds, Blue's
  observation view showed 0 compromised hosts at every tick. Evidence arrives
  only via `Analyse` (2 ticks). `Remove` = 3 ticks, `Restore` = 5 ticks;
  per-agent one-pending-action lockout ⇒ **54–69% of agent-ticks forced Sleep**.
- Reward sparse/phased: 41% of steps nonzero; **first nonzero reward ≈ step
  135**; mission phases (134, 133, 133). A missed remediation bills the team
  every subsequent tick (actor traces show compounding to ≈−10/tick).
- Blue subnet ownership is static (agents 0–3: 1 subnet, ≤17 hosts; agent 4:
  3 subnets, ≤51 hosts). Episode host counts randomized (users 3–10, servers
  1–6 per subnet). Stock shared action head (155 actions) is ~75% permanently
  masked for small agents — per-agent bounds exist (53 actions) but stock
  EPyMARL needs the global bound.
- Reward is **event-only** (wave‑4 code audit): Red Impact on root+OT-service
  operational hosts (RIA −1…−10 by zone×phase), failed Green local work (LWF
  −1…−10, user hosts only), failed Green access (ASF — effectively bug-dead),
  Restore costs exactly −1, everything else Blue = 0. **There is no per-tick
  compromise bill.**
- Analyse emission is degenerate (wave‑4): clean hosts have no files ⇒
  P(CONFIRMED|clean-never-infected) = 0 exactly; every successful exploit
  plants a density‑0.9 unsigned `cmd.*` file and every escalation an
  `escalate.*` file, both ⇒ CONFIRMED. The only invisible compromise class is
  phishing-route user sessions (background hazard ≈0.0033/tick/user-host via
  Green work). `Remove` never deletes files ⇒ post-Remove hosts re-CONFIRM
  with probability 1 until `Restore` (which fully re-images, α_S=1).

## 5. Project results so far (honest ledger)

**Solid:** wrapper correctness (5 original defects fixed: shared reset
desync, unseeded reset, host truncation, pending-mask overwrite,
Remove⇒clean fallacy); baselines reproduced (Sleep ≈ −2267, masked random
≈ −245 on dev suite; Lancer-style + guard ≈ −78…−152 by regime);
dashboard working (local React app, LLM-Red trace, factual SIEM NDJSON
export — explicitly *not* sensor telemetry); factual XAI on xai branch
(per-decision/episode explanations from Blue-visible facts only — no MITRE,
no confidence, no invented rationale); closed-loop driver mechanics (gen
freeze → train → new/old/retention eval → paired gate → manifest;
smoke correctly *rejected*); gen‑1 cycle frozen+launched 2026‑12‑16,
**no verdict in Git yet**.

**The deployable baseline** is a clean-room heuristic (not published Lancer —
our wrapper has no decoy action): Lancer-style priority sweep + evidence-
gated remediation + age‑80 coverage guard. **No learned policy has robustly
beaten it on held-out seeds.** Key evidence:

| Experiment | Result |
|---|---|
| main32 (5 RNGs, reused dev block 8221–8252) | Lancer −79.9, guard −78.2, best RL −74.6/−74.7; predeclared superiority gate **not met** (CIs cross 0) |
| Same arms, fresh discovery seeds | +5.2 point estimate → −0.25 (dev-block reuse artefact) |
| Dec‑10 clean held-out (8417–8432, both Reds) | Fixed-0.5 blend macro −0.09 vs Lancer; learned gate +7.41 descriptive, all CIs cross 0 → **Lancer+guard remains deployable** |
| BC investigation hook in harness | **+30.25 [+24.7,+35.9] vs guard on Finite Red only** (confirmed fresh block); null Discovery/Random, loses on Random; DAgger adds nothing over BC |
| Offline RL (IQL family) | Pipeline invalid (unused target-Q, dropped final transition, unmasked extraction); best ckpt −96.0 vs round-robin −85.1 held-out. Closed |
| MAPPO/PPO fine-tunes | Diverge (−205→−1709), collapse coverage, under-remediate (23 Remove/28 Restore vs Lancer 33/64), or freeze teacher-identical. State-shaping, margin-bounded override, critic warmup all failed pre-registered gates |
| Anomaly scores as policy inputs | PR-AUC up on reused episodes; return null/negative (risk −6.6 vs zero-input, CI crosses 0) |
| Specialist hierarchy (C0 audit) | 0 coverage misses, 0 qualifying recovery/verification failures in 14 frozen episodes ⇒ **no second specialist justified**; keep rules, learn only investigation hook |
| LLM-Red evaluation (first) | Unguarded actor **−663 vs Lancer** (162/200 ticks re-analysing one router); guard worth **+776** on identical weights; guarded +113 (3 seeds, CI crosses 0); fresh‑24 +120.6 [+1.4,+239.8] but 3 seeds carry it and rows 0–42 have a lost-evaluator caveat ⇒ clean rerun owed |
| Closed-loop generations | Driver + smoke rejection only; real gen‑1 launched, verdict absent |

**Not results (deck targets, unmeasured):** <100 ms end-to-end (no benchmark
exists), MTTR <5 s (no wall-clock protocol; FP rate undefined until D11),
>90% FP reduction, Docker/eBPF containment (no code), federated MARL/K8s,
zero-day/payload mutation by LLM Red (absent; unsafe as stated), simulated
OWASP twin as a *real* lab (it is a boolean state machine on an unmerged
branch; its Blue observations leak ground-truth flags and must be stripped).

## 6. Pre-session research history (Oct–Dec, `docs/research/`)

~24 documents: two large literature sweeps (~300 + ~200 papers, existence-
checked only — many arXiv IDs later proven wrong); a feasibility audit
(Oct 3) that invalidated the IQL/FQE pipeline and identified an architectural
defect (factorized scorer's history term cancels in host-vs-host logits);
sparse-reward/shaping analysis (non-potential shaping ⇒ bonus farming;
critic-warmup retracted as noise); architecture review (keep heuristic
skeleton, learn only ordering); finite-Red diagnosis (learned residual's loss
concentrated in phase‑1 Green-work failures, Operational Zone A); harness
redesign (decision-time returns, actor/critic clip decoupling, thread-
sensitive near-tie non-reproducibility found); an Oct‑22 verified pass
(35 citations checked against primary sources, ~15 corrections, do-not-cite
list; field verdict: no published RL beats CAGE4 heuristics; OP2/OP3
pre-registrations drafted, never run). Recurring measured failure modes:
**coverage collapse/fixation, seed lottery (sd≈277–313 ≫ effects),
dev-block reuse overfitting, train/eval regime mismatch** (trained
unguarded vs Discovery, deployed guarded vs Finite/LLM-Red).

## 7. This session's research: five waves (2026-12-16, all in `docs/research/`)

Each wave = 6 parallel subagents, fetch-and-verify citation discipline
(primary pages or drop), one diagnosed failure per lane, one pre-registerable
experiment + kill criterion per lane. Spot-checks by Sourav between waves.

### Wave 1 — `layer1-parallel-search-20261216.md` (methods at our scale?)
- **Offline→online RL:** no evidence at ≤200 episodes with masks+team reward+
  partial observability; the one 200-trajectory discrete study (SAQ) favours
  plain BC. Defensible OP3 = masked CQL critic + in-sample extraction, small
  fixed budget (Sparse-Reg overfit warning); needs a new logging pass.
- **Duration-aware credit:** decision-event/SMDP accounting is correct frame
  (ACAC ICML'25 best PPO successor); reward redistribution (RUDDER/TAR²…)
  infeasible (10³–10⁴ episodes in papers, wrong reward structure). Full
  logging spec delivered.
- **Program evolution:** FunSearch-scale budgets inapplicable; EoH (2k
  queries) is the analogue; nobody rotates fitness instances — we must
  (DGM staging + rotation + single-use confirm). Stage‑1 CMA-ES pilot spec'd:
  ≤1,440 episodes, must beat *equal-compute random search*, not just frozen.
- **Co-evolution:** Red pool‑v2 spec (~550 eps/generation: random→screen vs
  frozen Blues→ACCEL-mutation→MAP-Elites); league-vs-single-Red experiment
  with random-config control and kill criterion.
- **Belief under switching:** exactly one local-history switching result
  (DynaMITE-RL, single-agent); the CAGE4 paper needs contract-illegal shared
  belief. Cheap algebraic scorer fix (bilinear slot⊙belief) before any
  transformer transplant.
- **Retention/twin/detector:** compliant retention = fresh mixture rollouts ±
  distillation (EWC must beat *mixture*, kill rule set); twin fidelity =
  outcome concordance κ + policy-ranking ρ, not log resemblance; detector
  adopted only if paired *return* lower bound > 0.

### Wave 2 — `layer1-wave2-niche-20261216.md` (derive from CAGE4 structure)
A composable stack, each with a no-training replay gate: **W3** CTMC belief
filter (3-state {clean,user,root}; VERIFY as evidence-mode; stochastic
Remove/Restore matrices at completion ticks; zone-mean pressure only —
privileged edges are fitting diagnostics, never deployment inputs) →
**W1** two-bar stopping thresholds (separate Remove vs Restore bars,
phase-varying, VERIFY-loop abandonment — the hand rule conflates the first
two and lacks the third) / **W2** deferral-cost index (Whittle-surrogate;
batch-submodular methods *don't* apply across disjoint agents) / **W6**
outcome-graded slate ranking for the investigation hook (unchosen hosts are
censored, not negatives; deterministic logging voids IPS/DR until
ε-randomised propensity logging exists). Wrapped by **W5** Lagrangian
coverage constraint (expected-excess, not max/mean age; agent_4 spends ~47%
of actions on coverage at τ=80 vs ~11% for a 9-host agent) and **W4**
episode-block conformal risk control (per-row conformal void; n≈32-episode
wall quantified; cross-regime transport likely fails — gate decides).

### Wave 3 — `layer1-wave3-doubts-20261216.md` (validating waves 1–2 themselves)
- **X1 counterfactual validity:** fixed-trajectory replay gates are biased
  (changing an action changes later evidence + Red FSM reacts) — replay
  survives only as calibrated kill-screen (4-variant replay-vs-simulator
  calibration) or for non-interventional prediction (W3/W4 exempt).
  Confirmation = sparse simulator branching (atomic whole-env deepcopy;
  scripted Red only; LLM Red not forkable) → paired A/B. One shared RNG
  stream ⇒ CRN coupling decays unsynchronised after branching.
- **X4 evaluation power:** at paired σ_d≈282, δ=+10 needs ~7,000 pairs/regime;
  standard 32×5 design MDE ≈66–88. **Past screens were never powered for
  chased effects (+2…+40)** — the dev-win→held-out-null pattern is what
  underpowered selection produces. Artifact-level claims at δ=20–40 are
  purchasable; algorithm-level δ=10 is not. Sequential protocol required
  (OBF alpha-spending or e-values; 5 unadjusted peeks ⇒ Type I ≈0.14).
- **X2 estimation:** privileged counting estimators per parameter (scan-
  selection MNAR does not bias emission conditional on true state; positivity
  failure blocks IPW extrapolation), hazards need ~96 events/cell for ±20%
  (the binding constraint), fit-then-recover synthetic test as precondition.
- **X3 expert switching:** regret bounds vacuous at 6 segment-rounds/episode;
  defensible only belief-hinted + segment-level, guard unswitchable; cheap
  oracle-headroom screen decides existence.
- **X5 topology:** from code — Blue legally gets zone/type/router identity +
  own-host connection endpoints, never adjacency; inter-zone topology
  structurally unidentifiable per-agent. Allocation-conditioned zone-
  concentration scan statistic + zero-new-information Environment proposal
  (expose subnet/type one-hots from existing keys).
- **X6 racing/multifidelity:** 100-step screen useless (first reward ~135),
  Discovery-only is an anti-screen; regime-balanced CI-elimination ladder for
  the CMA pilot with Gen‑0 correlation kill switch; ACAC GAE equation
  resolved from official code (γ^Δ per macro-decision).

### Wave 4 — `layer1-wave4-code-and-structure-20261216.md` (read the simulator)
- **Y1 code-analytic parameters (most consequential):** emission is
  degenerate and file-flag-driven — `e_{C,CONF}=0` exactly (clean hosts have
  no files); exploit plants `cmd.*`, escalation plants `escalate.*` (both ⇒
  CONFIRMED); root always detectable; **phishing-route user sessions are the
  only invisible class** (λ_phish≈0.0033/tick/user-host). VERIFY is a tracker
  state, not an emission (kills X2's LR_VERIFY step). **No per-tick
  compromise bill exists** — reward is event-only (RIA/LWF/ASF table exact in
  code; ASF bug-dead). **False-Restore cost F=1 constant**; α_S(Restore)=1;
  Remove never deletes files ⇒ post-Remove CONFIRMED w.p. 1 until Restore.
  What remains fit-only: marginal hazards over Red's private FSM/port
  knowledge + route mixture. Five numeric cross-checks listed for first logs.
- **Y2 PU learning:** detector trained on contaminated negatives (UNKNOWN ⊃
  missed compromises) — explains "ranking up, return null"; SAR-with-SNAR
  labelling, degenerate propensities under deterministic sweep; PU yields
  calibrated posterior + missed-compromise rate without privileged labels.
- **Y3 invariant features:** binary artefact indicators are the plausibly
  invariant channels (simulator-hardcoded effects); counts/external/root
  features are tempo/route/stage correlates that should break. Transportable
  object is emission/LR, never P(Y|F). IRM explicitly not recommended.
- **Y4 Stackelberg allocation:** per-agent capacity ⇒ five coupled commitment
  problems; W5 ≡ SSE with best-response constraints deleted (clean kill
  criterion); LLM Red needs quantal-response, not best-response.
- **Y5 distributed consensus:** n=5 topology/bytes trivial; ceiling benefit
  plausibly 0–5 ticks (0 credible) — gate expected to kill; origin-tagged
  cavity discipline banked for lab scale.
- **Y6 scenario randomization:** unseen seeds randomize counts only within
  fixed ranges/template; config extrapolation untested (CAGE4's own
  constant-size experiment flipped rankings). Gate G0 (~320 eps factorial):
  kill criteria = top-1 flip / ρ<0.8 / >25% anchor-normalized swing. Dead
  ESG axis found (`prob_vuln` never fires) — don't build on it.

### Wave 5 — `layer1-wave5-proposals-20261216.md` (proposals + remaining doubts)
- **Z4 reward-machine-optimal priorities:** closed-form event-cost rates per
  (state×type×phase×regime). Derived ordering differs from Lancer constants
  in four cells: hot-OT root (OpA/p1, OpB/p2, ~0.125/tick, capped 10) ≫
  cold-OT root ≫ spent-OT non-user (≈0 direct — Lancer's sticky bonus chases
  a spent one-shot; **Restore there is negative-value**: pays −1 to re-arm
  Impact), Discovery-regime root ≈ reward-silent early. OT granted to *all*
  operational-subnet hosts (incl. routers); LWF −10 only on operational
  *user* hosts. Load-bearing unknown: spread shadow s_h (contractor zone is
  reward-free in phases 1–2; its value is entirely shadow, branching-only).
- **Z1 regime fingerprinting:** FSM-derived statistics (server-share,
  escalation-latency support violations — actions with P=0 under Discovery
  are near-decisive, Monitor discovery echoes, R-row Impact behaviour).
  Local per-agent ID likely event-starved (<90 first-positives/arm needed);
  kill branch forces W3 bank team-level (contract change) or regime-free.
  LLM-planner config disagreement flagged (code interval 12 vs dashboard caps).
- **Z2 ESG hook/manifest proposal (file-ready):** P0 only recommended —
  count ranges/fixed + mission_phase_lengths (Σ=steps) + manifest v1, with
  bit-exact θ₀ via golden-hash regression gate (dead `prob_vuln` draw
  preserved at defaults); P1 (NACL/allowed-pairs overrides with reachability
  validation, OS/addon/OT axes) deferred pending G0 + NACL-semantics review;
  Blue must assert wrapper capacity loudly (>10 users currently breaks
  indexing). Decision requested from Environment.
- **Z3 snapshot/RNG design (file-ready):** single aliased generator mapped
  consumer-by-consumer (desync is structural). Snapshot API now (atomic
  whole-env deepcopy; wrapper trackers included; logger rebuilt; LLM client
  re-instantiated, branches labelled independent draws — never CRN-paired).
  Counter-keyed Philox streams (v2, dual-mode with bit-exact legacy-v1)
  adopted iff measured legacy post-branch ρ(τ≥100) ≤ 0.55 (planning ρ→0.65
  ⇒ ~33% fewer pairs; 0.8 bound not claimed). ~25–30 files, 2–4 days.
- **Z5 drift-triggered generations:** SR/e-detector on stratified predictive
  LLRs (ARL₀≥B); economics harsh (Δ≈25 pts/ep specialist evaporation ⇒
  optimal B* in hundreds–thousands; delay ≤2 eps needs D_ep≳3 nats/ep).
  Attribution Red-vs-policy-vs-config needs paired probe episode. Monitor
  may only *propose* generations — never auto-spend seeds. Splice-replay
  gate decides; shadow mode until then. (Correction: e-detector lineage is
  Shin–Ramdas–Rinaldo arXiv:2203.03532, not Waudby-Smith–Ramdas.)
- **Z6 adversarial Red audit:** random+MAP-Elites mutation over Red configs
  vs frozen champion, CRN-paired fitness, fresh-seed confirmation (the
  winner's-curse fix). Honest power: 600-episode pilot detects only
  ~120-point weaknesses (screen inflation ≈350 pts at K=100,n=4 under null);
  δ=20 confirmation needs ~1,200–2,400 pairs. Deliverable either way:
  confirmed weakness map or scoped "no ≥δ weakness in this space".

## 8. Accompanying documents (read in this order)

1. `docs/plans/layer1-feasibility-task-list.md` — the deck audit: Tier 1–4
   tasks D1–D16/S1–S13, research questions R1–R13, 4-person parallel plan,
   evidence index. (Pre-existing; the task list all waves serve.)
2. `docs/research/layer1-parallel-search-20261216.md` — Wave 1: methods at
   our scale (offline RL, event-time credit, evolution, co-evolution, belief,
   retention/twin/detector).
3. `docs/research/layer1-wave2-niche-20261216.md` — Wave 2: derivation-first
   stack (filter → stopping/index/ranking, CMDP guard, conformal detector).
4. `docs/research/layer1-wave3-doubts-20261216.md` — Wave 3: gate validity
   (X1 replay bias), estimation toolkit, switching bounds, evaluation power
   (X4), topology legality, racing.
5. `docs/research/layer1-wave4-code-and-structure-20261216.md` — Wave 4:
   simulator-code parameter derivation, PU learning, invariant features,
   Stackelberg allocation, consensus maths, scenario randomization.
6. `docs/research/layer1-wave5-proposals-20261216.md` — Wave 5: regime
   fingerprinting, ESG/manifest + snapshot/RNG proposals, reward-machine
   priorities, drift triggers, adversarial Red audit.
7. (Background, in-repo) `docs/current-state.md` (measured simulator truth +
   traps), `docs/status/blue-session.md` (full experiment log),
   `docs/research/web-research-20261022.md` (verified citation ledger +
   do-not-cite list).

## 9. Where things stand / what happens next

**Critical path (all waves converge here):** one unified logger (candidate
sets + heuristic scores, completion-ledger linkage, privileged *evaluation*
store, reward decomposition, ε-randomised propensities) — every gate in
waves 2–5 is log-replay until it exists. Entry tickets, in order: Environment
deepcopy determinism test; fitted-parameter recovery test (X2) + Y1 code
cross-checks on first logs; X1 replay calibration (certifies screens);
G0 config factorial. Then X4-powered simulator confirmations (branching →
paired A/B; artifact-level δ=20–40 purchasable, δ=10 algorithm-level not).
Proposals awaiting owners: Z2 (Environment decision P0-only recommended),
Z3 (ρ measurement decides keyed-v2 at contract freeze), D1 integration
(stack → main), D2 shared contract v1 (Esther), gen‑1 verdict recording (D14),
clean LLM-Red rerun (D16).

**Standing epistemic rules the team now holds itself to:** every effect
carries its design's MDE; replay wins are never quoted as improvements;
confirm blocks are single-use and opened only past pre-registered gates;
"win" requires a CI excluding 0 under the pre-registered sequential protocol;
unverifiable citations are dropped, not cited (two wave citations flagged
unverified in our docs: an "arXiv:2611.14068 audit" in X3, and Prinster et al.
conformal policy control — the latter since verified real, ICML 2026).

**One-sentence status:** the heuristic+guard baseline is solid and unbeaten
by anything learned so far; the research programme has replaced a pile of
failed training recipes with a derived, code-grounded model stack (belief,
costs, hazards, evaluation statistics) whose every component now has a cheap
falsifiable gate — pending the logs to run them.
