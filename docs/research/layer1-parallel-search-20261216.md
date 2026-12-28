# Layer-1 parallel paper search — synthesis (2026-12-16)

Owner: Sourav (Blue/RL research lane). Method: 6 parallel research subagents, each
scoped to one diagnosed failure from `docs/plans/layer1-feasibility-task-list.md`,
instructed to FETCH and verify every citation (arXiv/publisher/proceedings page)
or drop it (~15-min rule), building on — not redoing — the verified ledger in
`web-research-20261022.md` §C. No files, seeds, or experiments were touched by
the lanes. Synthesis spot-checks by Sourav (fetched this session): SAQ
arXiv:2310.11731 ✓, DynaMITE-RL arXiv:2402.15957 (NeurIPS 2024) ✓, EoH
arXiv:2401.02051 ✓, ShinkaEvolve arXiv:2509.19349 ✓. Full lane reports are in
the session transcript; this file is the ranked queue + cross-lane synthesis.

## Headline verdict (all six lanes converge)

**No verified paper shows a learned (weight-space) Blue beating the strong
heuristic at our budget.** Every lane's transferable content is mechanism +
protocol, not guarantees: published budgets are 10–10⁴× ours. The honest
programme shape is therefore: keep Lancer+guard as the floor, and spend on
cheap decisive gates (variance/log checks, algebraic fixes, equal-compute
controls) before any training-scale run. Nulls are pre-registered publishables.

## Per-lane verdicts

### A — Offline→online, discrete masked (R13 / OP3 rewrite)
- No evidence at ≤200 episodes with validity masks + team reward + partial
  observability jointly. The one 200-trajectory discrete study (SAQ,
  arXiv:2310.11731, CoRL 2023) favours plain BC (64.1) over every offline-RL
  variant. OG-MARL/InSPO are discrete-MARL but 20–40× our data.
- Scale warning (Sparse-Reg, arXiv:2506.17155, 2025): at ~48k joint
  transitions vanilla offline RL overfits and deteriorates; small fixed
  budgets + strong regularisation are mandatory, not optional.
- Defensible OP3 exists: masked discrete CQL critic (exact logsumexp over
  `mask_t`, TD target over `mask_{t+1}`) + in-sample advantage-weighted
  masked-categorical extraction, sequential per-agent updates (InSPO ordering),
  fixed final checkpoint, 100k-update cap. Prerequisite: a NEW logging pass
  (120 eps, 70/20/10 guard/ε-guard/variant behaviour mixture) — no
  current-contract logs exist. RLPD/Cal-QL only under a separate online prereg.

### B — Duration-aware credit (root cause: 69% forced Sleep)
- Correct framework = SMDP/decision-event view (Sutton et al. 1999; Xiao et
  al. NeurIPS 2022, arXiv:2209.10113). Best PPO successor: ACAC (Jung et al.,
  ICML 2025) — per-decision γ/λ instead of per-tick; exact GAE form must be
  confirmed from official code before implementing. Most rigorous buffer
  accounting: ToMacVF (arXiv:2507.10251, preprint only).
- Reward redistribution (RUDDER/AREL/STAS/TAR² arXiv:2502.04864) is NOT
  feasible here: 10³–10⁴ episodes in papers, single-terminal-reward
  assumption CAGE4 violates. Cheap falsification gate specified (held-out R²
  of return prediction on existing logs) — expect it to fail, record it.
- Deliverable spec: per-decision log (start/end tick, duration τ, concurrent
  snapshot of teammates' pending actions, aggregated R^c, bootstrap γ^τ),
  per-agent critics, three audit invariants. **Merge with Lane A's logger:**
  one decision-event logging pass serves both OP3 and event-time training.

### C — Program evolution (R11, Sourav Sprint 1)
- Budgets: FunSearch ~10⁶ samples (Nature 2024, DOI 10.1038/s41586-023-06924-6,
  no arXiv) and AlphaEvolve/Eureka are 10²–10⁴× over ours. Within reach: EoH
  (arXiv:2401.02051, 2,000 LLM queries, evolves thought+code heuristics for
  greedy procedures — closest domain analogue) and ShinkaEvolve
  (arXiv:2509.19349, 150 samples on one deterministic task; novelty rejection
  before evaluation is the steal-able trick).
- Nobody uses rotating fitness instances — their evaluators are deterministic.
  Our seed-overfitting failure mode needs their staging principle (DGM staged
  racing, arXiv:2505.22954; AlphaEvolve cascades) PLUS rotation + single-use
  untouched confirm, which none of them does.
- Pilot spec (Stage 1, no LLM): CMA-ES on a ~16-dim structured Lancer genome
  (guard hard-coded, age threshold bounded [60,120]) vs equal-compute random
  search vs frozen Lancer+guard. Cap ≤1,440 episode-runs (~7 h serial).
  Kill criteria incl. "champion advantage must survive rotated-block
  re-evaluation" and "must beat random search, not just frozen".

### D — Co-evolution / Red pool v2 (R12)
- Mechanisms transfer, guarantees don't (AlphaStar ~900 players/44 days;
  ACCEL large run ~350M steps; Hammar cyber self-play didn't converge even
  on a 4-node toy). No cyber PSRO/league result exists.
- Buildable spec at our scale (~550 eps/generation, ~50 min on 4 workers):
  config grid (regime × rate × duration/switch × focus × idle × bounded
  LLM-planner params) → random sample → screen vs frozen Blue trampolines
  (paired regret-proxy + degeneracy/impossibility rejection) → ACCEL-style
  one-dimension mutation → MAP-Elites archive (≤48 niches, ReMiDi stagnation
  lesson). Training mixture sampled ∝ regret with 20% uniform floor.
- Decisive experiment: single-Red vs league vs random-config control (equal
  steps), primary = per-cell paired return on unseen Reds × unseen seeds;
  kill if B−A upper CI < 10 return points. Owner: Abhinav; feeds S7/R5 and
  Lane E's switching protocol.

### E — Belief under switching + history-aware actors (R4/R2)
- Exactly ONE paper: local-history belief tested under mid-episode latent
  switching — DynaMITE-RL (arXiv:2402.15957, NeurIPS 2024), single-agent,
  switches present in its training distribution. The only CAGE-4 switching
  result (Kazeminajafabadi et al., AIJ 2026) needs joint-trajectory shared
  belief = contract-illegal here; treat as upper bound only.
- No published result combines local-only belief + Dec-POMDP + switching.
  That gap IS the experiment (protocol specified: switch at randomised
  [40%,60%], arms blind/local-belief/oracle, primary = post-switch-window
  return, kill on CI/lag>50/no-switch degradation).
- Cheap algebraic fix first: replace the cancelling factorised scorer with a
  bilinear slot⊙belief term (history CAN then change host ranking). No seed
  count fixes a cancellation; do not transplant UPDeT/GTrXL/REFIL wholesale
  (SMAC-scale evidence, UPDeT failed clean replication under REFIL protocol).

### F — Retention, twin fidelity, detector value (R6/R10/S13/S4)
- Compliant retention = fresh mixture rollouts (Razor arXiv:2509.04259 +
  Retaining-by-Doing arXiv:2510.18874 already support it) ± distillation to
  the frozen policy on fresh old-scenario rollouts (Wołczyk et al.
  arXiv:2402.02868 ICML'24: BC/kickstarting beat EWC everywhere; episodic
  replay is off-policy and non-compliant for MAPPO). Continual World
  (arXiv:2105.10919): parameter isolation (PackNet) is the only method with
  ~0 forgetting AND positive transfer; perfect-memory replay can fail in RL.
- EWC adoption kill rule: EWC must beat MIXTURE (not vanilla) — kill if
  (D−C) old-suite upper CI ≤ 0 or < 2-point minimum important difference.
- Twin fidelity (S11): measure same-policy outcome concordance (κ) and
  policy-ranking Spearman, not log resemblance (Real-is-Sim arXiv:2504.03597;
  RGA arXiv:2505.11847 per-channel pause/repair). Pre-registered lab
  conventions κ<0.4 / ρ<0.8 = "not decision-faithful" (not literature constants).
- World-model go/no-go (S13): usable closed-loop horizon is the variable
  (MBPO arXiv:1906.08253; WoVR arXiv:2602.13977), never one-step loss.
- Detector (R3/S4): demote PR-AUC (Hand 2009 incoherence; Sommer & Paxson
  2010 semantics); adopt only if paired policy-return lower bound > 0 at a
  frozen operating point. No verified paper inserts an anomaly score into a
  cyber-RL policy and reports paired return — R3 remains a first measurement.

## Ranked experiment queue (owners from layer-1 doc)

| # | Experiment | Lane | Owner | Prereq | Cost gate |
|---|---|---|---|---|---|
| 1 | Bilinear scorer fix (unit-test: histories MUST be able to flip host ranking; padded slots invariant) | E | Sourav | OP1 contract suite | no seeds |
| 2 | Decision-event unified logger (A+B spec merged) + audit invariants | A+B | Sourav/Esther (D2) | contract v1 | logging seeds |
| 3 | Event-GAE variance gate on logged rollouts (kill if variance not lower) | B | Sourav | #2 | no training |
| 4 | Stage-1 CMA-ES genome pilot vs random search vs frozen | C | Sourav | evaluator only | ≤1,440 eps cap |
| 5 | Red pool v2 generation (random→screen→mutate→MAP-Elites) | D | Abhinav | frozen Blue trampolines | ~550 eps/gen |
| 6 | OP3-rewrite: logging pass → masked BC vs masked-CQL+AWAC extraction | A | Sourav | #2 | kill: must ≥ BC and ≥ guard+1.0 |
| 7 | Switching-belief protocol (blind vs local-belief vs oracle) | E | Sourav+Abhinav | #1, #5 (switch configs) | kill criteria in Lane E |
| 8 | R6 retention study (frozen/new/mixture/mixture+EWC/mixture+distill) | F | Esther+Sourav | S7 gen-2 available | EWC kill rule above |
| 9 | League-vs-single-Red generalisation experiment | D | Abhinav+Esther | #5 | kill: B−A upper CI < 10 pts |

Sequencing notes: #4 is independent (existing evaluator, no new logs) and is
Sourav Sprint 1. #5 feeds #7 and S7 generations. #8 cannot start until gen-2
exists (D14 gen-1 verdict first). Detector-by-return (F) folds into S4 once
real lab logs exist (Rohit D7/D8); in-sim version can ride on #6's logging pass.

## What died in this search (do not cite / do not pursue)
- FunSearch arXiv:2304.10668 (wrong paper; cite Nature DOI). Eureka
  2310.12917 (correct: 2310.12931). PARS/PubMed mask claims (continuous
  "infeasible" ≠ validity masks). TAR² predecessor naming duplication.
- Pursuing: fresh MAPPO at scale, reward redistribution at our data size,
  RLPD/Cal-QL without an online prereg, transformer-actor transplants before
  the scorer fix, EWC before mixture is measured.
