# Updated task list — feasibility plan + waves 1–6 reconciled (2026-12-16)

Supersedes the *sequencing* of `docs/plans/layer1-feasibility-task-list.md`
(its D/S/R IDs and tiering are retained; nothing there is deleted).
Inputs: project brief + waves 1–6 in `docs/research/layer1-*.md`, reconciliation
`docs/research/reconciliation-feasibility-waves-20261216.md`.
Branch at writing: `phase-one-final-review`. F1–F4 + F7-lite (Phase 1,
Sourav lane) implemented on `blue/research` 2026-12-16 — see
`docs/status/blue-session.md` top entry. Everything else unstarted.

**Standing rules (all tasks):** MDE printed with every effect · replay never
quoted as improvement (X1 funnel: screen→branch→A/B) · confirm blocks
single-use, opened only past pre-registered gates · no seed spend without
Esther's ledger audit · only Blue-visible data into actors · `Remove ≠ clean`
· nulls recorded, not buried.

---

## Phase 0 — Integrate & decide (days 1–3, everything waits on this)

- [ ] **D1** Merge `phase-one-final-review` + `blue/xai-factual-slice` → `main`;
  decide uncommitted `LogsTable.jsx` + `docs/user-guides/*.pdf`. *Owner: Sourav+Esther.*
  Done when: single current `main`; all four branch from its tip.
- [ ] **Seed-ledger reconciliation** (wave‑6 L6 find): docs conflict —
  7809–8200 granted (2026‑10‑05), 8401+ "do not touch", OP3 prereg uses
  8433–8500. *Owner: Esther.* Done when: one authoritative block map committed,
  every pilot's seed ask below audited against it at an exact commit.
- [ ] **D14** Record gen‑1 closed-loop verdict in repo (numbers, not weights),
  even if rejected. *Owner: Esther (report), Sourav (run artifacts).*
  Done when: `cycle_report.json` verdict in status docs.
- [ ] **D2** Accept shared contract v1: scenario seam, obs/action/log schemas,
  seed blocks, scenario-manifest fields (Z2 manifest v1 shape). *Owner: Esther.*
  Done when: fixture episode from each backend validates; contract marked accepted.

## Phase 1 — Fix-now (no training, minimal/no seed spend; Sourav lane unless noted)

- [x] **F1** Wave‑4 errata into `docs/current-state.md` §7 ✅ (2026‑12‑16).
- [x] **F2 Bilinear scorer fix** — `blue/policies/factorized.py`: replace
  cancelling additive history term with bilinear slot⊙belief. Unit test:
  histories flip host ranking; padded slots invariant. *Maps R2 prereq.*
  Done when: test green, no behaviour change claimed beyond expressivity.
- [x] **F3 Wrapper capacity assertion** — `blue/core/wrapper.py`: raise naming
  the bound if realized users/subnet >10 or servers >6. *Maps D2/D4, G0 prereq.*
  Done when: 11-user θ raises loudly; θ₀ shapes unchanged. (Upstream
  `BlueFixedActionWrapper` fix = Environment note.)
- [x] **F4 Z4 ordering check** (offline/analytic): reward-machine event-cost
  rates vs Lancer constants (`blue/policies/hybrid.py`); Kendall τ + four-cell
  table (hot-OT R / spent-OT R / OT-U vs user-U / phase flips). **No Lancer
  change yet.** *Maps R1, S5.* Done when: report committed; τ≥0.9 ⇒ constants
  near-optimal, question closed.
- [ ] **F5 Evaluation protocol** (X4): MDE tables, artifact-vs-algorithm claim
  rule, OBF/e-value sequential protocol, multiplicity rule. *Owner: Esther.*
  Done when: written in `docs/status/eval.md`; past screens annotated.
- [x] **F7-lite OP3 logger patch** — `blue/training/log_transitions.py`:
  +pending flag (`env._awaiting`), +behaviour propensities, +ε-guard arm,
  +`--red-agent`; schema `op3-logs-v2` (freeze-don't-migrate). *Maps R13 prereq.*
  Done when: tests green; 1-episode smoke manifest validates.
- [ ] **F8 Deepcopy determinism test** (spec in Z3/wave‑3 X1 §5): checkpoint at
  τ∈{0,50,199,399}, identical-action equality, independence, ≤1s wall-time.
  *Owner: Rohit (Environment), dev seeds only.* Done when: pass, or missing
  state fields enumerated. Blocks all branching confirmations.
- [ ] **Planner-config confirmation** (Z1 flag: code interval=12/max4 vs
  dashboard caps 2/~20): which is intended? *Owner: Abhinav.* Done when:
  one value canonical in code+dashboard, noted in current-state §7.

## Phase 2 — Runnable pilots (seed-audited, budgets are episode-runs)

Sequencing: seed audit → G0-min ∥ R11-Gen0 ∥ OP3 logging → R11 pilot ∥ R12 gen‑1.

- [ ] **G0-min config factorial** (Y6): ESG-subclass host counts {3,10}×{1,6}
  × 4 policies (Sleep, Lancer+guard80, random, 1 frozen learned) × 20 paired
  seeds = **320 eps**, 20 ledger seeds. Kill/major = top‑1 flip OR ρ<0.8 OR
  anchor-normalized swing >25%. *Owner: Sourav (subclass+param) + Esther (blocks).*
  Done when: verdict recorded; if kill ⇒ CB-TRAIN randomization becomes
  prerequisite for all training claims (incl. R11 fitness).
- [ ] **R11 Gen‑0 kill switch** (X6): 12 genomes × {200,400}steps × {Disc,Finite}
  × 8 dev seeds ≈288 eq-eps, 0 new ledger seeds (dev reuse, calibration only).
  ρ<0.5 ⇒ abandon racing ladder; ρ∈[0.5,0.7] ⇒ drop 200-step rung.
- [ ] **R11 CMA pilot** (Lane C + X6 racing): 7-dim Lancer genome (all existing
  constructor args), pop12×5gen CMA vs equal-compute random, rotating 8-seed
  blocks/gen, elite re-eval on fresh blocks, sealed confirm. **~1,150 eps,
  88 distinct seeds requested.** Nomination bar pre-registered ≥40pts (δ=10
  not purchasable). *Owner: Sourav.* Done when: champion either beats random
  search AND frozen on confirm, or honest null recorded.
- [ ] **OP3 logs v2 + extraction** (Lane A): patch per F7-lite → **120 eps**
  (20 seeds × 6 arms, ~50 min serial). Then masked BC vs masked-CQL+AWAC arm
  vs guard, fixed budget, kill = must ≥BC and ≥guard+1.0 else no confirm.
  *Owner: Sourav; seeds Esther.* Done when: gate verdict recorded.
- [ ] **R12 Red pool gen‑1** (Lane D): 40 configs screen (4 seeds × 2 frozen
  trampolines) → 1-dim mutation → mini-confirm; ~**550 eps, ~44 seeds
  requested**; MAP-Elites ≤48 niches. *Owner: Abhinav; needs Red adapter
  commit pinned/importable.* Done when: versioned archive + manifest committed
  (configs/hashes, not weights). Switch-configs excluded until Env hook.

## Phase 3 — Lab critical path (feasibility Tier‑1/2, parallel by owner)

- [ ] **D15** Reproducible runtime packaging (fresh-clone smoke on 2nd machine). *Rohit.*
- [ ] **D5** One real Juice Shop container, internal-only net, pinned image,
  reset=recreate, egress-denial test. *Rohit.*
- [ ] **D4** Port simulated OWASP twin to current base; **strip ground-truth
  flags from Blue obs**; align to lab contract. *Rohit.*
- [ ] **D16** Clean 24-seed LLM-Red rerun from committed code (48/48 eps,
  removes lost-evaluator caveat). *Abhinav.*
- [ ] **D6** 3–5 scripted HTTP attacks w/ objective success checks. *Abhinav.*
- [ ] **D3** Fold Esther's SIEM/metrics into new `loop_eval/`. *Esther.*
- [ ] **D11** Metric definitions in code (steps + wall-clock MTTD/MTTR,
  FP denominator fixed — adopt W4 missed-compromise-fraction unit). *Esther.*
- [ ] **D12** Hand-reviewed MITRE table for the limited action/event set. *Esther.*
- [ ] **D10** Inference latency benchmark (actor-only p50/p95, named hardware). *Sourav.*
- [ ] **D7/D8** Lab episode runner + telemetry producer (versioned JSONL). *Rohit+Esther.*
- [ ] **D9 → S5** Rule-defender actions on real lab via policy adapter
  (block IP, revoke session, throttle, pause, restart — all logged).
  *Rohit actuators, Sourav policy interface.* **Stopping here = truthful demo:**
  real attack, real logs, real response, measured seconds.
- [ ] **S2** LLM-Red over HTTP (module selection only, budgets, trace). *Abhinav.*
- [ ] **D13/S9** Local SIEM ingestion smoke → saved metric queries. *Esther.*
- [ ] **S7** Closed-loop to ≥3 generations with verdicts (needs gen‑1 D14 +
  R12 pool inputs). *Esther ops, Sourav training.*
- [ ] **S1/S3** Multi-zone lab + packet/flow features; eBPF only as documented
  prototype-or-blocker. *Rohit.*

## Phase 4 — Gated research (unblocks only via F7 unified logger + Phase‑2 verdicts)

Unified logger (full spec: candidate sets+scores, completion linkage,
privileged eval store, reward decomposition, ε-propensity) builds on F7-lite.
Then, in dependency order:
- [ ] **G-W3** CTMC belief calibration replay (code-fixed emission per Y1;
  latent = file-flag × route) — both regimes + never-scanned stratum.
- [ ] **X1 replay calibration** (4 known variants vs simulator truth) —
  certifies or demotes ALL replay screens. Do before trusting any below.
- [ ] **X2 estimation** (route mixture π_ph, marginal hazards; recovery test first).
- [ ] **G-W1/G-W2** two-bar thresholds / deferral index (replay-screen → branching).
- [ ] **Y2 PU gate · Y3 invariance map · W4 CRC transport · W6 ranking bake-off**
      (one logger, four analyses; per-regime reporting, episode splits).
- [ ] **Z1 fingerprint gate** incl. switch splices (true switches need Env
      matrix-swap hook — note, don't fake) · **Z5 splice gate** (likely →
      manifest alarm + soft bank in W3, per wave‑6 L4).
- [ ] **R6 retention study** when gen‑2 exists (frozen/new/mixture/+EWC/+distill;
      EWC kill rule vs mixture). **R4 switching protocol** (needs Z1 posterior +
      R12 switch configs + F2 scorer fix).

## Phase 5 — Deferred (recorded; revisit post-demo)

| Item | Trigger to revisit |
|---|---|
| Y4→L1 analytic-response MPC allocation | After τ-grid validation test (needs logger + sim runs) |
| L2 regime-sharing protocol (S6 precursor) | After Z1 local-ID gate verdict |
| W5 primal-dual guard build | Only if threshold-sweep screen passes X1 calibration |
| X3/L3 schedule distillation build | Only if Screen‑1 cross-fitted headroom >0 |
| Z6/L5 adversarial audit (redesigned) | Post-demo champion freeze; δ*=120 estimand, ≤600 eps |
| R11 Stage‑2 LLM code mutations | Only if Stage‑1 CMA pilot passes its gate |
| Y5 consensus/gossip | Lab scale (n≫5) only |

## Pending decisions (owners outside Sourav)

| Decision | Owner | Blocks |
|---|---|---|
| Z2 ESG P0-only vs P0+P1 (recommend P0) | Rohit (Environment) | G0 phase axis, CB blocks, manifest |
| Z3 keyed-v2 adoption | Rohit, after ρ(τ) measurement | Branching CRN quality |
| Planner canonical config | Abhinav | Dashboard/LLM-Red comparability |
| Seed-block reconciliation | Esther | ALL Phase‑2 spends |
| Contract v1 acceptance | Esther (all review) | F7-full logger, D4/D5 builds |

## First two weeks (ranked)

1. Phase 0 complete (D1, seed audit, D14, D2) — Esther+Sourav, days 1–3.
2. F2 bilinear fix + F3 capacity assertion (Sourav, test-first, no seeds).
3. F7-lite OP3 logger patch + F4 Z4 ordering check (Sourav).
4. Seed-audited G0-min launch (320 eps) ∥ R11 Gen‑0 (288 eq) ∥ OP3 logging (120 eps).
5. Rohit: D15 + D5 start; F8 deepcopy ticket. Abhinav: planner confirm + D16.

Done-forever rule: an item leaves this list only with a recorded verdict
(positive, negative, or killed-with-reason) — never by silence.
