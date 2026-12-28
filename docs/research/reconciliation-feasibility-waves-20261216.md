# Reconciliation: feasibility plan first, research waves mapped onto it (2026-12-16)

Owner: Sourav (Blue lane). Inputs: `docs/plans/layer1-feasibility-task-list.md`
(the plan — defines what must be demoable), `docs/research/project-brief-external-review-20261216.md`,
and waves 1–5 (`layer1-parallel-search`, `layer1-wave2-niche`,
`layer1-wave3-doubts`, `layer1-wave4-code-and-structure`,
`layer1-wave5-proposals`, all 20261216). Branch: `phase-one-final-review`
(untracked wave docs + brief preserved; one unrelated uncommitted frontend
change untouched). **No code edited, no training run, no seeds consumed by
this reconciliation.** Edits are docs-only (`docs/**` = Sourav lane).

**Ordering principle (agreed):** the feasibility plan decides what can be
shown; the research decides whether the Blue baseline in that demo is the
best version of itself and protects every claim from the measured
dev-win→held-out-null failure pattern. Research items that *correct current
code/docs* are fix-now; items needing logs that don't exist are gated; items
only relevant post-demo are deferred. Lanes run in parallel by owner — the
real contention is Esther (§3), not Sourav-vs-lab.

## 1. Buckets

### Fix now — corrections to things we already have (no training, no seed spend)

| # | Item (wave source) | Task ID(s) | Owner | Files | Done when |
|---|---|---|---|---|---|
| F1 | Wave‑4 errata into `current-state.md` §7 (event-only reward, F=1, degenerate emission, VERIFY-is-tracker-state, Remove leaves files, phishing invisible class) — applied with this reconciliation | Foundation for R1/R2/R3, D11 | Sourav | `docs/current-state.md` | §7 merged; unverified items flagged as unverified |
| F2 | Bilinear scorer fix: factorized history term cancels in host-vs-host logits (algebraic, wave‑1 E / feasibility audit) | R2 (prereq), R1 | Sourav | `blue/policies/factorized.py` (+ test in `blue/tests_blue/test_factorized_agent.py`) | Unit test: two legal histories flip same-command host ranking; padded slots invariant. No training |
| F3 | Wrapper capacity assertion: raise loudly naming the bound if realized users/subnet >10 or servers >6 (never silent truncation) | D2 (contract), D4 prerequisite, Y6-G0 prerequisite | Sourav (Blue) + note→Environment for upstream `BlueFixedActionWrapper` | `blue/core/wrapper.py:65-73` constants, `__init__/reset` | Test: θ with 11 users raises with named bound; θ₀ shapes unchanged |
| F4 | Z4 ordering check (offline/analytic): reward-machine event-cost rates vs Lancer constants in `blue/policies/hybrid.py:175-177` (`fruitless_decay=1.0` ⇒ suspicious bonus never decays) | R1 (beat heuristic *within* guard), S5 (same rules become lab rule-defender) | Sourav | analysis script under `blue/analysis/`; report in `docs/research/` | Kendall τ + per-cell table reported (hot-OT R / spent-OT R / OT-U vs user-U / phase flips). **No Lancer change yet** — change only via X1 funnel |
| F5 | Standing evaluation rules (X4): MDE printed with every effect; artifact-level claims only at purchasable δ; OBF/e-value sequential protocol; multiplicity decided pre-data | D11, R8 | Esther (protocol owner) + Sourav (docs note) | `docs/status/eval.md` (Esther) / note in §7 here | Protocol written; past screens annotated "underpowered for δ≤40" |
| F6 | Code traps into current-state §7: ASF bug-dead channel, exploit-selector top-choice exclusion, dead `prob_vuln` axis (preserve its RNG draw at defaults), planner interval mismatch (code 12 vs dashboard caps — **Red to confirm**) | D2 traps, D15 packaging notes | Sourav (docs); Abhinav confirm planner item | `docs/current-state.md`; cross-lane note for planner item | §7 merged; planner item marked unverified pending Red |
| F7 | Unified logger **build** (waves 1–4 spec; §2 below) | D2, D8 (sim-side), prereq for R1–R4/R13 | Sourav (writer) + Esther (schema) | `blue/` writer + `docs/contracts.md` schema fields | §2 field list implemented; OP1-style invariants pass (mask-legality, Blue-visible only, provenance) |
| F8 | Deepcopy determinism test **ticket to Environment** (X1/Z3 spec ready: checkpoint at τ∈{0,50,199,399}, identical-action equality, independence, ≤1s wall-time) | Prereq for Z4 confirmation, all branching | Rohit (Environment) — cross-lane note, not a Blue edit | Environment test harness | Test passes or missing-state fields enumerated. No ledger seeds (dev seeds only, Environment-run) |

### Gated on logs — real research, cannot start until F7 logger exists

| Item | Needs | Task ID | Owner |
|---|---|---|---|
| W3 belief-filter calibration replay (both regimes, never-scanned stratum) | Logger + privileged eval store | R2/R3 | Sourav |
| W1 two-bar thresholds / W2 index gates | Logger (+ X1 replay calibration first, see below) | R1 | Sourav |
| X1 replay-vs-simulator calibration (4 known variants, 24 seeds) | Logger + simulator runs (dev blocks) | Gate for all screens | Sourav + Esther (seeds) |
| X2 parameter estimation + recovery test; Y1 five cross-checks on first logs | Logger; recovery test needs only synthetic logs (can precede real logs) | R2/R3 foundation | Sourav |
| Y2 PU-learning gate; Y3 invariance map | Logger (pre-scan feature snapshots, propensities) | R3, S4 | Sourav |
| W4 conformal cross-regime transport | ≥24 cal episodes/regime from logger | R3/D11 | Sourav + Esther |
| W6 ranking bake-off (full NDCG@3 arm) | Candidate-set logging (in F7 spec) (+ε-logging for later IPS) | R1 | Sourav |
| Z1 regime fingerprint gate | Logger streams | R4 | Sourav |
| Z5 splice-replay drift gate | Multi-regime logged sequences | S7 ops | Esther (monitor) + Sourav |
| X3 oracle-headroom screen | Existing per-expert paired logs where available; else logger | R4-adjacent | Sourav |
| G0 config factorial (~320 eps) | Z2-P0 hooks (Environment) + F3 assertion | R5-adjacent, D4/D5 | Esther (blocks) + Rohit (hooks) |
| Z4 branching confirmation | F8 deepcopy pass + X1 calibration | R1 | Sourav |

### Defer — post-demo or expected-kill (recorded, not pursued now)

| Item | Why defer | Task ID |
|---|---|---|
| Y4 Stackelberg allocation build | Gate likely kills (τ_SSE≈τ_W5); demo first | R7-adjacent/S6 |
| Y5 consensus/gossip build | Expected <2-tick benefit at n=5 (own gate); lab scale later | S6 |
| Z6 adversarial Red audit pilot | Needs frozen champion + ledger budget; post-demo audit | R5 |
| W5 primal-dual guard build | Only if threshold-sweep screen (gated) passes | S5/S6 |
| X3 switcher build | Only if oracle-headroom screen passes | R4 |
| Wave‑1 CMA-ES pilot (R11), Red pool v2 (R12), OP3-rewrite (R13) | Simulator-only Tier‑3; run in background *after* logger + G0; CMA fitness must randomize configs if G0 kills | R11/R12/R13, feeds S7 |

### Cross-lane notes (proposals, not Blue edits)

- **Z2 ESG hooks + manifest (P0-only recommended)** → Environment (Rohit):
  `environment/scenario-config` proposal ready in wave‑5 doc; decision (a)
  P0-only vs (b) P0+P1 requested. Blocks G0.
- **Z3 snapshot API + dual-mode RNG** → Environment: snapshot now; keyed-v2
  decided by measured legacy ρ(τ≥100) (≥0.55 defer / ≤0.55 adopt at freeze).
- **Upstream wrapper capacity** (`BlueFixedActionWrapper` MAX indexing) →
  Environment note alongside F3.
- **LLM planner config mismatch** (code interval=12/max4 vs dashboard caps
  2 plans/~20 ticks) → Abhinav confirm which is intended; fix dashboard or
  code defaults accordingly.
- **Z5 drift monitor** (`loop_eval/drift_monitor.py`) → Esther: shadow-mode
  only, never auto-spends seeds.

## 2. Unified logger: on the critical path, blocks what

One build (F7) unblocks: W3/W1/W2 gates, X2 estimation, Y1 cross-checks,
Y2 PU, Y3 invariance, W4 calibration, W6 full bake-off, Z1 fingerprinting,
Z5 splice gate, OP3-rewrite logging pass, event-time training data.
Field spec (union of waves 1–4): per decision epoch — episode/step/agent,
full candidate host list + feature vectors + heuristic scores b_j, mask +
exclusion reason, chosen host, logging propensity (1.0 deterministic today;
ε-randomised after patch); per action — issue tick, completion tick + result,
pending attribution; per scan completion — outcome Y, file type
(cmd/escalate/none), censoring flag; privileged **evaluation-only** store —
per-host per-tick true session state, onset/clear times, reward decomposition
(RIA/LWF/ASF per tick); detector frozen version + score per host-visit;
scenario manifest reference (θ hash once Z2 lands). Schema owner: Esther (D2);
writer: Sourav. Without it, every gated item above is blocked — it is the
single highest-leverage build in either plan.

## 3. Esther contention (the real bottleneck)

Esther solely owns: D1 integration, D2 contract v1, D14 gen‑1 verdict,
seed-ledger gate (every gated experiment's blocks), D3/D11/D12. Research
gates depending on her, in order of arrival: logger schema (F7) → X1
calibration seeds → G0 blocks → Z6/confirm blocks. Recommendation: Esther
sequence = D1 → D14 → D2 (with F7 schema inside D2) → ledger service for
gates. No research gate jumps the ledger; screens that need her seeds queue
behind D1/D2/D14. Sourav/Rohit/Abhinav lanes do not contend with each other
(exclusive dirs) — cut nothing from their agendas on contention grounds.

## 4. Ranked first five this week

1. **D1 + D14 + D2** (Esther, Sourav integrates): merge stack to `main`,
   record gen‑1 verdict (even if reject), freeze contract v1 incl. F7 schema.
   *Unblocks every lane; ~2–3 days.*
2. **F7 unified logger** (Sourav writer, Esther schema): write path +
   OP1-style invariant tests. *Unblocks all gated research.*
3. **F2 bilinear scorer fix + unit test** (Sourav, `blue/policies/factorized.py`):
   no seeds, no training; removes an algebraic defect before any new screen.
4. **F3 wrapper capacity assertion** (Sourav, `blue/core/wrapper.py`; upstream
   note to Environment): loud failure instead of silent truncation; G0 prereq.
5. **F4 Z4 ordering check** (Sourav, offline): Kendall τ vs Lancer constants +
   four-cell table; decides whether heuristic tuning is worth an X1-funnel run.

Parallel, other owners: Rohit — F8 deepcopy ticket + Z2-P0 decision;
Abhinav — planner-config confirmation (F6) + D16 clean rerun (feasibility
track, unaffected by this reconciliation); Esther — F5 evaluation protocol
after D2.

## 5. Errata applied

`docs/current-state.md` gained §7 (wave‑4 code-audit facts, verified vs
unverified separated) with this reconciliation. No other docs edited; wave
docs' internal cost/emission parametrisations are superseded by §7 where
they conflict (W1 F_{h,p} varying → F=1; e_{x,VERIFY} → ≡0; c_p per-tick →
event rates; X2 LR_VERIFY step → route-mixture estimation).
