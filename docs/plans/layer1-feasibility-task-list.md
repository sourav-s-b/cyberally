# Layer 1 feasibility task list: what the Zeroth deck promised, tiered by difficulty, split across 4 people

Basis: re-read of all `docs/` + code audit 2026-12-16, updated same day with
the new remote branch `origin/blue/xai-factual-slice` @ `ae372c1`
(4 commits Dec 10–16 on top of `phase-one-final-review` @ `7210506`:
portable-training fixes, factual XAI slice, `loop_eval` closed-loop driver,
real generation-1 cycle freeze+launch) and the design discussions that
followed (real lab vs simulator twin; LLM-guided evolution; parallel RL
research lanes).

## How to read this document

- **Tier 1 — Doable now.** Known engineering. Outcome not in doubt.
- **Tier 2 — Somewhat difficult.** Known techniques, real integration work.
- **Tier 3 — Needs research.** Outcome unknown; pre-register, publish nulls.
- **Tier 4 — Reword or drop.** Undefined/unsafe/unverifiable as deck-written.

**Owner key (original 4-person team, matched to existing repo ownership):**

| Person | Lane | Owns (exclusive write) |
|---|---|---|
| **Sourav** | Blue + RL research | `blue/` (core, policies, training, xai), evolution pilot (Blue side) |
| **Rohit** | Environment / real lab | `environment/`, `cage-challenge-4/` (read-only upstream), runtime packaging |
| **Abhinav** | Red + co-evolution | `red/`, attacker scripts/configs, Red-side evolution |
| **Esther** | Evaluation / loop / audit | `loop_eval/`, metrics, seeds/gates, SIEM/XAI reporting |

Effort ranges assume part-time students; solo, multiply by ~3.

## Verification performed (2026-12-16)

- This checkout (`phase-one-final-review`): foundation + dashboard-trace +
  LLM-trace + Red-planner tests **39 passed**; `npm run build` passes.
- New branch (temp worktree, removed after): `loop_eval/tests` +
  `test_xai.py` **23 passed**. Recorded by author Dec 10 (Windows):
  full suite 465 passed / 9 skipped — not rerun in full here.
- NOT verified: real generation-1 cycle verdict (launched Dec 16 on the
  author's Windows machine, outputs in gitignored `blue/results/` —
  no result exists in Git yet); OWASP-sim branch tests (read-only
  inspection only); any Docker/eBPF code (none exists).

## Corrections and new facts found by reading the code

1. **Rohit's OWASP branch is a simulation, not a real Juice Shop.**
   `environment/owasp/state.py` = boolean-flag state machine + action enums
   + CAGE4-action adapters; no Docker/HTTP/process. Useful vocabulary, port
   don't merge (old base `01140fe`).
2. **New branch stack:** `main` (Oct 27) ← `phase-one-final-review`
   (dashboard) ← `blue/xai-factual-slice` (XAI + closed loop). Nothing has
   landed on `main` since Oct 27. Integration is Gate G0 below.
3. **Closed-loop driver now exists** (`loop_eval/closed_loop.py`,
   `cyberally-closed-loop-v1`): generation freeze → train w/ strict Lancer
   guard → eval new/old/retention → paired gate promote/reject → manifest +
   `cycle_report.json` (joins gate stats, actor SHA, XAI/SIEM pointers,
   marks `missing_xai`, invents nothing). Mechanics smoke Dec 10: correctly
   rejected. Real gen-1 frozen Dec 16 (train 7606–13, suites 7614–7628,
   RNG 0/1, fixed arch) and launched; **no verdict yet**. Red side = two
   scripted regimes only — no LLM Red evolution, no payload mutation
   (manifest's own limitation).
4. **Held-out negative (Dec 10, important):** fixed-0.5 blend's earlier
   "+12.2 vs Lancer" did **not** reproduce on fresh seeds 8417–8432, both
   Reds (macro −0.09, all CIs cross 0). Hybrid gate +7.41 descriptive,
   CIs cross 0, single RNG. **Lancer+guard remains the deployable baseline.**
5. **Factual XAI exists** (`blue/xai.py`, `blue/xai_capture.py`): per-decision
   + per-episode explanations from recorded Blue-visible facts only; explicitly
   no MITRE, confidence, counterfactuals, or LLM rationale. SIEM = NDJSON
   export (dashboard + eval), no SIEM server connection yet.
6. **No EWC, MITRE, Docker, eBPF, messaging, or latency-benchmark code**
   exists in tracked files (grep-verified). Isolation Forest sim-side only
   (`blue/training/harness_ml.py`); no LOF found.
7. **"Evolutionary training" in project docs = the co-evolution loop**
   (Track 7 / M4), *not* genetic algorithms. No ES/GA/CMA-ES/PBT code exists.
   LLM-guided program evolution (FunSearch-style) is a *new* proposal (R11).

## Design decisions settled in discussion (2026-12-16)

- **Three layers, keep them separate:** (1) CAGE4 simulator — train RL here;
  (2) simulated app-layer OWASP scenario (Rohit's design, ported) — train
  lab-shaped policies fast; (3) real isolated Docker lab — demonstrate and
  measure real seconds/false alarms. **Do not extend CAGE4 internals**;
  `cage-challenge-4/` stays pristine. One shared obs/action/log contract,
  multiple backends.
- **Lab twin discipline:** the twin (layer 2) must expose *only* log-derived
  features + lab actions (block IP, revoke session, throttle, restart,
  pause). Rohit's current Blue obs leaks ground truth (`compromised`,
  `attack_detected` flags) — must be removed before any training on it.
- **CAGE4-trained weights do not transfer to the lab** (different obs/actions/
  timescale). In the lab: rule defender first, LLM-as-observer second,
  learned policy trained in twin → deployed → fine-tuned on scarce real data.
- **LLM-guided evolution** targets *programs/configs* (Lancer-style defender
  variants + Red strategy configs), evolved offline between episodes with
  the simulator as fitness — never an LLM inside the episode loop.

---

## Tier 1 — Doable now

| ID | Task | Owner | Evidence today | Done when |
|---|---|---|---|---|
| D1 | Land stack into `main`: merge `phase-one-final-review` + `blue/xai-factual-slice`; decide uncommitted `LogsTable.jsx` change + `docs/user-guides/*.pdf` | Sourav+Esther | 8 commits stacked on `main@926e7c3`; xai branch includes dashboard | PR(s) merged; single current `main`; branch discipline reset |
| D2 | Accept shared contract v1 (scenario seam, obs/action/log JSONL, seed blocks) | **Esther** (author), all review | `docs/contracts.md` still proposed; `closed_loop` schema v1 exists in code | Fixture episode from each backend validates; contract marked accepted |
| D3 | Merge Esther's stranded SIEM/metrics (`eval_siem_metrics.py`, `siem_export_ndjson.py` from `ml-anomaly-scoring`) into the *new* `loop_eval/` | **Esther** | Her branch uses old paths; new `loop_eval/` has closed-loop/reports but not her metrics exporter | Her tests green on current paths inside `loop_eval/` |
| D4 | Port Rohit's simulated OWASP scenario onto current base as layer-2 twin; **strip ground-truth flags from Blue obs**, align obs/actions to lab spec (Design above) | **Rohit** | Branch `872e298`, simulated state machine, 10 test files (unrun by us) | Twin episode tests pass; Blue obs contains only defender-visible fields |
| D5 | One real Juice Shop container, internal-only Docker network, pinned image, reset=recreate | **Rohit** | Nothing real exists; Docker CLI present, daemon not running on this WSL2 box | Attacker container can reach it; host/internet cannot; egress-denial test passes |
| D6 | 3–5 scripted HTTP attacks (SQLi, broken auth, IDOR, XSS) w/ objective success checks | **Abhinav** | Action vocab in D4 enums; LLM-Red executor pattern in `red/planned_agent.py` | Deterministic success/fail per attack; timestamped logs |
| D7 | Lab episode runner: seeded attack order, reset, JSONL per D2 | **Rohit** (runner), Esther (schema) | None exists | One-command episode; log validates; same seed ⇒ same attack order |
| D8 | Log telemetry producer (Juice Shop/proxy logs → versioned record; wall-clock ≠ sim ticks) | **Rohit** | `blue/core/telemetry.py` is sim-only draft (`origin="simulated"`) | Output validates; replay fixtures in tests |
| D9 | Rule defender actions on real lab: block IP at proxy, revoke session, throttle, pause, restart container — allow-listed, all logged | **Rohit** (actuators), Sourav (policy interface) | Nothing acts on Docker yet | Each action changes real state; failures recorded as failures |
| D10 | Inference latency benchmark (actor-only p50/p95, named hardware) | **Sourav** | No benchmark code | Committed script + table |
| D11 | Metric definitions in code: steps *and* wall-clock MTTD/MTTR, censored incidents, FP denominator fixed | **Esther** | `blue/analysis/metrics.py` (steps) exists; FP undefined | Unit tests incl. unresolved cases; definitions signed off |
| D12 | MITRE mapping table for the limited action/event set (hand-reviewed, no auto-tagging) | **Esther** | None (XAI explicitly invents none) | Reviewed CSV/YAML in use by XAI/SIEM export |
| D13 | Local SIEM ingestion smoke: single-node Elasticsearch on loopback, ingest NDJSON bulk, query back | **Esther** | Export exists (`frontend/src/format.js`, `blue/xai.py` rows) | Episode searchable in sink; schema version recorded |
| D14 | Read & record gen-1 closed-loop verdict; if rejected, record honest negative in status doc | **Esther** (report), Sourav (run) | Frozen+launched Dec 16, outputs on author's Windows box, gitignored | `cycle_report.json` verdict in repo status (numbers, not weights) |
| D15 | Reproducible runtime packaging (sim/train/dashboard/lab profiles, fresh-clone smoke) | **Rohit** | Local `.venv`/`.venv-train` (py3.12) exist; Py3.10 target never landed; manifest runtime = Windows py3.12.16/torch2.2 | Second machine passes smoke unaided |
| D16 | Clean rerun of 24-seed LLM-Red comparison from committed code | **Abhinav** | Prior result carries lost-evaluator caveat (rows 0–42) | 48/48 episodes from committed code |

## Tier 2 — Somewhat difficult

| ID | Task | Owner | Evidence today | Done when |
|---|---|---|---|---|
| S1 | Multi-zone lab (app/db/attacker/proxy zones, deny-by-default, per-zone reset) | Rohit | Single simulated host only | Cross-zone isolation test suite green |
| S2 | LLM Red over HTTP: planner selects among D6 modules, validated params, budgets, trace (no raw payloads) | **Abhinav** | Pattern proven in CAGE4 (`red/planned_agent.py`) | Episode completes, zero invalid actions, latency recorded |
| S3a | Packet/flow telemetry in lab (capture → flow features → D8 shape) | Rohit | None | Replayable fixtures; extraction tested |
| S3b | eBPF prototype (one host, one tracepoint prog) or documented blocker → fall back S3a | Rohit | None | Runs on lab host or blocker documented |
| S4 | Anomaly detector on real logs (none/rule/IF/LOF/HGB, episode split, fixed threshold) | Sourav (detector), Esther (eval protocol) | Sim-side IF/HGB in `blue/training/harness_ml.py`; HGB audited on reused dev eps | Comparison table on held-out real episodes |
| S5 | Lab Blue policy adapter: log features → D9 actions; rule baseline first, learned behind same interface | **Sourav** | Adapter patterns: Rohit sim adapter, CAGE4 wrapper | Rule defender ends-to-end in lab via adapter |
| S6 | Per-zone decentralized actors + budgeted message channel w/ no-message ablation | Sourav + Rohit | CTDE sim policy only; no messaging anywhere | 2-zone lab/sim episode; byte counts logged |
| S7 | Closed-loop cycles to completion: ≥3 generations recorded w/ verdicts (driver built Dec 10; gen-1 running) | **Esther** (ops/gate), Sourav (training) | `loop_eval/closed_loop.py` + smoke rejected; gen-1 in progress, no verdict | 3 generations in manifests w/ promote/reject + retention numbers (or honest negatives) |
| S8 | LLM auditor over structured trace, scored by deterministic checker vs recorded facts | Esther (eval), Sourav (trace feed) | XAI facts exist; no auditor | Auditor accuracy measured on known-truth episodes |
| S9 | Real SIEM view (ingest pipeline + saved metric queries) | Esther | Export only (D13 prerequisite) | "Show detections for episode X" answered from SIEM |
| S10 | EWC option in trainer (flagged, default off) | Sourav | No code | Toy-model unit test; flag-off identical |
| S11 | Lab twin fidelity measurement + replay evaluation (same attacks in twin vs lab) | Rohit (twin), Esther (comparison) | D4 twin (after obs fix) | Divergence table per attack; replay reproduces same-policy outcomes |
| S12 | CI: lab smoke (compose up internal-net → D6 → D7 → teardown), no external net | Rohit | Syntax-only workflow | Green on PR |
| S13 | World-model/system-ID prototype: learn twin dynamics from D7 logs (`dreamer`-style latent model) *or* documented failure | Sourav (model), Rohit (data spec) | None; Rohit twin is hand-coded flags | Held-out prediction error reported; go/no-go for imagined rollouts |

## Tier 3 — Needs research (pre-register; nulls publishable)

| ID | Question | Owner | State of evidence | First decisive experiment |
|---|---|---|---|---|
| R1 | Learned Blue beats Lancer+guard on fresh held-out? | Sourav | **No so far** (main32 fail; Dec-10 held-out: fixed −0.09 macro, hybrid CI∋0; OP2/OP3 failed) | New pre-reg run preventing all-Sleep lock; training-seed unit; confirm block closed |
| R2 | Freshness/missingness/recurrence/belief features help? | Sourav | Mixed n=2 screens only | One-change ablation, ≥3 RNGs |
| R3 | Anomaly score improves *return* (not just PR-AUC)? | Sourav+Esther | Ranking ↑ on reused eps; policy arm null | S4 × policy A/B, held-out regime |
| R4 | Attacker-belief conditioning under mid-episode switching | Sourav+Abhinav | Prior work exists (2026 posterior-conditioned paper) | Switching-Red protocol; estimator sees obs history only |
| R5 | Generalisation to unseen Red variants/topologies/seeds | Abhinav (variants), Esther (protocol) | Per-regime results only | Unseen-variant × unseen-seed suite, per-cell reporting |
| R6 | Mixture retraining retention; EWC/adapters add beyond mixture? | Esther (protocol), Sourav (methods) | Never measured (S7 prerequisite) | Frozen vs new-only vs mixture vs mixture+EWC |
| R7 | Messaging helps under bandwidth budget? | Sourav | No channel (S6 prerequisite) | S6 ablation, identical policies |
| R8 | Deck numbers: <100 ms end-to-end, <5 s MTTR, >90% FP ↓ | Esther (measurement) | No p50/p95, no wall-clock protocol, FP undefined | D10+D11 first; then measure, publish whatever comes out |
| R9 | LLM Red novel exploit discovery / payload mutation / zero-day | — | Absent; unsafe as deliverable | Reframe as R5. Do not attempt as written |
| R10 | CAGE4 → lab transfer of learned weights | Sourav | Different obs/actions; expected negative | Adapter+retrain in twin/lab; measure delta vs from-scratch |
| R11 | **LLM-guided program evolution**: evolve Lancer-style defender programs + scorer params (FunSearch-shaped), simulator fitness, LLM proposes diffs between generations | **Sourav** (Blue programs) | No ES/GA code; Lancer program + paired evaluator + parallel eval exist | Pilot: structured-param genome first (safe), then sandboxed LLM code mutations; gate = fresh-block win vs Lancer at equal compute; selection-noise controls (rotating fitness seeds, untouched confirm) |
| R12 | **Co-evolution of Red configs**: LLM/scripted generation of versioned Red strategy configs, fitness vs frozen Blue set, quality-diversity/PSRO archive | **Abhinav** | Red regimes are 2 scripted only; PSRO/ACCEL surveyed not built | Pool v2 configs (regime/rate/duration params) + league evaluation each generation; feeds S7/R5 |
| R13 | Offline-to-online off-policy (RLPD-style) for discrete masked actions, later lab fine-tuning on scarce real data | Sourav | PPO on-policy diverged/destroyed BC; OP3 logs exist (28,728 ticks) | Discrete-mask adaptation prototype on existing logs vs BC/PPO at equal env steps |

## Tier 4 — Reword or drop

| Deck phrase | Replacement |
|---|---|
| "Mutates payloads / zero-day" | "LLM selects among validated attack strategies; generalisation on held-out strategies (R5)" |
| "Sub-second cooperative containment under bandwidth limits" | "Local actors per zone; budgeted messaging measured by ablation (R7)" |
| ">90% alert-fatigue reduction" | "FP rate per [D11 unit] on held-out lab episodes (R8)" |
| "Federated MARL / K8s meshes / production air-gap" | Future scope, one line; air-gap claimed only after S1 tests pass |
| "Demonstrated co-evolution" | Claim only after S7's 3 recorded generations — with R11/R12 as the *mechanism* that generates new candidates |

---

## 4-person parallel plan (conflict-minimal)

### Ground rules (Gate G0 first, ~2–3 days)

1. **Integrate before splitting:** PR stack `phase-one-final-review` +
   `blue/xai-factual-slice` → `main` (D1). All four branch from the new
   `main` tip. Nobody branches off the stale Oct-27 `main` again.
2. **Exclusive ownership** per the table at top. Cross-lane changes via PR
   to the owner, never direct pushes. Shared files (`docs/contracts.md`,
   `blue/core/wrapper.py` obs/action shapes, seed ledger): producer-first
   per `docs/coordination/TEMPLATE.md`, additive before breaking.
3. **Interface freeze (D2) before parallel builds:** Esther publishes
   contract v1 (obs/action/log schemas + protected seed blocks); Rohit's
   twin/lab (D4/D5/D8) and Sourav's adapter (S5) code *against v1 only*.
   Schema changes after freeze = version bump + migration note.
4. **Seed discipline:** Esther owns the ledger gate — every run checks
   `seed_audit` free blocks; confirm block 8481–8500 stays closed until a
   pre-registered gate passes. (The discarded Dec-10 attempt that touched
   it is the cautionary tale, already recorded in the manifest.)
5. **Weekly integration:** each lane merges to its task branch → Friday
   integration PR to `main` (Esther = integrator on rotation); owned-file
   rule makes conflicts rare and review obvious.

### Lanes

**Sourav — Blue + RL research (simulator-side, no lab dependency)**
Owned: `blue/**`. Sprint 1: D10 benchmark + R11 pilot setup (structured-genome
evolution of Lancer params; equal-compute vs main32 baseline
pre-registered). Sprint 2: R13 RLPD-style prototype on OP3 logs; R1 new
pre-reg design. Consumes: D2 contract. Exposes: lab policy interface (S5),
gen-1 cycle training runs for Esther's S7.

**Rohit — Environment / real lab (hardware-side, independent of RL)**
Owned: `environment/**`, runtime files. Sprint 1: D15 packaging + D5
(single Juice Shop, internal net, daemon issue resolved) + D4 twin port
with ground-truth flags stripped. Sprint 2: D6→D7→D8 with Abhinav/Esther,
S3a packet features, S11 twin-fidelity harness. Exposes: `LabEnv` +
`JuiceTwinEnv` behind D2 contract.

**Abhinav — Red + co-evolution (attacker-side)**
Owned: `red/**`, lab attacker scripts. Sprint 1: D16 clean LLM-Red rerun +
D6 scripted HTTP attacks (against Rohit's D5 container). Sprint 2: S2
LLM-over-HTTP (modules only), R12 Red-config pool v2 + league scoring for
Esther's loop. Exposes: versioned Red configs (never action sequences).

**Esther — Evaluation / loop / audit (the connective tissue)**
Owned: `loop_eval/**`, `docs/contracts.md`, seed ledger, SIEM config.
Sprint 1: D2 contract v1 + D3 (fold her SIEM metrics into new `loop_eval/`)
+ D14 (record gen-1 verdict when the run finishes). Sprint 2: D11 metrics,
D13 SIEM smoke, S7 generation ops + R6 protocol, D12 MITRE table.
Exposes: evaluator + gate every other lane is judged by.

### Dependency graph (only true blockers)

```
G0 merge ──▶ D2 contract ─┬─▶ D4 twin ──▶ S11 fidelity ──▶ (R10, lab fine-tune)
                          ├─▶ D5 lab ──▶ D6 attacks ──▶ D7/D8 ──▶ D9 ──▶ S5 adapter
                          └─▶ S5 lab adapter
D14 gen-1 verdict ──▶ S7 gens 2–3 ──▶ R6 retention study
R12 Red pool v2 ────▶ S7 generations (feeds new suites)
R11/R13 (Sourav) ─── independent, simulator-only, feed S7 candidates
```

**Minimal end-to-end demo** (unchanged): D5→D6→D7→D8→D9 with dashboard
pointed at the lab; then S2 (LLM picks attacks), D13/S9 (SIEM), and only
then R1/R11 claims. Stopping after D9 already gives a truthful demo:
*real attack, real logs, real response, measured seconds.*

## Appendix — evidence index

- Stack: `main@926e7c3` ← `phase-one-final-review@7210506` ←
  `blue/xai-factual-slice@ae372c1` (XAI, `loop_eval/closed_loop.py`,
  gen-1 freeze `docs/proposals/manifests/closed-loop-real-20261216.json`).
- Held-out negative: `docs/status/heldout-and-closedloop-20261210.md` on
  xai branch; change log `project-status-remaining-work-xai.md` (000–007).
- Simulator: `blue/core/{wrapper,masking,obs_features,baselines,telemetry}.py`;
  XAI: `blue/xai.py`, `blue/xai_capture.py`; Red: `red/{strategy_adapter,planned_agent,llm_agent,blue_env}.py`.
- Unmerged inputs: `origin/environment/owasp-juice-shop:environment/owasp/`
  (simulated twin design), `origin/ml-anomaly-scoring:loop_eval/` (Esther's
  SIEM/metrics, old paths).
- Governance: `AGENTS.md`, `docs/contracts.md`, `docs/implementation-plan.md`
  (M0–M5), `docs/archive/blue-agent-plan.md`, `docs/reviews/phase-one-final-review-analysis.md` §5.
