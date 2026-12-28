# Held-out evaluation + closed-loop retraining (2026-12-10)

Branch `blue/xai-factual-slice` (from `phase-one-final-review`). Two project
steps were executed: a clean held-out evaluation of the SetActor/attention
architecture screen (#2) and a runnable, tested closed-loop adversarial
retraining driver with a mechanics smoke (#3). Neither is a claim of a robust
learned win.

## #2 Clean held-out evaluation of the SetActor/attention screen

- **Actor of interest:** the fixed 0.5 SetActor + candidate-attention blend
  (`fixed_s0`), plus its `set_s0` and `hybrid_s0` siblings, all trained on RNG 0
  from the frozen gate-ablation schedule (train seeds 8465–8472, source commit
  `926e7c3`, scorer SHA-256 `ec4026a3…02fcd`).
- **Held-out block:** evaluation seeds **8417–8432** (16 seeds), run under **both**
  Discovery and Finite Red, 400 steps, coverage guard on. This is the block the
  gate-ablation proposal pre-registered (`blue-gate-ablation-experiment-20261025.md`).
- **Controls per seed:** strict Lancer + coverage guard, and each arm's own
  untrained initialization, produced by
  `blue.training.architecture_compare eval`.
- **Analysis:** `loop_eval.analyze_arch_eval` — paired per-seed native-return
  differences, paired bootstrap (10 000 reps, seed 20261025), no pooling of eval
  seeds as independent trained models.
- **Cost:** 3 arms × 16 seeds × 2 Red regimes × 3 policies, three workers at one
  CPU thread each, ~30 min wall-clock.

### Result (single training RNG — descriptive, not confirmation)

Paired native-return difference (learned − control); higher is better.

| Comparison | Macro | Discovery mean [95% CI] | Finite mean [95% CI] |
|---|---:|---:|---:|
| fixed − Lancer | **−0.09** | +0.25 [−9.2, +9.9] | −0.44 [−27.6, +26.3] |
| set − Lancer | −1.06 | +5.00 [−8.2, +20.4] | −7.12 [−41.0, +24.0] |
| hybrid − Lancer | +7.41 | +10.25 [−5.8, +28.9] | +4.56 [−21.0, +28.8] |
| hybrid − fixed | +7.50 | +10.00 [−0.4, +22.0] | +5.00 [−5.8, +16.4] |
| fixed − untrained | −2.94 | −2.31 [−9.6, +2.5] | −3.56 [−15.4, +6.4] |

- The previously reported **+12.2 fixed-0.5 lead over Lancer is NOT reproduced**
  on this held-out block; the fixed blend is statistically indistinguishable from
  Lancer+guard in both Red regimes (macro −0.09, every interval crosses zero).
- The learned gate (`hybrid`) is descriptively ahead of both fixed (+7.50) and
  Lancer (+7.41) but **every interval still crosses zero**, so this is neither a
  gain nor a confirmed null. It needed the two-RNG confirmation the proposal
  required; only RNG 0 artifacts exist locally.
- **Verdict: the honest bar is not met.** Lancer + coverage guard remains the
  defensible deployable baseline. No robust learned Blue win is established.

### Seed caveat

`blue.training.seed_audit` flags 8417–8432 as "declared" by
`architecture_gate_analysis.py` and `harness_bc_redsuite.py`. Those are
declarations, not runs; neither has committed evaluation output. 8417–8432 is
the gate-ablation's own pre-registered held-out block, so it was used as such and
is recorded here. A future confirmation must use a fresh, separately audited
block.

## #3 Versioned closed-loop adversarial retraining

New Evaluation-owned driver: `loop_eval/closed_loop.py` (schema
`cyberally-closed-loop-v1`).

- **Cycle:** freeze a scenario-pool generation (Red regimes + disjoint
  train/new/old/retention seed suites) → generate one candidate model per
  independent training RNG → retrain Blue with the strict Lancer coverage guard
  active (already the `StrictHarnessPolicy` default) → evaluate candidate on the
  fresh **new**, **old** and **retention** suites → predeclared paired gate →
  promote/reject → write a versioned manifest.
- **Gate:** promote only if the new-suite paired lower bound (vs Lancer+guard) is
  `> min_new_lower_bound` (default 0) **and** old/retention do not regress beyond
  `max_regression` (default 10). Training return alone never promotes.
- **Manifest:** pool/generation, parent generation, Red schedule, seed plan,
  source commit, per-candidate actor SHA-256, per-suite stats and the decision.
- **Tests:** `loop_eval/tests` → **15 passed** (seed-plan validation incl.
  protected blocks, candidate generation, bootstrap, promote/reject gate,
  retention-regression rejection, cycle orchestration + manifest).
- **Skeleton:** `docs/proposals/manifests/closed-loop-skeleton-20261210.json`
  (status "skeleton, not frozen"; dev seeds 7632–7639 audited free for a
  mechanics smoke only).
- **Smoke (mechanics, not a result):** one candidate, 1 iteration × 2 episodes ×
  60 steps, dev seeds. Train → eval(new/old/retention) → gate → `rejected`
  (new-suite lower bound −2.50 ≤ 0), with a complete `cycle_manifest.json`. This
  validates the pipeline; it is not evidence about policy quality.

### What is still not done

- A real closed-loop cycle (fresh audited seeds, multi-RNG candidates, retention
  over generations, promote/reject across ≥2 generations) is **compute-bound**
  and not run here. The driver, gate, manifests and tests are in place to run it.
- Red "candidates" are versioned scripted regimes/schedules and scenario-variant
  seed pools — not payload mutation, exploit chaining or LLM-driven change.
- Confirmation of the `hybrid` learned-gate hinting needs a second training RNG
  and a fresh audited block.

## Validation run this session

- `.venv-train` `pytest loop_eval/tests blue/tests_blue/test_xai.py -q` → **19
  passed**.
- `scripts/check_source.py` → 372 tracked Python files syntax-OK.
- `git diff --check` clean.
- Held-out eval reports and analysis: `blue/results/architecture_gate_ablation_v1/`
  (gitignored); analysis JSON `analysis_heldout.json`.
- Closed-loop smoke manifest: `blue/results/closed_loop/smoke-1/cycle_manifest.json`
  (gitignored).
