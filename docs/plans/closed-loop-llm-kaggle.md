# Closed-loop LLM evolution plan (Kaggle, CAGE4 target)

Date: 2026-12-29
Status: draft (runnable smoke/plumbing only; not a promoted self-evolving defender)
Owner: Blue/Eval (shared with Red for attacker-pool variants)

## 0. Dashboard target (checked)

Current dashboard target is **CAGE4 simulator** (not live Juice Shop):

- `blue/dashboard_server.py` runs CAGE4 episodes through `blue.core.wrapper` (`reset`, `policy.select`, `env.step`).
- `blue/core/wrapper.py` wraps `CybORG` CAGE4 (`EnterpriseScenarioGenerator`, CAGE4 red agents).
- Lab Audit shows real-lab/two-tier defense logs; it does not control the CAGE4 sim.

Therefore the closed-loop training/evolution target for Kaggle is **CAGE4**. Juice Shop lab is a demo/eval target, not the generation engine.

## 1. Existing docs/code (checked)

- `loop_eval/closed_loop.py` already provides versioned closed-loop plumbing:
  - `plan/run/evolve`
  - frozen seed plans, protected seed blocks
  - predeclared promotion gate (`min_new_lower_bound`, `max_regression`, `mean|credible` retention)
  - paired suite stats + bootstrap CI
  - manifest/cycle report with commit/hash/seed records
  - reuses `blue.training.architecture_compare` train/eval CLIs
- `docs/plans/updated-task-list-20261216.md`:
  - **S7**: >=3 closed-loop generations with promote/reject + retention.
  - **R11**: LLM-guided program evolution (bounded params first; LLM proposes diffs between generations).
  - **R12**: co-evolution of Red configs.
- `docs/plans/mini-soc-finish-plan.md`: LLM-red retraining and R11/R12 campaigns were cut from the mini-SOC finish sprint; no self-evolving win is claimed.

Gap: no end-to-end **LLM candidate generator + Kaggle orchestration** wired to closed-loop gates.

## 2. Goal

Run many Kaggle generations that propose bounded CAGE4 defender/red candidates, evaluate them with fixed held-out gates, and keep only promoted candidates.

This is an experiment pipeline, not autonomous production self-evolution.

## 3. Safety / claims

- LLM is **offline candidate generator only** (never inside episode step loop).
- LLM output must validate against a bounded schema; invalid output is discarded.
- No arbitrary code execution, no shell commands from LLM output.
- No external target attacks; CAGE4 sim only (OWASP twin optional later).
- No promotion from training return alone.
- Protected seed blocks from `loop_eval/closed_loop.py` are never used.
- Artifacts: manifests/metrics/reports only in Git; weights/logs stay in Kaggle output.

## 4. Candidate schema (bounded)

Stage 1 (safe): parameter/config genome, not raw code.

```json
{
  "schema_version": "cyberally-llm-candidate-v1",
  "candidate_id": "g003-c017",
  "generation": 3,
  "parent_id": "g002-c004",
  "target": "cage4",
  "kind": "defender_config",
  "base": "strict_lancer|athena|fixed_ppo",
  "params": {
    "arch": "fixed|set|hybrid",
    "training_rng": 0,
    "iters": 6,
    "eps_per_iter": 4,
    "steps": 400,
    "init_model_dir": null
  },
  "llm": {"provider": "...", "model": "...", "prompt_hash": "..."},
  "notes": "short reason"
}
```

Stage 2 (later, gated): sandboxed code diff mutation for Lancer-style program only; requires tests + simulator gate + human review before merge.

## 5. Generation loop

For generation `g`:

1. **Freeze**: repo commit, pool id/generation, seed plan, baselines, gate thresholds.
2. **Propose**: LLM generates K bounded candidates from parent + last metrics/failures.
3. **Validate**: schema/range check; dedupe; reject invalid.
4. **Screen**: cheap CAGE4 eval on fixed dev seeds (or dry-run manifest only for plumbing).
5. **Train**: top M candidates only; fresh on-policy rollouts.
6. **Evaluate**: paired held-out `new/old/retention` suites vs control (`strict_lancer`) and Athena baseline.
7. **Gate**:
   - promote if `new` lower CI bound > `min_new_lower_bound`
   - reject if `old` or `retention` regresses beyond `max_regression` (credible gate preferred)
8. **Record**: manifest + cycle report + candidate JSON.
9. **Select parents**: promoted/best non-regressing candidates become next parents.
10. **Repeat** until N generations or stop-on-reject.

## 6. Kaggle execution

### Smoke (plumbing)
Runs orchestration + manifests only (`--dry-run`) to validate generation loop, seed disjointness, and artifact writing.

```bash
python scripts/kaggle_closed_loop_llm.py \
  --mode dry-run \
  --generations 10 \
  --candidates-per-generation 8 \
  --out /kaggle/working/closed_loop_llm
```

### Real (small, expensive)
Requires CAGE4 + torch environment in Kaggle image.

```bash
python scripts/kaggle_closed_loop_llm.py \
  --mode run \
  --generations 3 \
  --candidates-per-generation 4 \
  --train-seeds 8201 8202 8203 8204 \
  --new-eval-seeds 8205 8206 \
  --old-eval-seeds 8207 8208 \
  --retention-seeds 8209 8210 \
  --seed-offset-step 3 \
  --iters 6 --eps-per-iter 4 --steps 400 \
  --out /kaggle/working/closed_loop_llm
```

Scale `--generations` upward only after smoke + one real gated generation is reproducible.

### Kaggle kernel (`kaggle/closed-loop-llm/`)

`kaggle_closed_loop_llm_smoke.py` clones the task branch, installs CAGE4, and
extracts the pinned `blue/results/event_time_rl/scorer.pkl` from the tracked
`blue/assets/dashboard-models.zip` bundle (verifying its SHA-256) before
running the real orchestrator. Weights remain out of Git; the archive is the
only tracked copy. Default real-kernel budget is intentionally small
(2 generations, 2 iterations, 2 episodes/iter, 200 steps) so a gated run
finishes in Kaggle's CPU session; scale via env vars or the CLI once the
plumbing is verified.

## 7. Metrics / manifest

Per generation record:
- commit, Kaggle run id, LLM model/prompt hash (or `deterministic` generator)
- candidate params
- train/new/old/retention seeds
- baseline metrics (Sleep/random/round_robin/strict_lancer/Athena where available)
- paired deltas + bootstrap CI
- decision: promote/reject + reason
- artifact path

## 8. Promotion rule

Default to Athena/strict_lancer baseline; do not replace dashboard default unless:
- held-out `new` improves over control by predeclared gate,
- no unacceptable `old/retention` regression,
- result reproduced on fresh seeds,
- manifest/report committed (numbers only).

## 9. Current limitation

This repo has closed-loop eval plumbing but no proven LLM self-evolving winner. The Kaggle runner added with this plan is for **orchestration/smoke and bounded candidate generation**; real large-scale training requires Kaggle GPU time and should be promoted only on held-out gates.
