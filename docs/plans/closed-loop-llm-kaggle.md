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
# Defaults: deterministic single fixed config (LLM off), 200-step horizon,
# 50 iterations x 8 episodes, generations 10, one candidate per generation.
python scripts/kaggle_closed_loop_llm.py \
  --mode dry-run \
  --out /kaggle/working/closed_loop_llm
```

### Real with local Ollama (small, expensive)

LLM proposals stay off by default until the fixed deterministic config
reliably beats the untrained heuristic. To re-enable exploration:
Requires CAGE4 + torch environment plus a local Ollama endpoint. The LLM is
called only once per candidate proposal (JSON schema constrained); training and
evaluation execute separately through `blue.training.architecture_compare`.

```bash
python scripts/kaggle_closed_loop_llm.py \
  --mode run \
  --candidate-provider ollama \
  --ollama-model qwen2.5:3b \
  --ollama-endpoint http://127.0.0.1:11434 \
  --generations 4 \
  --candidates-per-generation 3 \
  --train-seeds 8201 8202 8203 8204 \
  --new-eval-seeds 8205 8206 \
  --old-eval-seeds 8207 8208 \
  --retention-seeds 8209 8210 \
  --seed-hold-generations 1 \
  --device cuda \
  --iters 50 --eps-per-iter 8 --steps 200 \
  --llm-min-iters 50 --llm-max-iters 100 \
  --llm-min-eps-per-iter 8 --llm-max-eps-per-iter 8 \
  --llm-min-steps 200 --llm-max-steps 200 \
  --out /kaggle/working/closed_loop_llm
```

Seed offsets are derived automatically from the declared seed plan span
(max base seed - min base seed + 1): `--seed-hold-generations` reuses the same
seed block for that many generations, then shifts the entire block by the full
span. With the default base (span 10) and `--seed-hold-generations 1`,
generation 1 uses 8201-8210, generation 2 uses 8211-8220, and so on, so training
and evaluation seeds never repeat across generations.
Evaluation horizon (`--steps 200`) is fixed for every candidate; `iters` and
`eps_per_iter` control PPO iterations on the fixed training seeds. `--device
cuda` runs the PPO update on GPU when available (`--device cpu` forces CPU; the
CybORG simulator itself remains CPU-bound).

The LLM proposal step (`loop_eval/llm_candidates.py`) validates every response
against a strict JSON schema: `arch` in `fixed|set|hybrid`, bounded
`training_rng`, `iters`, even `eps_per_iter`, `steps`, and a bounded `notes`
string. Any unexpected/missing field or out-of-range value is rejected and
logged. Accepted LLM genomes become the actual training candidates via
`loop_eval.closed_loop.prepare_explicit_candidates`; candidate-controlled paths,
seed suites and carry-forward init directories are still assigned by the driver.
Every attempt is appended to `llm_calls.jsonl` with model name/digest, Ollama
version, prompt hash, raw response, response hash, bounds, usage and
accept/reject reason.

Scale `--generations` upward only after smoke + one real gated generation is reproducible.

### Kaggle kernel (`kaggle/closed-loop-llm/`)

`kaggle_closed_loop_llm_smoke.py` clones the task branch, installs CAGE4 (and
pins `scikit-learn==1.7.2` to match the scorer pickle), extracts the pinned
`blue/results/event_time_rl/scorer.pkl` from the tracked
`blue/assets/dashboard-models.zip` bundle (verifying its SHA-256), installs
`zstd` if needed and Ollama if missing, starts a local server, pulls
`qwen2.5:3b` (checking both `name` and `model` fields in `/api/tags`), and runs
the real orchestrator with `--candidate-provider ollama`. The kernel metadata
enables GPU (`enable_gpu: true`) and the orchestrator passes `--device cuda`
(or set `CYBERALLY_DEVICE=cpu` to force CPU). Default real-kernel budget is 4
generations × 3 candidates with `--seed-hold-generations 2`, LLM-bounded
`iters<=4`, `eps_per_iter<=2`, `steps<=200`, and `max_requests` scaled from
generations × candidates. Weights remain out of Git; the archive is the only
tracked copy.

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

This repo has closed-loop eval plumbing and a wired local-Ollama candidate
proposer, but no proven LLM self-evolving winner. The Kaggle runner added with
this plan is for **orchestration/smoke and bounded candidate generation**; real
large-scale training requires longer Kaggle runs and should be promoted only on
held-out gates.

Recorded real runs:
- v2 (`kaggle/closed-loop-llm`, deterministic fallback proposal, 2 generations
  × 1 candidate, 2 iters × 2 eps × 200 steps): real CAGE4 train/eval completed;
  both generations rejected by the held-out gate (gen-1 new mean −9.75, CI
  [−35.25, 9.5]; gen-2 new mean −13.5, CI [−35.25, −1.75], old regression
  −11.5). This run did **not** include an LLM.
- v3: failed during setup because the Kaggle image lacked `zstd` for the
  Ollama installer (fixed by installing `zstd` first).
- v4: Ollama pulled `qwen2.5:3b` but the readiness check only read `name` from
  `/api/tags` (newer Ollama can return `model`), so it exited before running;
  fixed by accepting either field.
- Local real tiny Ollama run (1 generation × 1 candidate, `qwen2.5:3b`,
  1 iter × 2 eps × 40 steps): Ollama proposed `fixed`, rng 0, and drove real
  CAGE4 train/eval; gate rejected (new-suite mean 0.0, CI [−0.75, 0.75]).
- v5 (4 generations × 3 candidates, `qwen2.5:3b`, `--device cuda`,
  `--seed-hold-generations 2`): GPU detected (Tesla T4, torch 2.11.0+cu130),
  `ollama pull qwen2.5:3b` succeeded, but `/api/tags` returned no models even
  with the custom `OLLAMA_MODELS` path. v6 drops the custom model-dir override,
  prints raw `/api/tags`/`ollama list`/model-store diagnostics, runs a direct
  `/api/chat` smoke before training, and falls back to `/api/show` in the
  candidate client if `/api/tags` omits an otherwise working model.
