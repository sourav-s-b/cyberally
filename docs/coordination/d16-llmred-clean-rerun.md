# Proposal: red-d16-llmred-clean-rerun

- Status: **draft — blocked on seed allocation, model pin, and artifact decisions**
- Author role and branch: **Red (Abhinav)**; intended branch
  `red/d16-llmred-clean-rerun`, cut **after** Gate G0 (D1) lands. This draft
  currently lives on the `blue/xai-factual-slice` checkout and must not be
  committed to `main`.
- Producer and affected consumers: **Producer** Red (`red/**`); **consumers**
  Evaluation (protocol + seed ledger sign-off), Blue (actor/risk artifacts),
  Environment (runtime + Ollama model).
- Related: `docs/plans/layer1-feasibility-task-list.md` D16;
  `docs/status/blue-llmred-evaluation.md` §"Fresh 24-seed block";
  `docs/status/blue-seed-ledger-20261007.md`;
  `docs/reviews/phase-one-final-review-analysis.md` §5.

## Problem and current behavior

The only 24-seed LLM-Red comparison (seeds **7641–7664**) is
**source-caveated**: rows 0–42 were produced by an uncommitted evaluator that
no longer exists (`recovered_from`), rows 43–47 by committed code. It is also
one checkpoint from one training seed. D16 exists to remove that caveat with a
full clean rerun of all **48 episodes** (24 seeds × 2 arms) from committed code.

### Verified blockers (2026-12-16, this machine)

| Item | Finding | Impact |
|---|---|---|
| Model | Ollama has only `qwen3.5:4b`. Historical pinned attackers `llama3.1:8b` / `qwen2.5:3b` are **not installed**. | A model change is a **new attacker regime**; old numbers cannot be reused as a baseline. |
| Seeds | `seed_audit --check 7641 7664` → **CONTAMINATED, 24/24 used**. `--free-blocks 24` shows the only non-reserved 24-run is `8469–8500`; of that, `8481–8500` is the **confirm-only** block. So only `8469–8480` (12) is usable. | **No clean 24-seed block currently exists.** |
| Actor | `blue/results/ablation_risk/real_s0/actor.th` is **missing**. Available: `gpt_harness/v2_sensitivity/reference_s0`, `architecture_gate_ablation_v1/{set,fixed,hybrid}_s0`. | Exact historical checkpoint cannot be rerun as-is. |
| Risk model | `blue/results/risk_model_v2.pkl` is **missing**; only `blue/results/event_time_rl/scorer.pkl` exists. | `--ablation real` default cannot load; `--ablation zero` changes the experiment. |
| Compute | Real closed-loop cycle `real-fixed-gen1-20261216` is running on this box. | Do **not** run D16 concurrently (CPU + Ollama contention); D16 is ~50 min of inference. |

## Proposed run contract (freeze only after the decisions below)

Evaluator: `blue/training/llmred_eval.py` (committed; records `run_fingerprint`,
per-episode partial JSONL, source hashes, model digest, reserved-block refusal).

```powershell
.\.venv-train\Scripts\python.exe -m blue.training.llmred_eval `
  --actor <decided checkpoint dir> `
  --seeds <24 fresh audited seeds> `
  --model <pinned installed model> `
  --arms lancer actor_guard `
  --max-requests 36 --plans-per-agent 2 --plan-interval 20 `
  --steps 400 `
  --risk-model <decided artifact> --ablation <real|zero> `
  --out blue/results/llmred/d16_clean_<date>.json
```

- **Arms:** `lancer` vs `actor_guard` only → 24 × 2 = **48 episodes**, matching
  the historical table and its paired `actor_guard − lancer` contrast.
- **Horizon:** 400 native steps; reserved final block `7809–8200` untouched
  (the script refuses it in code).
- **Stats:** paired per-seed difference, mean, sd, paired 95% CI (df=23),
  seeds won /24. Per-episode `*.partial.jsonl` retained. No selected-best
  episode.
- **Provenance:** commit SHA, source hashes, model digest, planner config,
  actor/risk SHA-256, seed list — all inside the output JSON.

### Acceptance (D16 "done")

1. 48/48 episodes from **committed** code at a recorded SHA, no `recovered_from`.
2. Seed block audited **FREE** immediately before freeze; not `7641–7664`.
3. Result (ridiculous or null) written to `docs/status/red.md` with numbers,
   not weights; `blue/results/**` stays gitignored.
4. Model/checkpoint/risk choices recorded as a **new protocol**, not blended
   with the historical 7641–7664 numbers.

## Required decisions before freezing

| # | Decision | Owner | Recommendation |
|---|---|---|---|
| 1 | Allocate a clean 24-seed block | **Esther** (seed ledger) | Open `8481–8500` only under a pre-registered gate, or allocate 12 fresh seeds to pair with `8469–8480`; never reuse `7641–7664`. |
| 2 | Pin the attacker model | **Abhinav + Esther** | Pull and pin the historical model (`llama3.1:8b` digest `46e0c10c039e…` or `qwen2.5:3b`) to stay comparable; else pre-register `qwen3.5:4b` as a clearly new regime. |
| 3 | Actor + risk artifacts | **Sourav** | Provide `real_s0` + `risk_model_v2.pkl`, or explicitly sign off `reference_s0` + `event_time_rl/scorer.pkl` (or `--ablation zero`) as a new protocol. |

## Required branch changes

| Role | Files/behavior | Dependency | Acceptance test |
|---|---|---|---|
| Red | freeze manifest under `docs/proposals/manifests/`; run evaluator; report | decisions 1–3 | 48/48 episodes; JSON parses; hashes recorded |
| Evaluation | seed allocation + protocol sign-off; verify no reserved seed | decision 1 | `seed_audit --check` FREE immediately pre-run |
| Blue | actor/risk artifacts or sign-off | decision 3 | `actor.th` + risk artifact load |

## Merge and migration order

Docs-only on `red/d16-llmred-clean-rerun` until G0 (D1) merges the stack into
`main`. Then freeze the manifest, run D16, and record the verdict. No `main`
push without review; no weights in Git.

## Validation and decision

Pending. Nothing here is a result yet. This draft records the protocol and the
blockers so the three owners can unblock D16 without re-deriving them.
