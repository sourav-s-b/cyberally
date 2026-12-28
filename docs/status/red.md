# Red handoff

## Planner-config canonicalization, 2026-12-17

- Task (updated-task-list, owner Abhinav): resolve Red code defaults
  (`interval=12`, `max_plans_per_agent=4`, `max_requests=72`) vs the dashboard
  cap (2 plans, 12-turn interval, 12 requests) and the evaluator protocol.
- Decision: canonical is the frozen LLM-Red evaluation protocol —
  **36 global requests, 2 plans per agent, 20 actionable turns** (recorded in
  `docs/status/blue-llmred-evaluation.md` and the D16 manifest).
- Changed: `red/planned_agent.py` `PlannerConfig` defaults (`20`/`2`);
  `red/main.py` CLI defaults (`36`/`2`/`20`); `red/blue_env.py` default
  `max_requests=36`; `blue/dashboard_server.py` constants (`36`/`20`/`2`);
  `blue/tests_blue/test_dashboard_llm_trace.py` expected interval `20`.
- Recorded in `docs/current-state.md` section 7. Historical runs keep their own
  recorded configs. The dashboard remains a bounded planner.
- Cross-lane note: dashboard/test changes are Blue-owned; they implement the
  Abhinav-owned config decision and need Blue review before merge.
- Validation: `pytest red/tests blue/tests_blue/test_dashboard_llm_trace.py`
  **82 passed**; `scripts/check_source.py` syntax OK.

## S2 HTTP attack-planner scaffold, 2026-12-17

- What: `red/attacks/planner.py` — bounded LLM planner selecting among the D6
  modules (`sqli-product-search`, `broken-auth-whoami`, `idor-user-object`,
  `xss-product-review`). Allow-listed parameters only (IDs/token); raw payload
  keys (`sqli_payload`, `xss_marker`) are rejected. Every plan is validated
  against the module catalogue (availability + parameter shape) before
  execution; invalid proposals are recorded, never executed. Per-turn trace
  stores parameter **keys**, planner/attack latency, request counts, and
  `executed_invalid_actions: 0`; no bodies, raw output, or secrets.
- Why: S2 was blocked on a live D5 container, but its planner/validation/trace
  logic can be built and tested against the D6 scaffold with a fixture client
  and transport (no Ollama/model or network run).
- Files: `red/attacks/planner.py`, `red/attacks/__init__.py`,
  `red/attacks/README.md`, `red/tests/test_attack_planner.py`.
- Validation: `pytest red/tests` + dashboard trace test **82 passed**
  (16 new planner/validation cases); `scripts/check_source.py` syntax OK on
  380 tracked files (new files syntax-checked by import in tests).
- Not done: live end-to-end run against a real model and the D5 Juice Shop
  container; D7 episode-runner wiring; validated Juice Shop paths/payloads.
  Tests do not claim real attack success or model behaviour.
- Next: after D5 exists, run the planner against the real container, validate
  module paths/payloads, and record the first S2 episode with latency.

## D6 attack-module scaffold, 2026-12-16

- What: `red/attacks/` — 4 scripted HTTP attacks aligned to D4 `RedAction`
  (`sql_injection`, `broken_authentication`, `idor`, `xss`) with deterministic
  control-vs-probe checks; stdlib `UrllibTransport` restricted to
  loopback/RFC1918 unless `--allow-host`; timestamped JSONL evidence; CLI
  (`python -m red.attacks`); tests.
- Why: D6 needs objective success/fail per attack; live wiring is blocked on
  Rohit's D5 Juice Shop container and D4/D2 freeze.
- Files: `red/attacks/{spec,transport,modules,runner,__init__,__main__}.py`,
  `red/attacks/README.md`, `red/tests/test_attacks.py`.
- The Juice Shop paths/payloads are **candidates**, not validated against a real
  image yet. IDOR requires `--param idor_token=...`; otherwise it is recorded as
  `skipped`, not failed.
- Validation: `pytest red/tests` **64 passed** (8 new); `scripts/check_source.py`
  OK (380 tracked files); `python -m red.attacks --list` prints 4 modules.
- Not done: live D5 run, D7 episode-runner integration, S2 LLM planner; no
  external targets.
- Next: validate paths/payloads against D5, then wire the modules into S2.

## D16 clean LLM-Red rerun protocol, 2026-12-16

- Intended branch `red/d16-llmred-clean-rerun` after Gate G0 (D1). This entry is
  drafted on the `blue/xai-factual-slice` checkout and must not go to `main`.
- Drafted `docs/coordination/d16-llmred-clean-rerun.md` and the skeleton
  `docs/proposals/manifests/d16-llmred-clean-rerun-skeleton-20261216.json`.
  Neither is frozen; **no run launched**.
- Purpose: remove the `recovered_from` caveat on the 24-seed block (7641–7664)
  with 48/48 committed-code episodes (`blue.training.llmred_eval`, arms
  `lancer` + `actor_guard`, 400 steps).
- Blockers verified on this machine: only `qwen3.5:4b` is installed (historical
  `llama3.1:8b`/`qwen2.5:3b` absent); 7641–7664 is **CONTAMINATED** (24/24);
  `seed_audit --free-blocks 24` leaves only `8469–8480` usable because
  `8481–8500` is confirm-only; `ablation_risk/real_s0/actor.th` and
  `risk_model_v2.pkl` are missing (available: `reference_s0`, `set_s0`,
  `fixed_s0`, `hybrid_s0` and `event_time_rl/scorer.pkl`).
- Next: Esther allocates a clean 24-seed block; Abhinav + Esther pin the model;
  Sourav provides or signs off the actor/risk artifacts. Then freeze and run,
  after the active `real-fixed-gen1-20261216` cycle finishes.
- Validation: none (draft only). Planned command is in the coordination doc.

## LLM main attacker and Blue Lancer integration, 2026-10-07

- Working branch: `red/blue-lancer-comparison`, isolated worktree
  `C:/Projects/cyberally/runs/red-blue-test`. Exact Blue dependency fetched from
  GitHub: `3096f068f43aa461ac3fe5e659c2e24e6aa86188`
  (`blue/metric-repair-maxage`). Root dirty Blue checkout preserved.
- Prior Red source: `red/llm-adapter` based on
  `6d160cb74f01364228cfeda56eb0fbb78b8f3be4`, with local prototype files copied
  explicitly. User authorized publication of this tested integration on the
  task branch on 2026-10-07; no merge into main is authorized or performed.
- Delivered: observation-only LLM strategy planning, persistent native host
  knowledge, validated tactical action execution, observed-decoy exclusion,
  per-agent/episode planning quotas, pending handling and full memory reset.
  Failed planning retains the prior plan and tactical execution; no
  DiscoveryFSRed fallback. Upstream generic knowledge transitions are reused
  under existing attribution; simulator sources remain unchanged.
- Main entry: `python -m red.main` defaults to LLM Red vs `hybrid_lancer_v2`;
  `--compare` explicitly adds DiscoveryFSRed and the fixed-spread tactical
  ablation. Lancer is the local no-decoy variant, not published-Lancer parity.
  `red.blue_env.CC4LLMEnv` is the tested default-LLM Blue environment entry;
  existing training registries/configs still need explicit selection. No
  retraining run is claimed.
- Additive Blue diff: optional `red_agent_class` injection in the wrapper.
  Existing named-agent defaults/observations/actions/rewards remain unchanged.
  Draft proposal `docs/coordination/red-main-llm-lancer.md`; affected-role
  review required before merging, not for authorized local tests.
- Validation: 41 Red tests passed in 21.02 s after the decoy fix. Earlier
  selected regression command: 73 passed in 63.34 s (37 Red plus 36 Blue
  foundation/Red-variant/Lancer tests). Three new Blue-integration tests also
  passed independently in 5.27 s and are included in the later 41 Red total.
  Python compilation and `git diff --check` passed.
- Longer live testing exposed upstream PIDSelective selector's incompatible
  priority signature. First live trace stopped at tick 118 and is incomplete:
  `runs/lancer-live-v1-20261007/`. Red-local replacement uses discovered session
  ports and Red-observed decoy ports; no privileged host-truth policy input.
  A regression test covers priority compatibility and decoy exclusion.
- Full paired live rerun completed: `runs/lancer-live-v2-20261007/`.
  Native horizon 400; existing development seeds 7629/7630/7631; unchanged
  full topology/native Green; fixed local Lancer v2 Blue. Two plans per agent,
  20 actionable turns between plans, 36 global request attempts, local
  `llama3.1:8b`. Reserved/final seed blocks are untouched.
- All nine episodes completed 399 native ticks, zero invalid Red actions.
  Native Blue returns by seeds 7629/7630/7631: LLM -676/-645/-719;
  DiscoveryFSRed -52/-54/-59; fixed-spread tactical-only -134/-116/-90.
  Means: -680 / -55 / -113.33 respectively; lower favors Red. New Red caused
  more mission damage on all three development seeds against this fixed Blue.
  This does not prove universal superiority or an optimal attacker.
- Tradeoffs: mean privileged host-time 3480 LLM vs 4823.67 scripted and
  4008.33 tactical; mean compromised host-time 11006 / 11734 / 11088.33.
  Existing Red retained more privileged host-time. Mean episode wall time
  66.23 s LLM / 19.70 s scripted / 29.75 s tactical; measurements include
  inference and background-load variation, not a controlled latency benchmark.
- Live inference: 35 requests, 32 accepted plans, three invalid-focus plans
  rejected while execution continued; no timeout/budget Sleep failures.
  Model selected spread throughout, so goal-switching effectiveness is not
  demonstrated. Soft focus differs from the fixed-spread/no-focus tactical
  control. Planning latency median 3.563 s, maximum 14.203 s; 46,901 input and
  595 output tokens. Both source hashes and trace hash verified after completion.
  `red/evidence/lancer-development-20261007.json` is the small report manifest;
  `red/evidence/lancer-development-20261007.md` gives the human-readable result.
- PR checklist: source hashes/model digest/config/seeds saved in report;
  logs/tools/weights ignored; native licensing retained; no shared schema
  declared accepted; branch push authorized by the user. No PR, teammate
  message or review request sent.
- Next: review integration seam, then select CC4LLMEnv in the intended Blue runner
  before any fresh-rollout retraining. Long training and full incident metrics
  have not been run. No universal strongest-attacker claim is made.

## RED-01 continuation, 2026-10-01

- Branch: `red/strategy-adapter`, isolated worktree
  `C:/Projects/cyberally/runs/red-strategy-adapter`.
- Exact dependency: main/telemetry
  `ad9e5c0423f42fc8970e4ffe1051c1cb47a9530c`.
- Delivered: strict versioned native DiscoveryFSRed configuration, policy-class
  adapter preserving native RNG/constructor, standalone simulator smoke factory,
  source/config provenance and Red-only diagnostic CLI. No Blue or simulator
  files modified. The shared injection/manifest contract is proposed, not accepted.
- Runtime: existing local Python 3.12.14 environment runs CybORG successfully;
  older no-runtime statements below are superseded for this machine. Environment
  dependency/runtime review remains open, not a blocker on local smoke tests.
- Tests: combined suite **75 passed in 46.56 s** (15 Red + 60 Blue), including
  native parity at seeds 7629/7630, fresh instances/repeated reset, invalid config
  rejection, manifest hashes, episode boundaries and refusal to overwrite outputs.
- CLI smoke: `python -m red.smoke --output runs/red-smoke-20261001 --seeds 7629
  7630 --steps 40` with this worktree's simulator on PYTHONPATH. Both episodes
  executed 39 native joint ticks, native Blue team return 0.0 and zero invalid
  executed Red actions. This short result does not establish attack effectiveness.
  Ignored artifacts: `runs/red-smoke-20261001/manifest.json`, `red-actions.jsonl`.
- Skipped: long runs/training, full effectiveness metrics, alternate attackers,
  shared-factory consumer integration and upstream optional-framework suite;
  these exceed the native scripted baseline scope. No new dependencies installed.
- Limitations: only the built-in baseline, Sleep Blue, native Green/full topology;
  no training integration, attacker-strength claim, privileged labels or real attacks.
- Next: affected-role review of `docs/coordination/red-strategy-factory.md`, then
  Environment's shared factory and Blue/Evaluation opt-in integration. Native
  parity remains the default regression gate before adding variants/pool sampling.
- PR checklist: preserve upstream attribution; policy/config replayability rather
  than action-sequence replay; explicit seed/horizon/source hashes; diagnostics
  isolated from Blue inputs; no schema accepted or teammates notified by local docs.
- Publication: Red changes committed/pushed only to `red/strategy-adapter`;
  main contains telemetry `ad9e5c0`, no Red implementation. Original dirty Blue
  checkout and its staged training work were preserved. No PR/review messages sent.

Inherited historical status below is superseded by this local handoff.

> Shared blockers recorded by Blue on 2026-09-30; owner to confirm or correct.
> See [`../current-state.md`](../current-state.md).
>
> - **`main` is unblocked.** BLUE-01 wrapper fixes are merged; `main` and
>   `blue/foundation` are both at `f8a9deb`. Branch from `main` normally.
> - No pinned runtime exists (Python 3.10 agreed but not installed; current venv
>   is 3.12 with no torch). Draft the adapter and fixtures meanwhile.
> - Measured baseline for calibrating any strategy: at seed 7629 under
>   masked-random Blue, true-state Red reached 13 user-level and 21 root-level
>   sessions by step 100, and 17/27 by step 200. A `strategy_id` entry must be a
>   replayable policy/config with seed, version and preconditions — a stored
>   `action_sequence` is a diagnostic trace and may be invalid once defenses or
>   topology change.

- Owner: teammate to assign
- First branch: `red/strategy-adapter`
- Status: not started
- Completed: built-in scripted Red is available in CybORG; no team adapter yet.
- Validation: no new Red experiments run.
- Blockers: ENV-01 runtime and agreed scenario injection seam.
- Dependency commits/PRs: none yet.
- Contract changes: propose strategy factory/config and replayable pool entries.
- Next: RED-01 scripted adapter/config; then pinned multi-attacker variants.
- Artifacts: none; no LLM integration or external attack execution configured.
