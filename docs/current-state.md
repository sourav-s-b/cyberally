# Current state: what exists, what is measured, what is only planned

## Checkout and source-path correction (2026-10-27)

The dated snapshots below predate the branch consolidation and no longer
describe the current checkout or source paths. Current `main` is
`926e7c3cc95384f38065377306efcb8b826ad6e8`. The working Blue wrapper is
`blue/core/wrapper.py`, the evidence tracker is `blue/core/masking.py`, and
the baseline policies/evaluation helpers are in `blue/core/baselines.py`.
The older statements below that say Blue exists only on `blue/foundation`, or
refer to a root-level `cc4_epymarl_wrapper.py`, are historical.

The local dashboard integration is being drafted on
`phase-one-final-review`, based on that exact main commit. It wraps the
existing CAGE4 simulator locally; it does not modify
`cage-challenge-4/CybORG/`. As of 2026-10-27 the dashboard UI is a React + Tailwind app under
`frontend/` (Vite build into `frontend/dist/`), with a fixed actor picker,
zone-aware interactive host graph (cloud center, zone-type icons, hover for
host/evidence, topology first for a larger live view), Logs page,
reward-over-steps chart, steps-per-second speed control and a dashboard
audit-trail SIEM NDJSON export. An optional LLM Red opponent can be selected
from the Red picker; it calls local Ollama only (`qwen2.5:3b` by default) and
shows a Red-only planner/action trace with the validated goal, optional focus,
native tactical action, plan status and latency. The dashboard uses the
canonical LLM-Red planner budget (36 requests, two plans per agent, 20-turn
interval; section 7), still a bounded planner rather than an unbounded
attacker. A compact Blue action trace sits beside it; Red
details open a modal, while Blue details open the analyst page. Analyst and
state payloads expose `pending_action`, `last_action` and `last_result` per
host, and topology connectors colour pending or recent Remove (orange),
Restore (green) and Analyse (purple). CAGE4's enabled host actions remain
Remove and Restore; zone-level traffic blocking is not enabled. If the active Python
interpreter lacks PyTorch, `/api/models` returns HTTP 200 with a
`catalog_error`; the UI shows a neutral catalog notice and keeps baselines
usable instead of presenting a server warning. Dashboard model files are
bundled in `blue/assets/dashboard-models.zip` and unpacked into ignored result
paths on server startup. Use `.venv-train` to load the 142 model options: 137
`agent.th` checkpoints, the verified `reference_s0`
SetActor pilot (`blue/results/gpt_harness/v2_sensitivity/`), the main32
risk+novelty PPO actor (`blue/results/gpt_harness/main32_status/`), and three
locally retrained gate-ablation actors (`architecture_gate_ablation_v1/`:
SetActor, fixed 0.5 blend, learned gate). The picker exposes a seven-entry
candidate shortlist while retaining every raw checkpoint in its family group.
The three gate-ablation entries are new local retrains from the frozen
schedule, not recovered original artifacts. The `reference_s0` SetActor option
is labeled historical pilot, not the later fixed 0.5 blend, and artifact
options show actor/scorer SHA-256 hashes. The server must be restarted after
rebuilding the frontend. That SIEM export
is not simulator/sensor telemetry. No dashboard runtime episode has been
recorded as validated beyond local smoke checks. Historical measurements below
remain tied to their stated dates/commits and should not be read as
measurements of this dashboard branch.

## RED-01 scripted baseline on a separate branch, 2026-10-01

This worktree uses `red/strategy-adapter`, based on published main/telemetry
`ad9e5c0423f42fc8970e4ffe1051c1cb47a9530c`. Red implementation is confined to
that branch: versioned native DiscoveryFSRed config, policy-class adapter, fresh
standalone scenario factory, source/config manifests and Red diagnostic CLI.
Blue and simulator sources are unchanged. Combined tests: 75 passed (15 Red,
60 Blue) in 46.56 s. Native-versus-adapter parity, fresh episodes and resets
were checked at development seeds 7629/7630. CLI smoke: 39 ticks each at native
horizon 40, zero invalid executed Red actions; no attack-effectiveness claim.
Environment/Blue/Evaluation seam review remains pending; training/pool consumers
are not integrated. Older no-Red-code/runtime statements below are historical.
See `docs/status/red.md` and `docs/coordination/red-strategy-factory.md`.

## Local Blue telemetry producer, 2026-10-01

Checkout is now `blue/telemetry-schema`, based on main
`2f0cfb67ae1d3b2da6a1b1ccff28eff9e1a5c915`; older branch statements below
are historical. Existing uncommitted training work is preserved. Local additive
telemetry mapping and per-agent export are implemented and tested; optional
JSONL collection includes source-field simulator ticks, simulated origin,
schema-derived features and an artifact manifest. No real sensors or new
detector results exist. Schema remains draft pending Environment/Evaluation
review. Clean main-based publication suite: 60 passed; telemetry tests: 18 passed.
The earlier 67-test result includes local, uncommitted MAPPO tests.
See `docs/coordination/blue-telemetry-schema.md` and `docs/status/blue-session.md`.

**Last updated:** 2026-09-30
**Owner:** Blue (Sourav). Everyone else: read this before your kickoff prompt.
**Branch this describes:** `main` and `blue/foundation`, both at `f8a9deb`.

This file exists because the other docs are a mix of design intent, historical
notes and superseded plans. Every number below was produced by running code in
this workspace on 2026-09-30. Anything not measured here is marked as planned.

---

## 0. Branch status: `main` is current — branch from it

`blue/foundation` was fast-forwarded into `main` on 2026-09-30. **Both refs are
at `f8a9deb` and `main` contains everything Blue has built**, including
`blue/tests_blue/`. Environment, Red and Evaluation should branch
from `main` normally:

```powershell
git clone https://github.com/sourav-s-b/cyberally.git
cd cyberally
git switch -c environment/reproducible-runtime     # or your role's branch
```

If you cloned before the merge, run `git pull --ff-only` on a clean tree, or
`git switch main && git reset --hard origin/main` if you are certain you have no
local work.

**Historical note for reviewers only.** Up to `05999fb`, `main` held a broken
wrapper and the fixes lived only on `blue/foundation`. Anyone who read the
project docs between `e605ef3` and `f8a9deb` may have been warned away from
`main`; that warning is obsolete. The five defects that were fixed, in case you
need to review the change:

1. `reset()` called `cyborg.reset(agent=...)` once per Blue agent, so the five
   agents observed five different worlds.
2. `self.seed = seed` did not reseed; `cyborg.reset()` was called without it.
3. `max_hosts=16` and `vecs[:self.max_hosts]` discarded hosts. `blue_agent_4`
   owns three subnets and had 38 hosts at seed 7629.
4. Host-local pending masks let a second host action overwrite `_awaiting` while
   the controller silently discarded the new action.
5. Successful `Remove` set ground-truth `CLEAN`, although Remove can return
   success without removing a privileged attacker.

Verify the merge landed with:

```powershell
git ls-tree origin/main --name-only blue/tests_blue/
Select-String -Path blue/cc4_epymarl_wrapper.py -Pattern 'max_hosts=16'
```

The first must list `test_foundation.py`; the second must return nothing.

---

## 1. What is real today

### Team code: 9 of 163 tracked Python files

All Blue work sits in wrappers around upstream CAGE4. **Nothing inside
`cage-challenge-4/CybORG/` has been modified** — 154 files are untouched
upstream.

| File | Role | State |
|---|---|---|
| `blue/blue_obs_features.py` | 10 features per host → vector | works |
| `blue/blue_action_masking.py` | evidence tracker + masks | works |
| `blue/cc4_epymarl_wrapper.py` | 5-agent joint env, EPyMARL-shaped | works, **not** an EPyMARL integration |
| `blue/blue_iforest_experiment.py`, `_v2.py` | anomaly detectors | **broken on this machine** (hardcoded `/home/sourav/...`), results not reproduced |
| `cage-challenge-4/visualise_cc4.py` | SleepAgent spread plot | untested here |
| `blue/tests_blue/test_foundation.py` | 20 live regression tests | all pass |
| `scripts/check_source.py` | syntax-only CI check | 163 files pass |

`red/`, `environment/` and `loop_eval/` contain **only** an `AGENTS.md` scope
file each. Zero code.

### No policy exists

There is no neural network, no EPyMARL registration, no checkpoint and no
training run. `README.md` and `blue-agent-plan.md` describe a proposed
recurrent MAPPO agent. Treat every MARL number anywhere in this repository as a
target, not a result.

---

## 2. Measured behaviour of the simulator

All values from `CC4MARLEnv` with the built-in `DiscoveryFSRed` /
`EnterpriseGreenAgent`, masked-random policy unless stated.

### Throughput — training is feasible

| Measurement | Value |
|---|---|
| Joint step | **44 ms** |
| `reset()` | 0.19 s |
| 400-step episode | ~18 s |
| 4 000-step rollout | ~3 min, single-threaded |

A 3 000-step MAPPO run is ~2.5 h single-threaded. Parallel rollouts are
possible but not yet built.

### Blue subnet ownership is static

`EnterpriseScenarioGenerator._generate_blue_agents` (`CC4/CybORG/Simulator/
Scenarios/EnterpriseScenarioGenerator.py:643`) hard-codes the assignment:

| Agent | Subnets | Routers | Observed hosts (5 seeds) | Bound |
|---|---|---|---|---|
| `blue_agent_0` | restricted_zone_a | 1 | 7–13 | **17** |
| `blue_agent_1` | operational_zone_a | 1 | 9–13 | **17** |
| `blue_agent_2` | restricted_zone_b | 1 | 7–13 | **17** |
| `blue_agent_3` | operational_zone_b | 1 | 8–14 | **17** |
| `blue_agent_4` | public_access_zone + admin_network + office_network | 3 | 29–38 | **51** |

Per-subnet bound = `MAX_USER_HOSTS(10) + MAX_SERVER_HOSTS(6) + 1 router = 17`.
`DEFAULT_MAX_HOSTS = 51` in the wrapper is agent 4's bound applied to everyone.

### Red commits, but Blue cannot see it

Seed 7629, masked-random. True state read from
`env.environment_controller.get_true_state(info).data` over every host in
`state.hosts`; the Blue view read from `env.views[agent][host]` for the same
agent's tracked hosts.

| Step | Red user sessions | Red root sessions |
|---|---|---|
| 0 | 1 | 0 |
| 100 | 13 | 21 |
| 200 | 17 | 27 |
| 300 | 18 | 15 |

Over the same three-seed run (7629, 7630, 7640), `host_ground_truth()` applied
to `blue_agent_4`'s own observation view returned **0 for every host at every
one of 399 steps**. So Blue's only evidence channel is `Analyse`; nothing in the
10-feature vector distinguishes a compromised host from a clean one until it has
been scanned. This is the central problem the agent is being built to solve, and
it is why "did Blue detect it" and "was it compromised" must be recorded as two
separate facts. Note the true-state count above is host-wide while the Blue-view
count covers agent 4's hosts, so the two numbers are not a like-for-like ratio;
both are recorded to show the direction and the size of the gap, not a ratio.

### The learning signal is sparse, phased and throttled

| Measurement | Value | Consequence |
|---|---|---|
| Steps with nonzero reward | **162 / 399 (41 %)** | GAE credit assignment is hard |
| First nonzero reward | step ~135 | one third of the episode is silent |
| Mission phases | `(134, 133, 133)` | phase 0 is pre-planning |
| Agent-ticks forced to Sleep | **1374 / 1995 (69 %)** | agent-wide pending lockout |
| Live nonzero features in a 170-dim agent observation | 22–39 % | observation is mostly padding and zeros |
| Episode end | `terminated=True` at step `steps-1` | `truncated` never fires on the native scenario |

The 69 % forced-Sleep figure is a throughput ceiling, not an unfixable
blocker. A follow-up breakdown (seed 7629, 200 steps, native Red) found forced
Sleep is 676/676 pending-action lockout with zero session losses, and the rate
is policy-dependent: 68.7 % under masked-random vs 54.4 % under the
round-robin heuristic. It comes from the one-pending-action-per-agent rule
being *agent-wide* combined with action durations (Analyse 2, Remove 3,
Restore 5 ticks): each issued action costs its duration in forced Sleep. That
still leaves a workable budget — e.g. agent 4's 38 hosts need 76 ticks per
full Analyse sweep of a 400-step episode — but it caps decisions per episode,
so remediation coverage per sweep (not raw action rate) is the metric to watch
under MAPPO. No simulator-level answer needed; the earlier "no policy fixes
it" framing is corrected by the measurements above.

---

## 3. The action space wastes ~75 % of a shared policy head

Current: `max_hosts=51` for all five agents → `n_actions = 155`.

| Agent | Real hosts at seed 7629 | Permanently masked slots |
|---|---|---|
| `blue_agent_0` | 13 | **114** |
| `blue_agent_1` | 13 | **114** |
| `blue_agent_2` | 9 | **126** |
| `blue_agent_3` | 14 | **111** |
| `blue_agent_4` | 38 | 39 |

A single shared 155-wide actor head would spend most of its capacity on actions
that can never be legal. Proposed fix is in
[`docs/coordination/blue-action-space.md`](coordination/blue-action-space.md):
per-agent bounds of 17 / 51, giving agents 0–3 an observation of 170 and 53
actions, and dropping the concatenated critic state from 2550 to 1190.

**Step 1 implemented on `blue`** (`CC4MARLEnv(per_agent_bounds=True)`):
bounds 17/17/17/17/51, actions 53/53/53/53/155, obs 170×4 + 510, critic state
1190, host indexing unchanged, masked-random trajectories identical across
modes. Default mode is still the global bound, and stock EPyMARL (one shared
head) still requires it — per-agent mode is for heuristics, logging, and
future heterogeneous training. Training configs written against
`155 / 510 / 2550` keep working; per-agent consumers must read the
`*_per_agent` keys in `get_env_info()`. Steps 2–3 of the proposal (consumer
migration, global-default removal) are unreviewed.

---

## 4. Known traps for a coding assistant

1. **`main` and `blue/foundation` are both at `f8a9deb` and hold identical
   content.** Branch from `main`. Earlier docs warned that `main` was broken;
   that was true up to `05999fb` and is now history. Section 0.
2. **Dimensions in the old handoff are unsafe.** `docs/archive/handoff.md`
   once instructed `obs_shape=160, state_shape=800, n_actions=50`. Those are
   marked superseded. Always derive shapes from `get_env_info()`.
3. **`TrueStateWrapper` is broken against this CAGE4 snapshot.**
   `SimulationController.get_true_state(info)` returns an `Observation` object,
   not a dict, so `TrueStateWrapper.py:62`'s `.pop("success")` raises
   `AttributeError`. `import CybORG.Agents.Wrappers` also pulls in Ray. Working
   pattern for privileged evaluation labels:
   `env.environment_controller.get_true_state(info).data` → `{host: {...}}`.
    Evaluation should build on that, not on the upstream helper. Note the
    receiver matters: on a `CC4MARLEnv` the controller is `env.env` (the
    `CybORG` object holds `.environment_controller`), so the working call is
    `env.env.get_true_state(env.env.INFO_DICT['True']).data` — `blue_baselines.py`
    `count_compromised()` is the reference implementation.
4. **`blue_iforest_*.py` hardcode `/home/sourav/Projects/...`** and will not
   import on this machine.
5. **torch now exists in a separate training venv (2026-09-30, Blue-drafted,
   awaiting Environment review).** `.venv/` is still sim-only (no torch/ray/
   sklearn). `.venv-train/` (system Python 3.12.10, built with uv 0.12.5)
   adds `torch==2.14.1+cpu` to the identical sim pins; all 29 Blue tests pass
   under it. Pins are drafted at `environment/requirements-{sim,train}.txt`.
   `ray`, `torch_geometric` and `sklearn` remain absent; EPyMARL is not
   installed yet. One transient `shm.dll` Application Control block was seen
   on the first torch import after install and did not recur.
6. **The venvs are Python 3.12.10 and local-only.** The documented target is
   Python 3.10, but it is unreachable on this machine: `uv python install
   3.10` downloads 3.10.21 yet neither it nor the `~\.local\bin` shim executes
   (WinError 4551, Application Control). Only the system 3.12.10 runs, and
   `torch==2.2.0` has no cp312 wheel — so 3.10 needs an IT-approved install,
   not a uv download. uv (0.12.5, via WinGet) is however the recommended
   installer for 3.12 venvs: it built `.venv-train` in seconds. Environment
   owns the rebuild decision.
7. **`cage-challenge-4/team-guide.md` contradicts current rules.** It predates
   `AGENTS.md`. It proposes renaming CAGE zones to restricted/operational/dmz,
   trimming to 2–3 zones, and points at the `oxwhirl/epymarl` fork. All three
   are forbidden or wrong here. See the banner at the top of that file.
8. **Upstream `CybORG/Tests/test_cc4/test_blue_actions.py` cannot collect**
   because its conftest imports Ray. That is an absent dependency, not a
   passing test.

---

## 5. What each role does next

Full detail in `docs/implementation-plan.md`. The short version:

| Role | Branch | Immediate task |
|---|---|---|
| Blue | `blue/foundation` | get BLUE-01 merged; write the action-space proposal; then BLUE-02 heuristic baselines |
| Environment | `environment/reproducible-runtime` | install Python 3.10, rebuild venv, split base vs training dependency profiles, record upstream provenance |
| Red | `red/strategy-adapter` | blocked on the runtime; then scripted strategy factory with no privileged state toward Blue |
| Evaluation | `eval/baseline-harness` | blocked on the runtime; metric semantics and privileged-label extractor against the pattern in trap 3 |

Baseline reproduction is the gate for every RL claim. The historical targets
are unmasked-random-safe sleep = 60 compromised hosts, masked random = 48, both
at step 200 on seed 7629. Neither has been reproduced. Both CAGE4 papers found
strong heuristics beat every MARL submission, so the bar is the heuristic, not
random.

---

## 6. How to tell a result from a target

- **Measured**: reproduced in this workspace, command and seed recorded here.
- **Historical**: from a previous session, not yet reproduced. Marked as such.
- **Proposed**: a design or roadmap item. `docs/contracts.md` is entirely
  proposed; no accepted runtime contract exists beyond upstream CybORG.
- **Aspirational**: from the review deck. Sub-100 ms actions, MTTR under 5 s,
  >90 % false-positive reduction, Docker/eBPF containment and zero-day
  resilience are **not** results and are not achievable inside CybORG.

---

## 7. Wave-4/5 code-audit errata (2026-12-16, verified by reading simulator code)

Source: `docs/research/layer1-wave4-code-and-structure-20261216.md` (Y1/Y3/Y4/Z4),
`layer1-wave5-proposals-20261216.md`, reconciled in
`docs/research/reconciliation-feasibility-waves-20261216.md`. Items below
supersede contrary parametrisations in earlier research docs. **Verified =
read in code this session (key lines spot-checked locally); unverified items
are flagged and must not be cited as fact.**

### Verified facts

1. **Emission is degenerate and file-flag-driven, not a fitted matrix.**
   Clean hosts have zero files (`EnterpriseScenarioGenerator` passes no
   files), so P(CONFIRMED | clean, never-infected) = 0 exactly. Every
   successful exploit plants `cmd.{sh,exe}` and every successful escalation
   plants `escalate.{sh,exe}` (density 0.9, unsigned; `ExploitAction.py:231`,
   `EscalateAction.py`); neither name is in the `FileType` benign map, so
   both read as UNKNOWN files ⇒ CONFIRMED (`blue/core/masking.py:15`
   `detection_hit`). Consequences: root-compromised ⇒ P(CONFIRMED)=1;
   exploit-route user ⇒ 1; **phishing/abstract-route user ⇒ 0** (PhishingEmail
   plants no file — the only invisible compromise class, fed by Green-work
   phishing at ≈0.0033/tick/user-host while Red is routable).
2. **VERIFY is a tracker state, not an emission.** A single empty Analyse
   increments `empty_strikes`; UNKNOWN after 2 consecutive empties
   (`masking.py`). Per-scan outcome is binary {CONFIRMED, empty}. Any
   `e_{x,VERIFY}` parameter is ≡0 — delete it from fitting plans.
3. **There is no per-tick compromise bill.** `BlueRewardMachine` pays only on
   events: RIA on successful Red Impact (requires root session + active
   OTService; OT granted to *all* hosts in operational subnets incl. routers;
   −1…−10 by zone×phase, −10 only OpA/phase1 and OpB/phase2), LWF on failed
   GreenLocalWork (−1…−10; only operational *user* hosts can reach −10 —
   Green agents exist on user hosts only), ASF on failed GreenAccessService.
   Impact is one-shot per OT service until Restore reactivates it.
4. **False-Restore cost F = 1, constant.** `Restore.cost = -1`; restore resets
   services to a healthy backup (reliability 100) — no LWF penalty for
   restoring a clean host. Any zone/phase-varying F_{h,p} in earlier docs is
   superseded. Restore efficacy α_S = 1 for all acquired sessions/files
   (quirk: contractor starter session is in the backup, so its privileged
   label resurrects; emission still empty).
5. **Remove never deletes files.** It stops monitored suspicious processes
   (Monitor `sus_pids`; exploit detection_rate 0.95 generic, 1.0 SSH) and
   cannot remove root-user processes or phishing-abstract sessions.
   Post-Remove Analyse therefore re-CONFIRMs with probability 1 whenever a
   file was planted — Remove→Restore escalation in the heuristic is forced
   by code, not a design choice.
6. **Known code traps (do not build on these):** ASF reliability path is dead
   (`GreenAccessService.py:176` tests a bound method — degradation cannot
   cause ASF failures; server/router compromise is reward-free except via
   OT-RIA and spread); exploit action selector excludes its top-weighted
   option when >1 weighted choices exist; `prob_vuln_proc_occurs = 1.0` makes
   RFI/Haraka exploit paths unreachable (the dead `random()` draw still
   consumes RNG stream — preserve it at defaults); host counts >10 users or
   >6 servers per subnet break `BlueFixedActionWrapper` indexing
   (capacity must fail loudly — reconciliation item F3).
7. **Lancer-style constants** (`blue/policies/hybrid.py:175-177`): init 1.0,
   touch_decay 0.5, detect_boost +2, novelty +1, suspicious_bonus +2,
   **fruitless_decay 1.0** (suspicious bonus never decays by default).
   Wave‑5 Z4 derives event-cost-rate orderings differing from these constants
   mainly in: OT-active root in hot phase (highest urgency), OT-inactive
   (post-Impact) non-user root (≈0 direct cost — sticky bonus chases a spent
   one-shot; Restore there is negative-value), OT vs non-OT user-session
   urgency, and phase-boundary priority flips. Ordering change is **not**
   adopted yet — gated on the X1 replay-calibration funnel (reconciliation F4).

### Unverified — do not cite as fact

- LLM-planner config mismatch (code defaults interval=12/max 4 plans vs
  dashboard caps 2/~20): reported by wave‑5 Z1 code reading; **awaiting Red
  owner confirmation** of intended values.
- Exploit success-rate range σ∈[~0.17,1] (selector-bug derivation, wave‑4 Y1):
  analytically derived, not yet replay-confirmed against measured logs.
- Phishing hazard exact form: (1/3)·(1−P_GreenFailure)·0.01 per user-host tick
  (Z4 correction; rate value from code constants, gating fit-only).
- Any "arXiv:2611.14068 audit" claim about charged discarded Restores
  (mentioned in wave‑3 X3): **not fetched to a primary source — unverified.**
  The wrapper behaviour (busy-agent actions discarded) is locally audited;
  a reward charge for discards is not established.
- Prinster et al., "Conformal Policy Control," arXiv:2603.02196, ICML 2026:
  verified real by wave‑3 X2 (arXiv + PMLR fetched). Safe to cite.
## 8. Canonical LLM-Red planner configuration (2026-12-17)

Decision: the canonical planner config is the frozen LLM-Red evaluation
protocol — **36 global requests per episode, 2 plans per agent, 20 actionable
turns between plans**. The same value is now used in Red code, the evaluator
and the dashboard, replacing Red's drifted defaults (`72`/`4`/`12`) and the
dashboard's old demo cap (`12`/`2`/`12`).

| Location | Setting |
|---|---|
| `red/planned_agent.py` `PlannerConfig` | `interval=20`, `max_plans_per_agent=2` |
| `red/main.py` CLI defaults | `--max-requests 36 --plans-per-agent 2 --plan-interval 20` |
| `red/blue_env.py` default `LLMConfig` | `max_requests=36` |
| `blue/training/llmred_eval.py` | already `36`/`2`/`20`; manifest unchanged |
| `blue/dashboard_server.py` | `LLM_RED_MAX_REQUESTS=36`, `LLM_RED_PLAN_INTERVAL=20`, `LLM_RED_MAX_PLANS=2` |

Historical runs keep the config recorded in their own manifests; this decision
changes defaults, not past numbers. The dashboard is still a bounded planner,
not a full-strength attacker.
