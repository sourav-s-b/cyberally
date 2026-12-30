# Blue session update

## Mini-SOC finish sprint completed (2026-12-29)

- Added the **Defender status** note to `frontend/src/components/ConfigView.jsx`:
  Athena is the default learned BC defender (confirmed Finite Red win,
  Discovery/Random caveats, not universal); Liquid/event-dt is an
  unconfirmed research arm with null closed-loop results; other learned
  arms are exploratory; baselines are rule/negative controls.
- Marked `docs/plans/mini-soc-finish-plan.md` complete, including the null
  Liquid/event-dt/big-GPU/evolution verdicts and the already-captured real
  Juice Shop audit runs (`runs/lab_demo_real.jsonl`,
  `runs/lab_demo_real_approved.jsonl`) plus `LabView`/`/api/lab-log`.
- Validation: `npm run build` succeeded (1966 modules, bundle
  `index-CrLP0siO.js`); focused dashboard/defender/factorized tests 21
  passed; Liquid architecture tests 5 passed; Athena black-box sim smoke
  (`--red finite --seed 7629 --steps 50`) ran 49 steps with return -15.00;
  live dashboard `/api/models` returned 144 models (Athena and both bundled
  Liquid checkpoints compatible), `/api/lab-log` returned all 3 lab JSONL
  records, and the built frontend index was served.
- Default defender remains Athena `bc_fact_attn1_20261002/0`; weights stay
  outside Git. Remaining team-wide task-list items are blocked or cut for
  this solo finish sprint.

## Liquid follow-ups, big GPU Liquid, and large evolution results (2026-12-29)

All four follow-up Kaggle kernels report `COMPLETE` (three CPU, one GPU),
with no traceback/`ERROR` in logs. Staged source was `main` at `5563111`
(`SOURCE_COMMIT=5563111a81bb6ea5d7dbd990872f17da162794f3`). Weights and
logs stay outside Git; artifacts remain in the kernels (`*_out/`).

### Multi-seed Liquid replication (`souravsreekumar02/cyberally-liquid-replication`, CPU)

Protocol: 12 fresh mixed-teacher demos (`lancer_v2,rr`, seeds 8601–8612),
160-epoch event-dt Liquid BC for two training seeds (`r0`, `r1`; best val
~0.204, seed 0 early-stopped at 150), fresh held-out evaluation seeds
8631–8662 (32 seeds/red), then fresh-rollout shaped PPO from each BC
checkpoint (6 iterations × 4 episodes/iter, RL seeds 8613–8620, seed 0/1),
followed by native-reward held-out evaluation and baselines.

Held-out paired results (mean return; 95% CI; n=32):

| model | Discovery | Finite |
|---|---:|---:|
| `athena` | -83.16 [-97.46,-68.85] | -171.41 [-192.76,-150.05] |
| `liquid_dt_bc_r0` | -86.19 [-99.84,-72.53] | -179.50 [-205.40,-153.60] |
| `liquid_dt_bc_r1` | -78.81 [-92.40,-65.22] | -178.19 [-202.38,-153.99] |
| `liquid_dt_rl_r0` | -87.09 [-100.48,-73.71] | -175.97 [-199.35,-152.59] |
| `liquid_dt_rl_r1` | -85.25 [-98.00,-72.50] | -167.22 [-193.47,-140.97] |

Paired vs `athena`: all four Liquid arms tie in both regimes (Discovery
diffs -3.03 [-12.38,+6.31], +4.34 [-1.66,+10.35], -3.94 [-12.69,+4.82],
-2.09 [-11.90,+7.72]; Finite -8.09 [-40.93,+24.74], -6.78 [-36.07,+22.51],
-4.56 [-36.40,+27.28], +4.19 [-20.71,+29.09]). RL vs its own BC also ties
(Disc: r0 -0.91 [-9.71,+7.90], r1 -6.44 [-16.18,+3.31]; Finite: r0 +3.53
[-19.86,+26.92], r1 +10.97 [-18.70,+40.64]). Baselines: `masked_random`
-241.25 / -725.00, `sleep` -2358.28 / -4065.75; `round_robin` and
`suspicion_sweep` tie Athena in Discovery (-92.16) but beat Athena in
Finite (-135.19, +36.22 [+13.03,+59.40] win vs Athena). The prior single-seed
`liquid_dt_rl` Discovery win does not replicate as an advantage over Athena.

### Stronger event-dt study (`souravsreekumar02/cyberally-eventdt-strengthen`, CPU)

Protocol: 24 demos (seeds 8663–8686) crossing teachers
(`lancer_v2,rr`) and reds (`discovery,finite`), 180-epoch BC at seed 0 for
both event-dt and fixed-dt Liquid, fresh held-out evaluation seeds
8711–8742 (32 seeds/red), then 8-iteration × 4-episode shaped PPO for each
arm (RL seeds 8687–8698), native evaluation. BC early-stopped at 164
(event-dt best val 0.1472 @134) and 161 (fixed-dt best val 0.1478 @131).

Held-out paired results (mean return; 95% CI; n=32):

| model | Discovery | Finite |
|---|---:|---:|
| `athena` | -80.81 [-92.90,-68.72] | -149.84 [-172.46,-127.23] |
| `liquid_dt_bc` | -84.06 [-96.19,-71.93] | -235.69 [-281.59,-189.78] |
| `liquid_dt_rl` | -79.56 [-92.64,-66.49] | -179.78 [-207.88,-151.68] |
| `liquid_fixed_bc` | -88.44 [-105.84,-71.04] | -216.62 [-256.38,-176.87] |
| `liquid_fixed_rl` | -80.47 [-94.73,-66.21] | -175.94 [-205.61,-146.27] |

Discovery: every Liquid arm ties Athena (diffs -3.25, +1.25, -7.62,
+0.34; all CIs span 0). Finite: RL arms tie Athena (`liquid_dt_rl` -29.94
[-64.73,+4.85], `liquid_fixed_rl` -26.09 [-61.15,+8.96]), while BC arms
lose to Athena (`liquid_dt_bc` -85.84 [-139.35,-32.33], `liquid_fixed_bc`
-66.78 [-113.87,-19.69]). RL lifts each arm over its own BC in Finite
(event-dt +55.91 [+5.08,+106.73] win; fixed-dt +59.75 [+15.32,+104.18]
win). Event-time `dt` vs fixed-`dt` still ties directly (BC Discovery
+4.38 [-10.21,+18.96], Finite +19.06 [-11.43,+49.56]; RL Discovery +3.59
[-6.32,+13.51], Finite +3.84 [-19.79,+27.48]). Baselines:
`masked_random` -232.12 / -592.31, `sleep` -2248.34 / -4149.59,
`round_robin`/`suspicion_sweep` -86.44 / -142.66 (tie Athena in both).
More/crossed BC data cut validation loss (0.147 vs 0.204) but did not
establish an event-dt edge or beat Athena.

### Big Liquid GPU run (`souravsreekumar02/cyberally-big-liquid-gpu`, Tesla T4)

Architecture: `hidden_dim=1024`, `slot_emb=512`, `attn_layers=4`,
`attn_heads=8`, `attn_ff=2048`, **17,717,284 actor parameters**, batch 128
sequences, 80 epochs (early stop 79, best val 0.1766 @54), grad
checkpointing, event-dt, 32 demos (8801–8832), 16 held-out eval seeds
8861–8876, 2-iteration × 4-episode GPU RL (seeds 8833–8840).

GPU usage (`gpu_report.json`): device `Tesla T4` (15,360 MB); **BC training
4,243 s (~70.7 min) at 90.9% mean / 100% max SM utilization**, max memory
5,295 MB, max power 109.2 W, max temp 81°C; overall sampled mean 73.3%
(max 100%, 1,081 samples). RL training 209 s at 16.8% mean (max 100%,
2,941 MB); GPU eval phases ~503 s each at 10.5%/11.0% mean (max 15–16%,
219 MB) because stepping/evaluation is environment-bound. Peak allocated
torch memory: BC 1,650.2 MB (reserved 5,154.0 MB), RL 2,412.1 MB (reserved
2,798.0 MB). GPU kernel elapsed ~1 h 56 min from log start to report.

Held-out paired results (mean return; 95% CI; n=16):

| model | Discovery | Finite |
|---|---:|---:|
| `athena` | -86.25 [-107.92,-64.58] | -157.38 [-181.09,-133.66] |
| `big_liquid_bc` | -101.12 [-121.79,-80.46] | -199.62 [-269.64,-129.61] |
| `big_liquid_rl` | -93.69 [-116.10,-71.27] | -153.50 [-172.95,-134.05] |

vs Athena: `big_liquid_bc` ties/loses numerically but CI spans 0
(Discovery -14.88 [-33.15,+3.40], Finite -42.25 [-117.69,+33.19]);
`big_liquid_rl` ties (Discovery -7.44 [-29.46,+14.58], Finite +3.88
[-24.63,+32.38]). Big RL vs big BC: Discovery +7.44 [-1.81,+16.68], Finite
+46.12 [-26.76,+119.01], both ties. Baselines: `masked_random` -249.19 /
-628.50, `sleep` -2215.00 / -3927.88, `round_robin`/`suspicion_sweep`
-97.25 / -131.06 (tie Athena). Bigger Liquid + GPU training achieved heavy
GPU load during BC but did not beat Athena, small Liquid, or simple
`round_robin` in closed-loop native return.

### Larger paired-episode evolution (`souravsreekumar02/cyberally-evolution-large`, CPU)

Protocol: 3 generations, `fixed` architecture, RNG 0, 6 iterations × 4
episodes/iter, scorer `blue/results/event_time_rl/scorer.pkl`, 8 seeds per
suite per generation, seed offset +30/gen (base train 8201–8204, new
8205–8212, old 8213–8220, retention 8221–8228), `retention_gate=credible`,
`max_regression=10`. Runtime 14,560.6 s (~4 h 03 min). `final_promoted=null`.

| gen | new (16 pairs) | old (16 pairs) | retention (16 pairs) | decision |
|---|---:|---:|---:|---|
| g1 | -11.00 [-37.06,+10.38] | -27.56 [-55.31,-6.25] | -12.19 [-25.56,+0.62] | reject (new LB<=0, old < -10) |
| g2 | +1.06 [-16.50,+19.88] | -1.19 [-19.06,+15.69] | -14.31 [-37.31,+6.88] | reject (new LB<=0) |
| g3 | -4.88 [-18.62,+7.50] | +28.81 [+7.00,+48.19] | -2.81 [-31.06,+29.19] | reject (new LB<=0) |

With the credible gate, g2 is no longer rejected on retention (mean -14.31
< -10 but 95% CI upper +6.88 > 0); it still fails because the new-suite
lower bound is <= 0. g3 shows a credible old-suite improvement (+28.81
[+7.00,+48.19], Discovery +33.50 [+22.62,+46.50]) with retention flat, but
new-suite mean is -4.88 [-18.62,+7.50]. Gate sensitivity at max_regression
0/5/10/15/20/25 under both `mean` and `credible` gates: all three
generations reject at every threshold. Changing the retention gate and
increasing to 8 seeds/suite did not produce a promotable candidate.

Common implication: keep Athena `bc_fact_attn1_20261002/0` as default
defender. Liquid event-dt RL is a viable research arm but still ties
Athena and heuristics; the event-time `dt` mechanism itself remains
unsupported as a closed-loop advantage. Big-model scaling did not break
the tie ceiling. Next: strengthen candidates/scenarios for evolution, and
only keep pursuing Liquid if a mechanism addresses scenarios where
`round_robin` does not already match/beat Athena; do not promote from
these studies.

## Kaggle Liquid study + 3-generation scripted evolution results (2026-12-29)

Both Kaggle kernels report `COMPLETE` and their logs contain no traceback or
`ERROR` lines. The packaged source was `main` at `5ede240`; manifests record
`source_commit: "unknown"` because the Kaggle working copy is not a Git
checkout. Outputs are under `/kaggle/working/liquid_study_out/` and
`/kaggle/working/closed_loop/`; weights remain outside Git.

### Liquid study (`souravsreekumar02/cyberally-liquid-study`)

Protocol: 160-epoch BC with identical data/flags for all three models
(`gru_bc`, `liquid_fixed_bc`, `liquid_dt_bc`), fresh held-out evaluation
seeds 8531–8562 (32 seeds) on Discovery and Finite with native reward and
shaping disabled, then fresh-rollout PPO from BC checkpoints with training-only
shaping (`clear +3`, `confirm +1`, `vandalism -3`) for `gru_rl` and
`liquid_dt_rl` (6 iterations, 4 episodes/iteration), followed by the same
native held-out evaluation. BC best validation epochs: GRU 148 (final acc
0.604 / non-sleep 0.419), Liquid event-dt 145 (0.599 / 0.427), Liquid
fixed-dt 160 (0.603 / 0.426).

Held-out paired results (mean return; 95% t-CI; differences vs `gru_bc`):

| model | Discovery | Finite |
|---|---:|---:|
| `gru_bc` | -75.97 [-88.27,-63.67] | -172.75 [-203.19,-142.31] |
| `gru_rl` | -89.72 [-102.87,-76.57] | -150.66 [-170.81,-130.50] |
| `liquid_fixed_bc` | -77.88 [-90.50,-65.25] | -155.62 [-179.35,-131.90] |
| `liquid_dt_bc` | -77.19 [-89.38,-65.00] | -154.19 [-174.97,-133.41] |
| `liquid_dt_rl` | -67.16 [-77.31,-57.01] | -169.22 [-193.29,-145.15] |

Paired vs `gru_bc`: `liquid_dt_rl` wins Discovery
(+8.81 [+2.79,+14.84]) and ties Finite (+3.53 [-32.50,+39.56]);
`gru_rl` loses Discovery (-13.75 [-24.63,-2.87]) and wins Finite
(+22.09 [+0.54,+43.65]); both Liquid BC variants tie GRU BC in both regimes
(event-dt BC vs GRU: Discovery -1.22 [-9.26,+6.82], Finite +18.56
[-13.63,+50.75]). Direct paired check: Liquid event-dt BC vs Liquid fixed-dt
BC is a tie in both regimes (+0.69 [-6.82,+8.20] Discovery, +1.44
[-25.49,+28.37] Finite), so this run does not establish an event-time `dt`
advantage. RL fine-tuning improves `liquid_dt_rl` over `liquid_dt_bc` in
Discovery (+10.03 [+1.84,+18.22]) but is a Finite tie (-15.03
[-43.06,+13.00]).

Decision: keep Athena BC as the default defender; `liquid_dt_rl` becomes the
leading Liquid research candidate, but promotion needs paired evaluation
against Athena on the same fresh seeds and at least two training/RL seeds.
This study has one trained checkpoint per arm, so its CIs describe seed
variation only, not training-rerun variation.

### 3-generation scripted evolution (`souravsreekumar02/cyberally-scripted-evolution-g3`)

All three generations were gated `rejected`; `final_promoted` is null and no
default changed. Each generation evaluated 4 paired episodes per suite
(`new`, `old`, `retention`):

- g1: new mean -10.00 [-39.50,+9.00], retention -18.25 -> rejected (new lower
  bound <=0 and retention regression < -10).
- g2: new mean +36.50 [+3.50,+67.50] (positive gate signal) but retention
  -19.25 [-36.00,+4.75] -> rejected on retention regression only.
- g3: new mean -65.00 [-165.50,-4.00], old -31.00, retention -20.50 ->
  rejected on all gates.

Next steps: (1) replicate Liquid event-dt RL across >=2 training seeds and
evaluate on a new held-out seed block, adding identity/randomized control
comparisons; (2) if event-dt is meant to be justified, either increase BC/RL
data and evaluate event-time-sensitive scenarios or drop the event-dt claim;
(3) evolve with more paired episodes or a retention-aware candidate/selection
change so g2's new-suite gain is not discarded without checking whether the
retention gate is dominated by tiny-n variance.

## Merge resolution vs blue/xai-factual-slice (2026-12-28, integration)

Canonical choices where the two Phase-1 implementations diverged:
**F2** keeps the opt-in `bilinear_history` additive term (default off,
legacy checkpoints load unchanged; threaded through loaders/training) —
the xai branch's unconditional `host * cmd` product composition below is
superseded and its product-specific tests were dropped. **F3** keeps the
public `check_subnet_capacity` plus the `scenario_generator_class`
G0-min hook. **F7-lite logger** keeps the blue/research implementation
(RNG reseed on reset, float64 `propensity`, CLI manifest test) grafted
with the xai branch's masked-greedy checks, npz `schema` key and byte
accounting. Dashboard keeps the xai `_build_policy` refactor with
bilinear threading re-added, and the canonical LLM planner caps
36 requests / 2 plans / 20-turn interval. Root-level task-list copies
from the xai branch were dropped in favour of `docs/plans/`.


## Continuation: Phase‑1 committed; F2 threading + G0 param + R11 skeleton (2026-12-16)

Branch `blue/research`. Phase‑1 slice committed as `3907a11` (intended
files only; pre-existing dirty F1 §7, `LogsTable.jsx` and untracked wave
docs remain outside it). Phase 0 still open (Esther: seed-ledger
reconciliation blocks every Phase‑2 spend; D1/D2/D14 pending). This
session, still no seeds and no training:

- **F2 loader threading**: `bilinear_history` (default 0) threaded exactly
  like `attn_layers` through MAPPO `build_config`, BC/RvS CLIs + manifests,
  IQL actor args, `GreedyCheckpointPolicy`, `RvSCheckpointPolicy`,
  registry `_build_ckpt` (parallel pool), `eval_parallel --bilinear-history`,
  FQE `load_policy`/`score_candidate`, and the dashboard (model catalog
  detects `history_proj.*` keys in checkpoints; server passes
  `model.get("bilinear_history", 0)`). A bilinear checkpoint now loads
  through the eval path with the flag and fails loudly without it
  (test). Harnessed `harness_rl`/`harness_checkpoints` paths do not
  construct `FactorizedRNNAgent` (verified by grep) and needed nothing.
- **G0-min param**: `CC4MARLEnv(..., scenario_generator_class=None)`
  (and `CC4BlueWrapper` passthrough) accepts an `EnterpriseScenarioGenerator`
  subclass, validated by type; default is upstream, bit-exact θ₀, recorded
  as `scenario_generator` in `get_env_info()`. Fixed-count subclasses
  realize {3,1} and {10,6} cells exactly; an 11-user cell raises through
  the F3 assertion at reset. This is the Blue-side hook G0-min (320 eps,
  Esther-seeded) needs; the G0 run itself is Phase 2 and has **not** run.
- **R11 skeleton** (`docs/proposals/manifests/r11-cma-pilot-skeleton-
  20261216.json`, SKELETON not frozen): Gen‑0 kill-switch calibration
  (12 genomes × {200,400} × {Disc,Finite} × 8 dev seeds, 0 new ledger
  seeds; ρ<0.5 abandon ladder, ρ∈[0.5,0.7] drop 200-rung) and the CMA
  pilot (7-dim genome = existing LancerValues/OrderedPolicy constructor
  args, reference = deployed guard; pop12×5gen vs equal-compute random;
  rotating fresh blocks, elite re-eval, sealed single-use confirm;
  nomination bar ≥+40 fresh-block points; 88 seeds REQUESTED not granted).

Validation (train venv): factorized+rvs+iql+bc_warmstart+ppo_warmup
**32 passed/1 skipped** (incl. new bilinear-loader threading test);
scenario-param+capacity+foundation **30 passed**; `py_compile` on all
edited files; `scripts/check_source.py` OK; skeleton JSON parses.
Pre-existing dirty files untouched again.

Next: Phase 0 (Esther/Sourav) unblocks Phase‑2 runs (G0-min 320 eps,
R11 Gen‑0, OP3 v2 logging 120 eps). Blue-side prep for all three is now
in place (logger v2, scenario param, R11 skeleton). Standing follow-ups:
F4 candidate ordering waits for the X1 funnel (Phase 4); F5 protocol
(Esther) gates confirm statistics wording.

## Phase 1 fix-now (Blue lane): F2/F3/F4/F7-lite done, no seeds (2026-12-16)

Branch `blue/research`, created from `phase-one-final-review` @ `7210506`.
Pre-existing dirty work preserved untouched: F1 §7 in
`docs/current-state.md`, `frontend/src/components/LogsTable.jsx`, untracked
wave docs + `docs/user-guides/`. Task source:
`docs/plans/updated-task-list-20261216.md` Phase 1 (Sourav lane). Phase 0
(D1 merge, seed-ledger reconciliation, D14, D2) is **not** done and still
blocks all Phase‑2 seed spend; F5 (Esther), F8 (Rohit) and the planner-config
confirmation (Abhinav) were not started — other owners.

- **F3 wrapper capacity assertion** (`blue/core/wrapper.py`):
  `check_subnet_capacity()` raises naming `MAX_USER_HOSTS=10` /
  `MAX_SERVER_HOSTS=6` per subnet (counts per subnet, never summed across
  agent 4's three subnets), called in `reset()` beside the existing total
  bound check. Upstream `BlueFixedActionWrapper` guard filed as a note:
  `docs/coordination/environment-upstream-wrapper-capacity.md`.
- **F2 bilinear scorer fix** (`blue/policies/factorized.py`, opt-in
  `args.bilinear_history`, default off): adds `sum(emb_s · (W h)_s)` to the
  host score. The legacy additive ctx term is slot-constant and cancels in
  same-command host-vs-host differences (proven by
  `test_legacy_additive_history_cancels_in_host_ranking`); the bilinear term
  flips ranking with history and is exactly 0 on padded slots. Default-off
  preserves every existing checkpoint layout (same pattern as
  `attn_layers`/`rtg_dim`); flat `host+cmd` decomposition unchanged. No
  behaviour/performance claim beyond expressivity. Follow-up before any
  training use: thread `bilinear_history` through training entry points and
  checkpoint manifests like `attn_layers`.
- **F7-lite OP3 logger patch** (`blue/training/log_transitions.py`, schema
  `op3-logs-v2`, freeze-don't-migrate): +pending flag (`env._awaiting` at
  decision time), +behaviour propensity (1.0 deterministic, 1/n_legal
  random, eps-mixture for the new `eps_guard` arm at ε=0.1 default),
  +`--red-agent` (default `finite` = v1 recipe), +`--eps-guard-epsilon`.
  **Bug found and fixed in v2:** v1 `main()` recorded distinct random
  policy seeds (1000·s/2000·s/3000·s) per job but `log_episode` never
  received them — all three random jobs per sim seed built
  `MaskedRandomBaseline(seed=sim_seed)` and were identical repeats.
  `pol_seed` is now threaded (legacy direct-caller fallback unchanged);
  v1 logs are not migrated or reinterpreted.
- **F4 Z4 ordering check** (`blue/analysis/z4_ordering_check.py`, report
  `docs/research/layer1-z4-ordering-check-20261216.md`): magnitudes exact
  from `BlueRewardMachine`, rates as sensitivity grid (7 settings).
  Kendall tau-b (Lancer canonical score vs derived direct cost rate,
  207 cells) ranges **+0.07…+0.49, all below the 0.9 kill bar**
  (default +0.188): Lancer constants are not near-optimal on direct
  costs — hot-OT root most expensive, spent-OT non-user root exactly 0,
  OT-U vs nonOT-U 5× apart, OpA/OpB phase flips — while Lancer is
  zone/phase/OT-blind. **No Lancer change adopted**; candidate ordering
  goes through the X1 funnel (Phase 4). Caveats in report (spread shadow
  excluded, rates assumed, sweep-ordering framing).

Validation (train venv, this session): `test_wrapper_capacity.py` 5 passed;
`test_factorized_agent.py` 11 passed; `test_op3_logging.py` 6 passed
(includes 1-seed CLI smoke writing a validating `op3-logs-v2` manifest);
`test_z4_ordering.py` 4 passed; `test_foundation.py` +
`test_op3_offline.py` + capacity 29 passed; `test_iql.py` + `test_rvs.py`
12 passed/1 skipped; `scripts/check_source.py` OK (370 tracked files);
`git diff --check` clean. No training run, no ledger seeds consumed
(dev seed 7706 / 7629 only, already-spent regression seeds).

Next concrete task: Phase 0 (Esther/Sourav: D1 merge, seed-ledger audit,
D14, D2) — everything in Phase 2 waits on it. Blue-side, the F2
loader-threading follow-up and Phase‑2 pilots (G0-min subclass param,
R11 Gen‑0 spec) are prepared but not seed-audited. PR checklist: Blue-owned
files only (`blue/`, `docs/`); shared-collection note to Environment filed,
not merged by Blue; model weights untouched; dirty frontend change and F1
§7 left for their owner decisions (D1).
## Feasibility fixes: bilinear scorer and capacity assertions (2026-12-17)

- Branch `blue/xai-factual-slice` (uncommitted working tree), from the updated
  2026-12-16 task list, Phase 1.
- F2: `blue/policies/factorized.py` now composes host slot with host belief
  command (`host * cmd`) instead of summing, so the belief history term changes
  host ranking rather than cancelling; padded slots remain zero and invariant.
  Added bilinear composition, ranking-flip and padded-slot tests.
- F3: `blue/core/wrapper.py` checks realized per-subnet host counts against
  `MAX_USER_HOSTS=10` / `MAX_SERVER_HOSTS=6` before truncation and raises a
  `ValueError` naming the bound; default θ₀ shapes unchanged.
- Tests: `blue/tests_blue/test_factorized_agent.py` 10 passed;
  `blue/tests_blue/test_foundation.py` 23 passed. No seeds spent.
- Blue-owned review item: dashboard planner-config defaults changed earlier to
  canonical 36 requests / 2 plans / 20-turn interval; see
  `docs/current-state.md` §7 and `blue/tests_blue/test_dashboard_llm_trace.py`.
- Blocked: F4 needs the missing wave-doc event-cost rates / four-cell strata.
- F7-lite: `blue/training/log_transitions.py` now emits schema `op3-logs-v2`
  with per-tick `pending` (int8 from `env._awaiting`) and `propensities`
  (float32 selected-action probability), plus an `eps_guard` arm
  (`EpsilonGuardPolicy`, default eps=0.1, masked uniform exploration) and
  `--red-agent` / `--epsilon-guard` CLI flags. Random arms now receive their
  own policy seeds (previous logger reused the sim seed). Frozen
  `op3_offline.py` unchanged. Tests: `test_op3_logging.py` 5 passed; 1-seed x
  7-arm smoke manifest validated on dev seed 7706 steps=4 (temp output, no
  ledger spend).

## Blue trace, connector states and interactive analyst (2026-10-27)

- Baseline committed as `5429349` (`Add local CAGE4 dashboard with LLM Red
  monitoring`). Follow-on dashboard changes are on `phase-one-final-review`.
- Pullable dashboard package: `blue/assets/dashboard-models.zip` contains 137
  dashboard actor checkpoints plus the verified planner/harness actors,
  manifests and scorers. Server startup installs missing bundle files into the
  ignored `blue/results/` tree without replacing existing local files.
- Distribution checks: clean temporary extraction installed 149 files and a
  second extraction made no changes; the local catalog loaded 142 model options.
  Frontend build passed and the three dashboard trace/control test files passed
  (7 tests). Model selection requires PyTorch; native baselines remain usable
  without it.
- Backend now records a bounded Blue decision trace (`MAX_BLUE_TRACE=200`) in
  both `/api/state` and `/api/blue-view`. Host entries expose
  `pending_action`, `last_action` and `last_result`, so remediation state is
  visible without treating an issued action as a verified clean host.
- Topology connectors now colour recent or pending Blue actions: Remove is
  orange, Restore green and Analyse purple; pending connectors animate. The
  host tooltip reports the pending/last action and simulator result. CAGE4's
  host-level wrapper actions are Remove and Restore; zone-level
  `BlockTrafficZone`/`AllowTrafficZone` remain excluded.
- Live Monitoring now pairs a compact Red planner trace with a compact Blue
  action trace. Red `Details` opens a modal containing every retained trace
  entry, prompt hash and collapsed raw parameters; Blue `Open analyst` routes
  to the analyst page.
- Blue Analyst View was reworked around operations: summary counts, filterable
  Blue action stream, per-agent host grid, host action history and collapsible
  retained observations. Clicking a trace row focuses its owner and target.
- Removed repeated scope/help copy from Home, Config, Live, Logs and Analyst;
  the remaining simulator-scope statement appears once.
- Validation: dashboard trace, event-time/attention, harness and max-age tests
  (57 passed); live 13-step fixed-SetActor, 12-step BC and 4-step
  `qwen2.5:3b` episodes; `/api/blue-view` trace/host parity; `npm run build`
  (bundle `index-C-ro0gvz.js`); `py_compile`; `scripts/check_source.py`
  (367 tracked Python files) and `git diff --check` passed. No headless
  browser is available; visual review remains manual.

## All seven candidate actors available (2026-10-27)

- Branch: `phase-one-final-review`; committed as `5429349`. The dashboard now
  exposes a dedicated `7 candidate models` group while retaining the full 142-option
  catalog. All seven entries load through `/api/start` in short live episodes.
- Four exact artifacts were already present: main32 risk+novelty
  (`blue/results/gpt_harness/main32_status/s0/pilot/both_s0/actor.th`),
  attention BC (`blue/results/models/bc_fact_attn1_20261002/0/agent.th`),
  RvS (`blue/results/models/rvs_14/0/agent.th`), and IQL alpha 0.5
  (`blue/results/models/iql_14a05/0/agent.th`).
- The three missing gate-ablation artifacts were retrained locally from the
  frozen schedule: `architecture_gate_ablation_v1/{set,fixed,hybrid}_s0`,
  training RNG 0, train seeds 8465-8472, evaluation seeds recorded but not run,
  6 iterations x 4 x 400-tick episodes, scorer SHA-256
  `ec4026a3c81c2746253f306fd7add00a07f42fe13533b856fb6b4d01b8402fcd`.
  Actor hashes: set `d70e6476...03efbe`, fixed `0aad1409...021966`,
  hybrid `da985c15...b2794`. These are new retrains from source commit
  `926e7c3`, not recovered original artifacts; do not attach the original
  two-seed effect sizes to them without re-evaluation.
- main32 actor hash `33ec4c02...789354d`. The main32 loader uses
  `blue.training.harness_rl.load_hook` with sampled execution and the
  max-age harness guard. Gate-ablation loaders use `actor_for` +
  `RedesignHook` + `StrictHarnessPolicy`.
- Fixed `StrictHarnessPolicy` missing-audit-attribute crash by initializing
  `candidate_audit_agent`, `record_all_choices`, and `last_candidate_audit`.
  This unblocked the gate-ablation trainer without changing action selection.
- Live Monitoring now places the interactive topology first at a wider
  1200px maximum, with metrics and reward below it. The LLM Red option
  (`llm-planner`) uses `red.blue_env.CC4LLMEnv` against local Ollama, defaults
  to `qwen2.5:3b`, and exposes `/api/state.red_llm` plus a Red-only
  `/api/state.red_trace`. Trace rows contain the validated goal/focus, native
  action and target parameters, plan status, latency and prompt hash; they
  never enter Blue inputs. Dashboard budget is 12 requests and two plans per
  agent (12-turn interval), explicitly a demo cap rather than full Red strength.
  (Superseded 2026-12-17 by the canonical 36/2/20 config; see
  `docs/current-state.md` section 7.)
  Missing Ollama/model returns HTTP 400 with a clear message.
- Validation: `/api/models` returns 142 options and exactly seven shortlist
  entries; live 3-5 step episodes passed for main32, fixed, hybrid, set,
  BC-attention, RvS, and IQL; a 4-step local `qwen2.5:3b` LLM Red run completed
  with one accepted plan and a populated trace; missing-model start returned
  HTTP 400; `npm run build` succeeded (bundle `index-Bn4jiRxP.js`);
  `test_event_time_rl.py` + `test_attention_actor.py` (9 passed),
  `test_harness.py` + `test_max_age_guard.py` (44 passed), `red/tests`
  (56 passed) and `test_dashboard_llm_trace.py` (2 passed);
  `scripts/check_source.py` and `git diff --check` passed.
  Dashboard restarted on 8765; current server PID is in the session log, not
  committed.

## SetActor fixed pilot entry (2026-10-27)

- Branch: `phase-one-final-review`; uncommitted. Added the verified
  `reference_s0` SetActor checkpoint to the dashboard as a fixed picker option
  (`setactor:gpt_harness/v2_sensitivity/reference_s0`), separate from the 137
  `agent.th` scan. The loader in `blue/policies/setactor.py` uses the saved
  manifest's `ages`/`belief` features, root-session flag, and policy settings.
- Provenance: actor SHA-256
  `75facbf39cf4bc7283e9273bb7bb8c50e7214a0ac167944bee7f26ca2c5518ea`;
  scorer SHA-256
  `ec4026a3c81c2746253f306fd7add00a07f42fe13533b856fb6b4d01b8402fcd`;
  manifest `blue-harness-redesign-v2`, status `complete`, 400-tick pilot.
- UI label is `SetActor · v2 sensitivity · reference · seed 0`, grouped under
  `SetActor fixed pilot`, and shows both hashes plus the historical status:
  near zero-residual control (+0.25 mean gain over four development episodes),
  not the later fixed 0.5 SetActor/attention blend.
- Validation: `/api/models` returns 138 options; `py_compile`,
  `scripts/check_source.py` and `git diff --check` pass; `npm run build`
  succeeds (1965 modules); a live 5-step API episode completed with this
  SetActor selected and no server error. Dashboard restarted on 8765.

## Zone-aware topology, model-catalog notice (2026-10-27)

- Branch: `phase-one-final-review`; all work remains uncommitted. The running
  dashboard on 8765 now uses `./.venv-train/bin/python -m blue.dashboard_server`
  and discovers 137 local checkpoints.
- Backend: `/api/state` and `/api/blue-view` host entries now include
  `zone_id`, `zone_label` and `zone_kind`, derived from the CAGE4 host prefix.
  `ZONE_INFO` maps the seven active Enterprise zones plus contractor/internet
  fallbacks. `/api/models` now returns HTTP 200 with `models: []`,
  `catalog_error` and `torch_available` when the interpreter lacks PyTorch,
  instead of treating a missing catalog as a server failure. Startup prints the
  `.venv-train` instruction.
- Frontend warning semantics: only an unreachable dashboard API produces the
  red warning. A catalog-only failure is a neutral blue info notice inside the
  saved-actor picker; baseline selection and launch remain available. The
  dropdown fallback reads "Model catalog unavailable — baselines still work".
- Topology redesign in `frontend/src/components/Topology.jsx`: cloud center
  instead of a "CAGE ENTERPRISE" text node; zone cards with icons for
  restricted/operational/admin/public/office/shared zones; deliberately
  non-uniform zone angles and radii; deterministic phyllotaxis host placement
  with jitter; host hover scales the node and opens an HTML status popup (name,
  agent, zone, subnet, evidence, pending action); zone legend below the graph.
- Geometry validation with the 88 live hosts: no host-host collisions, no host
  dot inside its own or another zone card, all dots inside the viewBox, and no
  dot inside the central cloud. Host hit target is 13 units; dots are 6.5 units.
- Validation: `npm run build` (1965 modules), Vite SSR render of the topology
  with nine representative hosts, `py_compile`, and `git diff --check` passed.
  Live API checks: `.venv-train` returned 137 models and 88 zone-tagged hosts;
  `.venv` returned HTTP 200 with 0 models, `torch_available: false` and the
  `.venv-train` catalog error. Manual visual review is still pending.

## React + Tailwind frontend with Vite (2026-10-27)

- Branch: `phase-one-final-review`. Replaced the hand-written
  `frontend/index.html`/`script.js`/`styles.css` page with a proper npm project under
  `frontend/`: React 19, Tailwind CSS 4 (`@tailwindcss/vite`), Vite 7 and
  `lucide-react`. Sources live in `frontend/src/`; the built app is emitted to
  `frontend/dist/`. `package.json` and `package-lock.json` are tracked;
  `frontend/node_modules/` and `frontend/dist/` are gitignored.
- `blue/dashboard_server.py` now serves `frontend/dist/index.html` plus
  `/assets/*` and `/frontend/assets/*` with traversal-safe resolution. If the
  build is missing it returns a 503 telling the user to run
  `cd frontend && npm install && npm run build`. A `.well-known/*` probe now
  returns 204, which stops Chrome DevTools' `com.chrome.devtools.json` 404 noise.
  Static responses send `Cache-Control: no-store`.
- Behaviour preserved and improved: hash routes for home/config/live/logs/
  analyst, fixed grouped actor picker with friendly `run_label` names, Red agent
  + seed + horizon config, live status/speed/pause, reward chart, interactive
  topology with hover tooltips, filterable Logs table, recursive Blue
  observation viewer, Episode JSON and SIEM NDJSON exports. The previously
  dead theme toggles now switch a working light/dark theme (persisted in
  `localStorage`), and the hidden mock Analytics/Reports/Export nav items were
  not carried over.
- `npm run dev` serves the UI at 5173 and proxies `/api` to the dashboard on
  8765; production use builds `dist/` and starts `python -m blue.dashboard_server`.
  README build/run instructions and the repository-layout row were updated.
- Validation: `npm run build` succeeds (Vite 7.3.7, 1965 modules); rerun
  `python -m py_compile` and `scripts/check_source.py`; HTTP smoke on a spare
  port returned 200 for `/`, `/index.html`, `/frontend/`, hashed JS/CSS under
  `/assets/` and `/frontend/assets/`, `/api/state`, `/api/models`, and 204 for
  the DevTools probe. No headless browser was available, so no automated visual
  test was run. The running server on 8765 must be restarted to load the new
  backend code; the old process cannot serve the Vite entry.

## Frontend folder, fixed actor picker, interactive graph, logs and SIEM export (2026-10-27)

- Branch: `phase-one-final-review`. Moved the dashboard page/script/styles from
  the repo root into `frontend/` (`index.html`, `script.js`, `styles.css`).
  `blue/dashboard_server.py` now serves the frontend folder (bare `/` and
  `/frontend/*` both work). README layout/link updated.
- Actor selection is now a fixed, friendly list. Removed the free-text checkpoint
  search; `blue/model_catalog.py` produces a readable `run_label`
  (`MAPPO · CAGE4 · seed 7 · 2026-10-04`) plus `checkpoint_step`, so users no
  longer see or type raw run folders. Weights still live in the gitignored
  `blue/results/models/`; nothing is copied into `frontend/`, matching the repo
  rule that model weights stay outside Git.
- Interactive topology: removed always-on per-host labels (clutter). Host groups
  now carry native hover tooltips with host name, owning Blue agent, evidence
  state, subnet and pending status; hover highlights the node, evidence colours
  are explained by an on-panel legend, and pending hosts pulse. Subnet nodes
  gained hover tooltips.
- New Logs tab (friendly event page): step/time/type badges, friendly Blue-agent
  labels, host/target, readable description and status pills; filter pills and
  an empty state. The live event table moved here; Live Monitoring links to it.
- Added a reward-over-steps line chart (`reward_history` from `/api/state`) and a
  live speed control (0.25×/0.5×/1×/2×/4×) posted to `/api/control` as `speed`;
  the status timer shows current steps/s. Backend validates `speed` in 0.1–8.
- SIEM export: `Export SIEM NDJSON` (toolbar and Logs page) downloads the episode
  audit trail as Elasticsearch `_bulk` pairs (`cyberally-blue-audit` index),
  labelled `cyberally-dashboard-siem-v1`, with Blue-visible risk tags and
  evaluation rows flagged `evaluation_only`. This exports dashboard events, not
  host/sensor telemetry.
- Remote check: `origin/ml-anomaly-scoring` advanced `f708710..8957795` with
  `c668711 eval: add SIEM audit trail, metrics evaluator, NDJSON exporter and
  tests` and `8957795` (ASCII console/test paths). Those commits touch only
  `loop_eval/` (`eval_siem_metrics.py`, `siem_export_ndjson.py`,
  `test_eval_siem.py`, `run_baseline_eval.py`) and contain no UI changes. They
  reference older module paths (`cc4_epymarl_wrapper`, `blue_baselines`), so they
  were not merged or consumed here; Evaluation owns `loop_eval/`.
- Merge caveat: that branch still keeps `index.html`/`script.js`/`styles.css` at
  the repo root. Integrating it later must resolve against this `frontend/` move
  rather than reintroducing root duplicates.
- Validation: `node --check frontend/script.js`, `py_compile` for
  `blue/dashboard_server.py` and `blue/model_catalog.py`, `git diff --check`.
  Live smoke: a 6-step `round_robin` episode completed under the venv-train
  interpreter with `reward_history`, `speed`/`tick_seconds`, and defense
  events carrying `action`; pause/resume + speed change validated; HTTP checks
  confirmed `/`, `/frontend/script.js`, `/frontend/styles.css`, `/api/models`
  and `/api/state`. No full test suite was run.

## Local checkpoint inventory and dashboard selector (2026-10-27)

- Branch remains `phase-one-final-review` at `926e7c3` with the pre-existing
  dashboard edits preserved. The ignored `blue/results/models/` folder contains
  137 `agent.th` checkpoints; cleanup did not remove these files.
- Inspected checkpoint state dicts with PyTorch `weights_only=True`. Inventory:
  86 online MAPPO, 23 behavior-cloning, 25 IQL/offline-AWR and 3 return-
  conditioned RvS checkpoints. Architectures: 80 vanilla recurrent, 53
  factorized recurrent, 1 factorized recurrent with one attention layer, and 3
  factorized recurrent with return conditioning. All 137 match a recognized
  architecture and supported CAGE4 observation/action layout.
- Added `blue/model_catalog.py` to read local checkpoint metadata and added an
  API-backed selector for every checkpoint plus Sleep, masked-random and
  round-robin controls. Neural choices reconstruct their saved architecture and
  temporal observation groups; RvS uses its return-conditioned loader. Results
  are labeled experimental and not treated as model endorsements.
- Replaced static host cards with a centered SVG graph: CAGE4 is the central
  node, linked to actual subnet groups and their hosts, colored only by Blue
  tracker evidence. Added a
  separate analyst page whose `/api/blue-view` response contains only Blue-owned
  hosts, retained Blue observations and tracker/pending-action state; the page
  polls that endpoint instead of `/api/state`.
- Simplified policy choice into baseline vs experiment groups with searchable
  checkpoint names and readable architecture/result notes. Tightened the event
  table into a compact, sticky-header scroll region. Replaced raw JSON on the
  analyst page with expandable, human-readable Blue observation fields.
- Experiment context shown by family: MAPPO checkpoints include regressions;
  BC attention distillation reached teacher parity in one held-out screen but
  did not confirm a gain; IQL held-out gates failed or were inconclusive; RvS
  was near teacher parity without confirmed improvement.
- Checkpoint weights remain ignored/local. The SetActor/fixed-blend architecture
  pilot artifacts use `actor.th`, not `agent.th`, so they are not included in
  this `agent.th` selector. The Oct 25 architecture result directories were not
  found in this checkout or the searched local project paths.
- Validation: catalog inspection found all 137 and marked all 137 compatible;
  Python compilation, JavaScript syntax check and `git diff --check` passed.
  No simulator episode or test suite was run. Dashboard now needs
  `.venv-train/bin/python` to inspect and load neural checkpoints.

## Phase-one dashboard integration (2026-10-27)

- Current branch: `phase-one-final-review`, based on `main` commit `926e7c3`.
- Frontend source: page, script and styles from `origin/ml-anomaly-scoring` commit
  `f708710`; replaced its LLM/MARL hero artwork with a CAGE4-labeled CSS graphic.
- Added `blue/dashboard_server.py`, a loopback-only local HTTP server using the
  existing `blue.core.wrapper.CC4MARLEnv` and `blue.core.baselines` APIs. The UI
  initially configured seed, horizon, one native CAGE4 Red variant and the
  RoundRobin or Sleep Blue baseline. It shows CAGE4 hosts, Blue belief state, actions, native
  team reward and an episode JSON export. Privileged red-session counts are
  clearly isolated as evaluation labels.
- Removed the prototype's generated fake live events, hardcoded network diagram,
  sample analytics/reports and unsupported LLM/MARL claims from the connected
  interface. This remains a CybORG simulator UI, not packet telemetry or a
  container range.
- The default system interpreter here is Python 3.14 without NumPy; the local
  `.venv` and `.venv-train` are Python 3.12 and import the CAGE4 wrapper. README
  now launches with `.venv-train/bin/python` for PyTorch checkpoint access, and
  missing dependencies produce a direct
  environment hint.
- Validation: wrapper import under `.venv`, Python syntax compilation,
  JavaScript syntax check and `git diff --check` passed. No simulator episode or
  test suite was run in this turn.
- Documentation mismatch: `docs/current-state.md` and older README history still
  describe earlier wrapper paths/branch positions; current `main` has the
  `blue/core/wrapper.py` implementation at the commit above.
- Next task: run `./.venv-train/bin/python -m blue.dashboard_server`, launch a short
  seeded episode in the browser, then record runtime fixes and confirm the
  displayed observations/actions match the live wrapper.

## OP3 v5 complete: DEV GATE FAILED (2026-10-24)

Branch `blue/contract-suite`; frozen source commit `c2c6cb6`, logged npz
SHA-256 `23ea65a346eaa98ec81e3b3614cc5ffb2155f2b9186fa1933095569173c28f41`,
guard report SHA-256 `3225431df4e1396d67d7a82e74536236881932debb385fb8228edc9bc77fce1c`.
The v5 freeze and every run result are recorded in
`docs/proposals/manifests/op3-awdc-logs-8433-v5.json` and
`docs/proposals/manifests/op3-awdc-logs-8433-v5-results.json`.

- All three extraction seeds (0, 1, 2) completed within the four-hour
  per-seed cap; 12 actor checkpoint hashes and 12 dev eval hashes were
  verified. G2 passed each time (BC mean −4189.10 vs guard −127.80;
  no forward leak).
- BC, AWDC-1, AWDC-2 and final all had mean return **−4189.10** and
  **zero Analyse coverage** on the 20 dev seeds, for every extraction
  seed. Every eval cell is identical to G1's Sleep-arm cell for that
  simulator seed. The saved final actors choose Sleep for all five agents
  on the checked first tick of dev seed 8445, despite 26–119 legal
  actions per agent. On sampled *logged* free-choice states, AWDC-1 and
  BC disagree on about half of choices: the learned weights differ but
  do not break the on-policy initial Sleep trap.
- The frozen OP2 paired bootstrap was reused with label `jsrl` mapped to
  OP3 `final` only for that script's CLI. Final minus guard: **−4061.30**
  native return points, CI95 **[−4607.35, −3509.33]** (20 paired seeds;
  10 000 resamples, rng 20261022). OP3 H1 threshold is guard −1.0 =
  −128.80; **FAILED**. The confirm suite 8481–8500 stays **CLOSED**;
  no confirm-seed audit or evaluation was run.
- Validation: 6 focused OP3 tests passed, real 128-row logged-data
  critic backward/finite-weight smoke passed, all 12 actor/eval hashes,
  data hash, source commit and dev seed sets verified. No retuning or
  code change occurred between v5 rng seeds. The result applies to
  this extraction recipe, not to all offline learning methods.

Next concrete task: design and pre-register a **new** experiment that
prevents the initial all-Sleep policy lock, retaining the untouched
confirm-suite boundary. PR checklist: Blue-owned files only; frozen
source/artifact hashes and seed lists recorded; role status updated;
runtime logs and model weights remain outside Git. Risk: the critic's
8-action sampled logsumexp is an approximation. Dependent branch changes:
none.

## OP3 v5 pre-run freeze (historical)

Branch `blue/contract-suite`; exact tested dependency commit `8704522` for the
Blue wrapper/logging stack, with OP3 logging artifact SHA-256
`23ea65a346eaa98ec81e3b3614cc5ffb2155f2b9186fa1933095569173c28f41`.
Origin was fetched this session; `origin/main` has no commits ahead of this
branch. The v5 freeze and repairs are in
`docs/proposals/manifests/op3-awdc-logs-8433-v5.json`.

The v4 seed-0 extraction finished in 1973 seconds and emitted BC, AWDC-1,
AWDC-2 and final evals, but **the result is invalid**: every checkpoint had
the Sleep arm's dev mean −4189.10. Inspection found that the mask expression
set *legal and illegal* logits to −1e9, while V(s) averaged Q values with
−inf entries for illegal actions. The resulting weights all clipped at 20.
Do not pool or reuse v4's evals with v5. Preserve the old output as defect
evidence (directory `extract_s0_v4_invalid/`). This corrects the earlier
interpretation below that the Sleep behavior was necessarily caused by the
logged-action mixture; that claim is unsupported by a valid BC extraction.

v5 repairs legal-logit masking, valid-action averaging and per-state weight
normalization, next-state TD masks, and the conservative logsumexp gradient.
It also saves hashed actor checkpoints, verifies G2 immediately after BC,
and records exact artifact hashes/seed lists. Logging, dev seeds, guard
reference (−127.80), alpha/tau/clip, actor/critic sizes and extraction rng
seeds remain fixed. Tests run: 6 focused OP3 tests passed; a real 128-row
logged-data batch completed TD backward and gave finite normalized weights.

Next: commit this new freeze before executing rng 0; if G2 passes, complete
rng 0/1/2, run the frozen paired analysis, then record H1 and leave the
confirm suite 8481–8500 closed unless the preregistered gate passes. Risks:
the conservative sampled-action critic is noisy and the 3-epoch BC may still
prefer Sleep; report those measured outcomes rather than retuning v5. No
dependent branch changes are required. PR checklist: role-owned files only,
source/data/guard hashes pinned, focused tests green, dev/confirm seed
separation retained, model weights and runtime logs remain outside Git.

## OP3 logging done + historical extraction notes (2026-10-22)

- **Logging PASS COMPLETE**: 72 episodes (12 train seeds × guard/lancer/
  sleep/random×3 policy seeds), 28 728 ticks / 143 640 agent-rows, ~500 MB
  compressed npz (`blue/results/op3_awdc_logs_v1/logged.npz`, sha16
  `23ea65a346eaa98e`), wallclock 23 min (< 3 h cap), G1 in-script gates
  never tripped. Manifest: `logging_manifest.json`.
- **OP3 freeze** committed (`2c22ee1`) BEFORE logging: source-file shas,
  real obs width 867 (skeleton's 510 recorded as wrong), env hash
  identical to the OP2 stack, G2 leak-abort rule, extraction prereg
  (actor/critic classes, ALPHA_CONSERV 0.1, TAU_W 1.0, weight clip [0,
  20], checkpoints BC-init/AWDC-1/AWDC-2/final, budget caps). Extraction
  software shas appended (`04e5928`) after logging but BEFORE any
  extraction run (constants unchanged).
- **Extraction s0** launched (`--rng-seed 0`): BC 3 epochs done (CE loss
  ~16-18, not declining — the logs are sleep-token-heavy ON PURPOSE via
  the scripted behaviours; BC-init eval currently in progress and its
  early dev returns are sleep-degenerate). G2 leak-gate (BC ahead of
  guard by > +1) is NOT expected to trip — but its inverse reading,
  BC far behind, is NOT an abort condition and the critic + AWDC
  weighting stages are the point of extraction. Watch for critic fit
  completion and the four checkpoints. The G2 formal conclusion gets
  recorded when the BC eval finishes (20/20 seeds).
- Tests: test_op3_logging (2, including byte-identical rerun) and
  test_op3_offline (staged-row/shape/critic-weight contracts) green;
  smoke ran the fit paths on synthetic dims before commit.

Next: after s0's four checkpoints — extraction rng seeds 1/2 (per
freeze), then op2_dev_analysis on labels {bc, awdc_1, awdc_2, final}
averaged across rng vs guard −127.8 (tau −1.0 per OP3 H1 rule: success
= guard minus 1.0). Confirm block only on dev-gate pass + fresh audit.

## OP2 executed to completion: DEV GATE FAILED — negative result recorded (2026-10-22)

The user launched training via `op2_pipeline.sh all` (server-install fix
`665ea96` — empty-array expansion had killed the first launch under set -u).
All six trainings completed WITHOUT any mid-run config change (G2 honored):

- jsrl_s0/s1/s2 and noguide_s0/s1/s2, ~16 min each, coverage 1.00 in every
  iteration; guide-window share fell 0.86 → 0.62 as the schedule decayed.
- Dev eval (learned arm only, 20 paired seeds, red `finite`) and the frozen
  analysis (`op2_dev_analysis.py`) ran to completion:
  **jsrl − guard −401.68 CI95 [−509.32, −306.81]**;
  noguide − guard **−178.68** [−233.92, −130.20];
  jsrl − noguide **−223.00** [−309.00, −148.22]. Gate TAU=0.0: FAILED,
  all three CIs wholly negative.
- The warm-start made the actor WORSE than its own no-guide ablation.
  jsrl_s0's eval (−1077…−1830 on several seeds) is catastrophically worse
  than its own training-window returns (−150…−360): the greedy-deploy
  vs temperature-1-sampled-rollout mismatch is suspect #1 for any later
  diagnostic pass (suspects recorded in the results record JSON).
- Per prereg reporting rules: recorded as-is, no salvage, **confirm block
  8481–8500 NOT opened** (seed_audit never run for it this stage). A
  committed artifacts/record file lives at
  `docs/proposals/manifests/op2-jsrl-guide-8433-results.json` with the
  verdict, guard means (−127.8), contrasts, artifact hashes and named
  suspects; gitignored outputs remain in
  `blue/results/op2_jsrl_guide_v1/`. One decisive positive of the stage:
  the whole pre-registered machinery (freeze → gate → fresh guard →
  paired stats) worked end-to-end and correctly rejected a bad treatment.
- Suspect list, NOT excuses: (1) deploy-time behavior shifted far from the
  rollout distribution; (2) the guide window may crowd out exactly the
  learner exposure the sparse-onset region needs; (3) 12×4 budget too
  small — recorded as an honest prereg NEGATIVE, not a proof of
  impossibility; any follow-up must re-freeze a NEW run_id.

Remote: branch pushed (origin at `665ea96` + this recording commit).
Next: OP3 (offline RL per `op3-awdc-logs-skeleton-20261022.json`) is the
user's previously chosen sequential next stage; the behaviour-logging
pass on train seeds (fresh, ≤3 h) is its first concrete task.

## G1 gate result: complete, PASSED (2026-10-22)

`blue/results/op2_jsrl_guide_v1/guard_remeasure/report.json` — 4 arms × 20
dev seeds (8445–8464), 400 steps, red `finite`, max_age 80.0, all returns
finite. git_commit `41d18ad423e1` (current HEAD);
`env_info_sha256 82d05804b3a1d58b…` — this fills the freeze JSON's
`wrapper_env_info_sha256` slot via the referenced report.

Means (native returns): **guard −127.80**, lancer −144.25, random
−722.70, sleep −4189.10. Paired: lancer −16.45 vs guard (max-age rescue
over plain lancer), random −594.9, sleep −4061.3.

G1 gate check → PASSED (report present, complete, finite). **Training
remains deferred by the user**; `blue/training/op2_pipeline.sh all`
(detached) is the exact resume point. Dev-window 8445–8464 has now been
consumed once by the G1 re-measure (allocated role: control evaluation,
per freeze) — the paired dev eval after training reuses the same window.

## OP2 pre-training prep complete (2026-10-22, user: training starts later)

All machinery up to (but not including) the training launch is committed;
user explicitly deferred the training runs. G1 re-measure was running in
the background (setsid-detached) through this step and was NOT restarted.

- **Cross-stack eval trap fixed** in `cmd_eval` (`blue/training/
  mappo_guide.py`): it evaluated with the module-level `ENV_KW`
  (hardcoded `red_agent: discovery`) instead of the `--red-agent` flag —
  a trained-on-`finite` policy would have been scored against the WRONG
  red. Fix: eval builds `env_kw` from the flag (default discovery
  preserves old behavior). Found the same class of issue once before the
  freeze; the fix predates any real dev-eval.
- **`--eval-arms learned`** added to `cmd_eval` (default unchanged: all
  four arms). The frozen analysis needs only the `learned` cells (guard
  control comes from the G1 report); skipping the 3 baseline arms × 20
  seeds × 6 models saves ~3 h.
- **Empty-buffer training guard** in `cmd_train`: with the guide window
  covering all episodes (smoke with steps=8, h0=5) there are zero learner
  rows and `ppo_central_update` crashed on `np.stack([])`. Now logs
  "no learner decisions…" and skips the update. Real runs (400 steps)
  unaffected.
- **`blue/training/op2_dev_analysis.py`** COMMITTED (this is the fixed
  analysis frozen prereg names): reads G1 guard cells + any number of
  cmd_eval JSONs, computes per-seed mean across rng dirs, paired
  per-seed percentile bootstrap (10000 resamples, `default_rng(20261022)`),
  gate point TAU=0.0 plus CI-cross-zero flag; verified on synthetic data
  (expected signs and zeroes recovered; first version had an aggregation
  bug — list of per-row dicts — producing n=0, fixed and re-smoked).
- **`blue/training/op2_pipeline.sh`** added: train (6 SEQUENTIAL runs:
  3 jsrl + 3 noguide; resume via --resume-from if a run crashed
  mid-way; matches the frozen prereg config verbatim — no annealing,
  min-coverage 0.0, seeds by --seed, train 8433–8444, steps/iters/eps
  per prereg) → eval (learned arm only, 20 dev seeds, red finite) →
  analyze (op2_dev_analysis vs G1 guard). Run detached with setsid.
  bash -n clean; NOT executed on real seeds (training deferred).
- Validated: test_jsrl_guide + test_mappo_guide + test_eval_parallel
  22 passed; tiny train+eval smoke under red finite produced sane
  manifest/eval JSONs; `git diff --check` clean.

State / next: when the user says go —
`blue/training/op2_pipeline.sh all` detached; the G1 report gate is
checked first (dev_analysis would fail loudly on missing/empty report
cells). Report numbers go to
`blue/results/op2_jsrl_guide_v1/dev_analysis.json`; seeding rule and
confirm-block mechanics unchanged from the freeze.

## OP2 frozen: JSRL shrinking-guide implementation + prereg freeze (2026-10-22)

Branch `blue/contract-suite`, base `7ac8886`, user chose sequential execution:
OP2 (JSRL) first, then OP3 (offline RL). Everything below is on this branch;
OP3 has NOT started.

Implementation (all code changed on the branch, tests green before commit):

- **Guide mechanism** in `blue/training/mappo_guide.py`:
  `guide_steps_for_iter(it, h0, decay, floor) -> max(h0·decay^(it-1), floor)`
  (1-based, h0 falsy disables); `run_team_episode(..., guide_policy=None,
  guide_steps=0)` switches per-tick between guide and learner when the tick
  is inside the window, attributing guide ticks to `n_guide` +
  `forced_cats["guide"]` while keeping the recorder clean (no PPO rows from
  guide decisions). Guide is `OrderedPolicy(scorer=LancerValues(
  fruitless_decay=0.5), max_age=80.0)`, hook stays None. `cmd_train`
  constructs the guide, schedules per-iteration windows, threads
  `red_agent` into the env kwargs, logs per-iter rows with `n_guide` /
  `guide_steps` and pins a `guide` block plus `red_agent` in
  `pilot_manifest.json`. CLI flags: `--guide-h0` (None=off) /
  `--guide-decay` 0.6 / `--guide-floor` 10 / `--guide-max-age` 80.0 /
  `--red-agent` discovery|finite; older callers missing the new attrs
  default via getattr (backward compatible, red discovery preserved).
- **Re-specified arms (recorded in the freeze)**: the skeleton's guard
  reference came from the finite_red_anchor pilot stack (`blue/harness`
  + `gpt_harness/scorer.pkl`, source commit 2f44db1). This tip has no
  `blue/harness`, so guide AND control were re-specified branch-native as
  the same policy family — ordered lancer + max-age-80 coverage guard,
  red `finite`. Performance numbers cross-stack (guard −150.21, lancer
  −151.79 on 7665–7688) are context only; the dev-window guard re-measure
  (G1) is the control used for gating.
- **`blue/training/harness_guide_remeasure.py`**: committed G1 runner.
  Guard/lancer/sleep/random arms over the dev window (8445–8464), 400
  steps, red `finite`, native returns only, with git provenance and
  `env_info_sha256`; report written to
  `blue/results/op2_jsrl_guide_v1/guard_remeasure/report.json`.
- **`blue/tests_blue/test_jsrl_guide.py`**: schedule monotonicity/floor +
  disabled-identity (byte-equal episode without guide kwargs) +
  full-window zero-PPO-rows + post-window row attribution (rows carry
  `env._tick >= 2`, i.e. only decisions after the window) + cmd_train
  manifest pins (guide block, red_agent, per-iter `guide_steps` 5 → 3).
  Note: `env._tick` is 0-based at decision time (loop tick − 1), so
  assertions compare against `env._tick`, not the loop index.

Validation this step:

- `test_jsrl_guide.py` + `test_mappo_guide.py` + `test_zone_priority.py` +
  `test_response_variants.py` + `test_legacy_ordering_gate.py`: 23 passed.
- G0 re-check at this state: `test_contract_cold.py` 8/8 (13.9 s).
- `git diff --check` clean; all three manifest JSONs parse.
- Fix-ups during testing: `hidden=64` needed in tests (phase3 body width),
  `n_guide`/`forced_cats` asserted against `r["ticks"]` (the native
  scenario can end one tick early vs `steps`), getattr defaults in
  `cmd_train`.

Freeze record:

- Frozen prereg:
  `docs/proposals/manifests/op2-jsrl-guide-8433-final.json`
  (status FROZEN-PRE-RUN; seeds 8433–8444 train / 8445–8464 dev / spare
  8465–8480 / confirm 8481–8500 gate-opened-only; curriculum
  H_i = max(200·0.6^(i−1), 10); rng seeds 0/1/2; stats rule per the
  conventions doc; source shas recorded for wrapper/baselines/masking/
  ordered/mappo_guide/residual/scorer/harness_remeasure + the two test
  files; `.venv-train/bin/python` sha; G1 report path).
- Seed audit re-run immediately before the freeze —
  `--check 8433 8500` → FREE (68 seeds, unchanged from the first audit).
- G1 re-measure launched detached (setsid) after the first attempt was
  killed by a tool timeout (process-group kill; nohup insufficient —
  use `setsid nohup ... &` for any run expected to outlive one tool call).

State / next task:

- When `guard_remeasure/report.json` exists (4×20 cells), G1 gate checks
  completes and the three training runs launch (`--seed 0/1/2`,
  `--train-seeds 8433..8444`, `--iters 12 --eps-per-iter 4 --steps 400`,
  guide flags per freeze, `--red-agent finite`, out
  `blue/results/op2_jsrl_guide_v1/jsrl_s{0,1,2}`), sequential/one process.
- Then dev eval (8445–8464) vs G1 guard with the frozen stats rule; the
  8481–8500 block needs a fresh seed audit before opening.
- OP3 stays second: fresh behaviour-logging pass on train seeds before
  any extraction (per its skeleton).

## OP2/OP3 prereg skeletons + seed audit (2026-10-22)

Branch `blue/contract-suite` (same worktree). Docs-only, no runs launched.
Deliverables: seed audit, two pre-registration skeleton JSONs, one conventions
doc:

- **Seed audit**: `python -m blue.training.seed_audit --check 8433 8500` —
  **FREE, no recorded consumption** (68 seeds; 112 used seeds found from
  structured sources). This is the last audited-free window.
- **Skeletons** (docs/proposals/manifests/, both parse-clean, explicitly
  mark status "skeleton, not frozen"):
  `op2-jsrl-guide-skeleton-20261022.json` — JSRL shrinking-horizon guide
  warm-start (guard as frozen guide, H_i = max(200·0.6^i, 10), mappo_guide
  harness, 4 arms incl. no-guide ablation, ≤6 h torch CPU); needs nothing new
  except a guide-injection point in the rollout loop.
  `op3-awdc-logs-skeleton-20261022.json` — masking-aware offline extraction
  (BC init + AWAC-family advantage-weighted extraction with CQL-style
  critic, no online stage); **the prereg's central data finding: no
  transition logs exist under the current wrapper obs contract**
  (offline_logs_14* are 872-dim legacy-obs; bc_demos_rr lack rewards; only
  scorer-row npz are current-era) so OP3 requires a fresh behaviour-logging
  pass (60–120 eps on train seeds, ≤3 h) before extraction (≤4 h); legacy
  872-dim conversion explicitly rejected; historical IQL numbers stay
  historical.
- **Conventions doc** `docs/research/op2-op3-prereg-skeletons-20261022.md`:
  shared seed allocation (train 8433–8444 / dev 8445–8464 / spare
  8465–8480 / confirm-on-gate 8481–8500 — the margin experiment's
  confirm-block-only-on-gate-pass pattern), stats rule (paired per-seed
  bootstrap n=10000 rng_seed=20261022, ReBRAC-style multi-seed reporting),
  gates G0 (cold-contract audit green at frozen commit) / G1 / G2, and the
  explicit freeze checklist (source shas + `get_env_info()` hash, commit
  before first rollout, fresh seed_audit immediately before opening 8481+).

Validation: docs-only diff — `git diff --check` clean; both JSONs parsed
successfully; no tests run (none required; no code touched in this step).
PR checklist: three new doc files; no code change in this step; no schema,
reward, or topology change; no dependent branches. The freeze checklist must
be executed before any run launches; if the user freezes OP2 first, the
guide-injection implementation lands on this branch and is tested before
freeze. Next concrete task: user picks OP2 / OP3 / sequential-both; the
freeze checklist then produces the committed frozen prereg files.

## Training-test triage (2026-10-22)

Branch `blue/contract-suite` (same worktree as the OP1 audit). The 7
pre-existing failures on tip `7ac8886` were diagnosed; two distinct root
causes, both fixed on this branch. Full suite via `.venv-train`:
**279 passed, 1 skipped, 0 failed in 11:00** (baseline was 264/7/1 + the 8
new cold-contract tests).

1. `test_eval_parallel.py` (4 failures: pool_matches_serial,
   cross_worker_determinism, spawn_matches_serial,
   pool_result_cache_serves_identical) — real code defect:
   `blue/policies/eval_parallel.py:205` calls `mp.get_context(start_method)`
   but `multiprocessing` was never imported here, so `run_pool` crashes on
   ANY cache miss (fresh worktrees have an empty `blue/.cache/`; the
   author's machine was served pre-populated cache hits, hiding the bug).
   Fix is one line: `import multiprocessing as mp` with the other stdlib
   imports. All 7 tests in that file now pass in 30.7 s.
2. `test_risk_ablation.py::test_risk_factory_selects_the_right_model` (missing
   `blue/results/risk_model_v2.pkl` via `RiskPriority`),
   `test_risk_ablation.py::test_feature_dim_is_15_in_both_arms` (missing
   `blue/results/scorer_mlp.npz` via `build_actor`) and
   `test_mappo_guide.py::test_resume_continues_from_saved_state` (same
   scorer artifact via `phase3_model`) — not code defects: both artifacts are
   gitignored trained checkpoints, present in the main checkout (verified:
   those 3 tests pass there, `-p no:cacheprovider --basetemp=/tmp/opencode/...`
   with no cache writes) and absent in any fresh worktree.
   Fix on this branch, two parts: explicit skip-guards with reasons
   (`_require_artifacts` in `test_risk_ablation.py`; inline skip in
   `test_mappo_guide.py`) so fresh worktrees report "gitignored artifact(s)
   absent" as a skip instead of a FileNotFoundError; and untracked copies of
   the two artifacts into this worktree's `blue/results/` so this machine
   still exercises them fully (not committed — this is local-only state and
   that is intentional).

Behavioral note for review: the skip-guards change failure→skip semantics for
3 artifact-backed tests in artifact-less environments. This is the honest
status (a fresh clone cannot run load-tests for weights it does not have),
but reviewers should confirm they prefer explicit skips over failures there;
alternative is a documented no-guard policy. No production/runtime code
outside `eval_parallel.py` imports changed; no schema/reward/topology change;
no seed block consumed.

Validation: `pytest blue/tests_blue/test_risk_ablation.py
test_mappo_guide.py test_eval_parallel.py test_contract_cold.py -q` — 31
passed in 57.8 s; then full `pytest blue/tests_blue -q` — 279 passed,
1 skipped, 11:00. `git diff --check` clean. Dependent branches: none, but
`main` and any worktree-based flow inherit the `eval_parallel.py` crash on
cache miss — that fix should ride the next Blue PR; teams with populated
`blue/.cache/` were silently unaffected. Next concrete task: OP2/OP3 choice
(pre-registration + seed-audit 8433–8499), now unblocked since the harness
test suite is green.

## OP1 wrapper cold-contract audit (2026-10-22)

Branch `blue/contract-suite` (worktree `worktrees/contract`), based at `7ac8886`
(same tip as `blue/web-research-20261022`; user selected OP1 from that research
report's one-pagers). Deliverable: `blue/tests_blue/test_contract_cold.py` —
8 tests, 17.4 s, all passing, running the **unmodified native scenario**
(native red agent, no mock substitution), unlike `test_foundation.py` which
mocks red/green for determinism.

What the audit establishes on this tip (OP1 acceptance check from
`docs/research/web-research-20261022.md`): every enabled mask slot decodes to
an owned host that the simulator action space supports, for all 5 agents at
every step of full native episodes (no slot for a non-existent host);
masked-random policy actions are always masked-in; seed 7629 reproduces the
native episode byte-identically across two runs (actions, rewards, terminal
flags, pre-step state); off-mask choices are coerced to Sleep and never become
pending; extreme indices (1e6, -3) do not crash or corrupt; concurrent pending
Analyse actions across all 5 agents attribute to their own (agent, host) pair;
a successful Remove enters VERIFY (never CLEAN), historical artifacts are not
kept as current measurements, and the follow-up Analyse is a distinct
observed-verification fact; privileged reads (`_compromised_set`,
`count_compromised`) leave `get_state()` bytes unchanged and agree on counts;
the native horizon end reports `terminated=True, truncated=False` with
`info["episode_limit"]` truthful and rejects further steps until reset; reset
clears all pending state. No reserved seed block consumed (seed 7629 is the
already-spent baseline seed); no code outside the test file changed.

Pre-existing failures found while baselining this tip (unchanged by this
work; 7 of 272 suite tests, all torch/training-harness, not wrapper-contract):
4x `test_eval_parallel.py` (pool_matches_serial, cross_worker_determinism,
spawn_matches_serial, pool_result_cache_serves_identical);
`test_mappo_guide.py::test_resume_continues_from_saved_state`;
`test_risk_ablation.py` (risk_factory_selects_the_right_model,
feature_dim_is_15_in_both_arms). 264 passed, 1 skipped, 10:49 full-suite
baseline. These need diagnosis before OP2/OP3 training work relies on them.

Validation: `pytest blue/tests_blue/test_contract_cold.py` — 8 passed
(OPENBLAS_NUM_THREADS=1, `.venv-train` python, PYTHONPATH=repo root);
`git diff --check` clean. PR checklist: single new test file, no
runtime/config/schema/reward change, no dependent branch changes; the 7
pre-existing failures live in `blue/training/` code and should be triaged
where that code is being changed, not here. Risks: native-red determinism
assertions depend on scenario identity — if the simulator snapshot changes,
the byte-identical episode test is the first thing that should flag it (this
is intended). Next concrete task: triage the 7 pre-existing training-test
failures, or proceed to OP2/OP3 pre-registration + seed-audit of 8433–8499
(user decision pending).


## Event-time RL / Qwen Red (2026-10-24, in progress)

Branch `blue/event-time-rl`, based on `7ac88861970744f5328d60434cbb07734c3a522c`;
merged-main dependency inspected at `01140fe517c056444e4e95430b034b35bd8aadf5`.
The GPT-Blue harness candidate to inspect/port is exactly
`f32ba7284d7000127bacb6f09fab2dcf980d7048`; it has **not** been merged.
Proposal: `docs/proposals/blue-event-time-qwen-20261024.md`.

The user chose a smaller Qwen Red planner for the new RL experiment. Blue's
`llmred_eval.py` now accepts `--model` (default `qwen2.5:3b`) while Red's
shared default remains unchanged. Installed Qwen digest is
`357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`
under Ollama `0.40.0`, loaded 100% on GPU. A 20-tick wiring check at spent
seed 7629 returned 0 for both Lancer arms; a 400-tick preflight on that same
seed returned -134 native Blue reward with 12 Red plan requests, 71 Blue
remediation actions, and 27 confirmed hosts (399 native ticks). These are
preflight observations, not a Qwen baseline or RL outcome. Earlier Llama 8B
returns/variance are not compared numerically to this new attacker regime.

The evaluator adds strict-guard Lancer, action-stream SHA, exact model/config/
source/artifact fingerprinting for durable partial episodes, and refuses a
cross-run cache. Focused same-guard no-op hook parity test passed (1 passed,
1 warning); syntax and diff checks passed. The historical actor/risk artifacts
were rehashed as
`f5afa909efeee600637e3cd01279ac8e1818b469133c752f770045f254267a4e`
and `64b3c7ae7775a1cd447de11bfd453fafa1097ea730b8ffffb7351dfd71473f93`.
Runtime JSONs live in ignored `blue/results/event_time_rl/`. No final seeds
eligible under this experiment's audit have been used; the nominal 7809–8200
block already contains 20 historical seed uses, so it is not wholly fresh.

The first 24-seed Qwen headroom launch stopped before any episode because the
legacy actor constructor read an ignored initialization file missing from the
isolated worktree. The evaluator now builds the identical 15-feature network
directly and loads all saved weights; the aborted log is preserved. The
restarted headroom run is in progress and persists each episode to JSONL.

The tested GPT-Blue v2 actor/critic/credit modules were ported from exact
`f32ba72`. Review found that GPT-Blue **already** implements elapsed decision
time and lambda=1 Monte Carlo and ran a four-model, one-episode local smoke.
The revised experiment isolates bootstrapped lambda=0.9 versus lambda=1.0,
both with the same strict coverage guard, Qwen Red, PPO, architecture, scorer,
and rollout budget. The new `event_time_rl.py` runner reuses the audited
`decision_credit`/`update` code. A finite-Red 40-tick mechanics run for both
arms yielded the same first action digest, 94 learned decisions and -17 native
return; target means differed (-10.39 versus -4.02) and both produced finite
nonzero actor gradients. A one-seed evaluation load also passed. These are
mechanics checks, not policy gains. The scorer copied into ignored results
has SHA256 `ec4026a3c81c2746253f306fd7add00a07f42fe13533b856fb6b4d01b8402fcd`.
The evaluator now includes an untrained mixture with the same sampling
distribution, so stochastic exploration is controlled separately from
learning. A finite-Red score-margin check on spent seed 7629 found 663 free
strict-guard decisions, median top-two Lancer score gap 0, 97.0% gaps <=0.5.
The frozen ±0.25 residual can therefore change host ordering on most free
decisions; the observed small gradient is not an action-range impossibility.
The strict-guard runner excludes single-candidate guard choices from actor
gradient rows and reports their count. A rerun on finite seed 7706 recorded
87 learnable and 7 forced singleton choices with the same -17 native return;
the saved-iteration loader and an untrained-mixture evaluation control worked
on finite seed 7641. All iteration actor/critic weights are retained for the
predeclared development checkpoint rule. The new singleton-focused test and
ported redesign tests passed (15 passed, 1 upstream warning).

The 24-seed Qwen headroom batch completed 24 Lancer episodes and seven
strict-guard Lancer episodes before the WSL environment restarted at 20:51
local time (kernel boot log, no Python traceback or OOM message). Its durable
partial JSONL retained all 31 episodes; the same run fingerprint was accepted
on relaunch, which resumed at strict-guard seed 7648. No RL training has been
claimed from this headroom batch.

A full 400-tick finite-Red mechanics run exposed near-zero policy movement
under the inherited update settings (exact KL 1.05e-7 despite 718 learned
decisions). The predeclared update-magnitude calibration on spent seed 7706
selected candidate C2: `bonus=1.0, explore=0.5, actor_lr=0.003`, with default
`critic_lr=0.0003, temp=0.5`. C1 KL was 0.000497; C2 KL 0.003607, sampled
override rate 0.3943, finite gradient, clip fraction 0.0445. Both C1 and C2
initial rollouts returned -236; returns were not used in selection. These
settings are shared by lambda=1 and lambda=0.9 Qwen pilot/main arms and are
frozen before either Qwen RL training run.
The Qwen trainer now rejects any tag/digest/version other than the recorded
`qwen2.5:3b` / `357c53fb…` / Ollama `0.40.0` combination. The headroom analysis
script checks all three arms and 24 seed pairs, then uses 10,000 whole-seed
bootstrap resamples for descriptive development intervals. Two synthetic
analysis checks and 15 mechanism/redesign checks passed (17 total). Historical
actor checkpoint load plus a 40-tick finite-Red hook smoke also passed.
The historical actor/risk checkpoint also loaded and ran a 40-tick finite-Red
hook smoke in the isolated worktree, after removing its unnecessary dependency
on a missing initializer file. Focused integration checks: 25 passed,
1 upstream warning; Python compile and `git diff --check` passed. One earlier
full focused run failed solely because a 24 KB ignored legacy test fixture was
absent from the new worktree; copying the exact artifact made its targeted test
pass, and the 25-test rerun passed. The fixture remains ignored.

The Qwen headroom relaunch has completed both 24-seed Lancer arms and is now
running the historical actor with the same strict guard. Training has not
begun. The restartable pilot launcher is
`blue/training/event_time_pilot.sh`: two RNGs each for lambda 1.0 and 0.9,
two iterations of two 400-tick Qwen episodes per run. It skips complete runs,
resumes from a full iteration checkpoint, and archives a start interrupted
before its first checkpoint. The trainer now accepts a docs-only HEAD change
on resume while checking executable source-file hashes and retaining the
original run commit. A 40-tick finite-Red two-iteration run resumed after a
synthetic HEAD change, retaining its original commit in the manifest. Evaluation
also persists whole seeds atomically and resumes by seed after checking the
run manifest and evaluation configuration; a two-seed finite test was
interrupted after the first seed, then completed without rerunning it. The
focused event-time tests passed (17 passed, 1 upstream warning); shell syntax,
Python compile, and diff checks passed. No final seeds were opened.

The seed audit exposed an older ledger error before final evaluation: 20
numbers inside nominal final block 7809–8200 already occur in earlier
seed-bearing work (7809, 7901–7908, 8001–8008, 8123–8124, 8200). This
experiment excludes all 20 conservatively, leaving 372 eligible seeds;
the ascending-list SHA256 is
`5c42866da56a94d25ddb96320242e9e7372240e4ae63f8bdd3584b5d2a0c2761`.
The final prefix length remains undecided pending Qwen variance and a fresh
audit; the runner still refuses the entire nominal block. The unrelated
`8501+` reservation dispute remains untouched.

The completed 24-seed Qwen development headroom comparison reports native
mean return `-183.17` for Lancer, `-165.71` for strict-guard Lancer, and
`-171.96` for the historical guarded actor. Historical actor minus the
**same-guard** Lancer is `-6.25`, paired 95% bootstrap interval
`[-28.17, 13.67]`; there is no established RL gain. All arms made about
12 Red plan requests per episode. Ignored result JSON SHA256 is
`38b8379b56477db5a890795183f36755e16a83756c21f641ec50126c7f4577eb`;
analysis lives in `blue/results/event_time_rl/qwen_headroom_analysis.json`.
A Qwen trainer-factory wiring run (40 ticks, spent training seed 7706) had
93 learnable decisions, seven forced singletons, finite gradients, KL
`0.000637`, three Red requests, and native return `-3` (mechanics only).
The branch was pushed to `origin/blue/event-time-rl` before the pilot.

The frozen Qwen pilot completed all 16 training episodes (lambda 1.0 and
0.9, RNGs 0/1, two iterations x two episodes/run). The no-return-selection
audit in `blue/results/event_time_rl/pilot_gate.json` passed: same executable
source/model/scorer pins, intact saved checkpoints, coverage 1.0, positive
free-decision gradients, and all eight exact KL values in [0, 0.02]
(range 0.000176–0.005844). Initial requested Blue-action hashes match
between lambda arms for both RNGs, so the first-policy comparison isolates
the credit target. Training returns are not efficacy evidence. A four-seed
development evaluation of every pilot model at saved iteration 2, with
strict-Lancer and untrained-mixture controls, is running in ignored results.
Before those evaluation outcomes were available, the main primary checkpoint
rule was fixed to **iteration 12 for every run**; earlier checkpoints are
diagnostic only. This replaces a costly and selection-prone unspecified
dev-checkpoint search in the original plan.

At the user's request, the pilot development evaluation was paused after
two complete seeds in the first model to audit GPU placement. Ollama reports
Qwen `qwen2.5:3b` at **100% GPU** on the RTX 3050; a separate live 1,000-token
generation sampled `nvidia-smi` 16 times and measured 48–89% GPU utilization
(83.8% mean, about 2.2 GB VRAM). The training venv's PyTorch is CPU-only,
but profiling a 40-tick finite-Red RL update measured 0.147 s in the PPO
optimizer versus 6.573 s in the simulator rollout, with policy/simulator work
dominating. Installing CUDA PyTorch would not move those CPU simulator and
feature operations to GPU and would compete with Qwen for VRAM. No Qwen CPU
fallback was found. The evaluation resumed from its atomic two-seed report
without rerunning seeds 7641–7642; the independent diagnostic generation was
outside all simulator episodes and is not evaluation data.

Next: finish the four-seed Qwen pilot development evaluation, measure runtime
and paired variance, then freeze the final power target and start the main
equal-budget lambda comparison. No shared contract, simulator,
Red-source, or checkpoint migration is needed for the Qwen model switch.
PR checklist:
confirm model digest/source and seed separation, keep native rewards/privileged
labels out of actor input, validate fallback/action masks and pending timing,
report lower-tail episodes and independent training seeds. No messages or review
requests have been sent to teammates.



## Architecture long-run preparation (2026-10-12)

Branch `blue/kaggle-architecture-longrun`, based on the reviewed architecture
screen commit `82632bc`. No remote run has been launched yet. The prepared
experiment holds the MAPPO-style harness, finite Red, coverage guard, risk
scorer, and optimizer settings fixed while comparing nine actor configurations:
MLP 64/128/256/512, attention 128/256, GRU-128, graph-128 and its self-only
control. MLP-512 and attention-256 add larger candidates. Training uses the
audited, reserved-for-this-study development block 7730–7800 (71 seeds), with
32 × 4 on-policy episodes per model and five independent training RNG shards
(45 models; 5,760 training episodes). The separate evaluation cohort is the
reused development block 8221–8252, explicitly not held-out evidence; the final
block 7809–8200 remains untouched.

Both greedy-diagnostic and sampled evaluation are retained. Controls include
Lancer, coverage guard, Sleep, masked random and the untrained harness. The
aggregate unit is the independent training RNG seed; the 32 shared evaluation
episodes are blocked within each model and are not treated as extra training
replicates. Each training RNG is split into three architecture-group Kaggle jobs
(fifteen jobs total), each about 768 episodes. The previous architecture screen
averaged 28.8 seconds per rollout (range 16.5–44.1), implying about 6.1 hours
per job on average and 9.4 hours at the slowest measured rate, before setup.
Kaggle packages pin
the GitHub source commit, runtime lock, scorer and golden prediction hashes, and freeze full seed lists. Preflight stops
before training if runtime, scorer predictions or the simulator smoke episode
drift. Kaggle launch remains pending until the code is committed/pushed and
private dataset/kernel upload succeeds.

The full package schedules 11,520 episodes including evaluation and repeated
controls. No result or superiority claim exists yet. Outputs/checkpoints
must remain outside Git. Next: review smoke checks, commit/push this branch,
prepare private Kaggle inputs, launch fifteen separate CPU shards, download all
outputs, and aggregate with the training-seed paired intervals.

## Web research pass (2026-10-22)

Branch `blue/web-research-20261022` (worktree `worktrees/research`), branched from
`7ac8886` (same commit as main's audit tip; `origin` reachable but unchanged during
the session). Deliverable:
[`../research/web-research-20261022.md`](../research/web-research-20261022.md).
This is a research-only handoff: no code changes, no training, no seed consumption
(8433–8499 remain the last unclaimed window; `blue/training/seed_audit.py` must run
before any pre-registered block).

Two questions answered under the user-approved plan (both goals equally, ~1 week
budget, broad ~20-entry verification): (1) what did CAGE4 winners actually do —
verified via Kiely et al. AAAI-25 that no RL submission beat the top scripted
heuristics, with invalid actions on non-existent hosts and missing configuration
cues as the named failure causes; no public repos for Team UC/Lancer/Punch;
Cybermonic (GNN MARL) needed ~10^4-scale-episode convergence and still trailed;
H-MARL (arXiv 2410.17351 = RLJ 2025 Paper77) reports returns but has no heuristic
baseline. (2) Does imitation→RL fine-tuning beat imitation at our budget — verdict:
only two budget-feasible families exist, offline RL reusing collected logs
(AWAC 2006.09359 / ReBRAC 2305.09836 protocol) and scripted-guide shrinking-horizon
warm start (JSRL 2204.02372 / Kickstarting 1803.03835); Q-pretraining is verified
useless (2607.27203) and MAPPO-scale re-runs are underpowered at this budget
(Cybermonic datum).

Citation verification (~20 entries + recovered batches, corrections in doc
Section C): wrong IDs fixed for PEX (2302.00935), SPOT (2202.06239), EDAC
(2110.01548), MSG (2205.13703), DVRL (1806.02426, Igl not Zintgraf), JSRL
(2204.02372), RvS (2112.10751) + Brandfonbrener (2206.01079), RLPD (2302.02948),
Codevilla (1809.04843), robomimic L3 (2108.03298), Mandlekar author corrections,
Bates (2503.03245), Lyu (2102.04402 AAMAS 2021 + JAIR 2408.14597), HKS (2207.11584),
blocked-CV (Bergmeir CSDA 2012/2018; Roberts Ecography 2017), SMODICE (2202.02433),
Q-Transformer (2309.10150; regret-bound attribute dropped), Rigaki (2308.12086,
ICAART 2024; "Model Exfiltration..." title unverified — do not cite). Do-not-cite
list is in the report.

Novelty scan: LLM-as-red-agent inside CAGE2/3/4 not found in literature (our
LLM-Red direction appears novel); belief/hypothesis-testing-gated remediate-or-not
not found (candidate paper angle matching our Remove≠clean rule); attacker-regime-
conditioned imitation in cyber not found (theory exists robotics-side, so frame as
cyber application). Eight one-pagers (OP1–OP8) in the report order the work: OP1
wrapper-contract suite first (no training), then OP2/OP3 as the pre-registrable
budget-feasible experiments; OP5 makes multi-seed reporting mandatory for all
future Blue experiments.

Validation: research-only diff; `git diff --check` is the relevant check; no
simulator/training checks run and none required (no code touched). Risks: score
figures quoted from the AAAI-25 paper are session-verified but should be re-checked
against the published PDF before external decks; negative-search novelty claims are
medium-high confidence, absence can never be proven. No teammate messages or review
requests were sent; no shared schema/reward change proposed. PR checklist: docs-only
change, no dependent branch changes, review the do-not-cite list before any deck
reuse. Next concrete task: user decision on OP2 vs OP3 (or OP1 immediately — it
needs no compute), then pre-registration + seed audit if either is chosen.

## Research audit (2026-10-03)

Branch `blue/mappo-training` at `a6eab7e`; exact main dependency
`6f1d1ca`. Primary-source review in
[`blue-rl-feasibility-audit-20261003.md`](../research/blue-rl-feasibility-audit-20261003.md).
This research-only handoff records no new training or simulator result.
Code inspection found that `blue_fqe_select.py` fits the candidate's action
to the logged action's reward, making its FQE ranking invalid; the earlier
claim that six checkpoints have equal offline value is retracted. Other
findings: `blue_iql.py` updates but never reads target `qt`; offline logs
drop the last reward/mark the prior tick terminal; extraction CE omits
validity masks; linear shared recurrent context cancels in same-command
host comparisons. The report ranks correctness checks, episode validation,
contextual host scoring, DAgger, coverage-preserving extraction, and later
duration/attacker work. These are proposed experiments, not implemented
changes. `git diff --check` is the documentation check; no simulator or
training checks were run. This handoff needs no schema/reward change or
dependent branch migration. PR checklist: review primary citations,
verify the local algebra, preserve the untouched final seeds. Next concrete
task: repair offline transition/FQE correctness, with a tiny known-MDP
calibration before checkpoint selection.

## Telemetry producer implementation (2026-10-01)

Branch `blue/telemetry-schema`, base/main dependency
`2f0cfb67ae1d3b2da6a1b1ccff28eff9e1a5c915`. Created this task branch from
main after its schema-only fast-forward. Existing staged/unstaged training work
and unrelated untracked files are preserved in the original checkout.
Publication uses a separate worktree to exclude that work. User explicitly
requested committing and pushing telemetry directly to main; role review
remains pending, so this does not mark the schema accepted.
Older sections' claimed current branch is historical, not this checkout's branch.

Delivered `blue_telemetry.py`: frozen Proc/Conn/File/Auth records, strict JSON
serialization/validation, source-field simulator ticks, simulated provenance,
and schema-only parity with all ten existing features. Optional wrapper
`get_telemetry(agent_id)` exports only that agent's local Blue view. Actor inputs,
masks and native simulator behavior stay unchanged. `blue_collect_telemetry.py`
writes JSONL plus reproducibility manifest, using schema records for features.
Native Red is active; data is unlabeled and not a verified benign training set.
The proposed contract now documents nullable fields, owner/name retention,
external availability and retained-row semantics. Repeated rows are not new events.

Validation: 18 focused telemetry tests passed; isolated main-based publication
suite 60 passed in 32.59 s. Earlier local full Blue suite: 67 passed, with
8 existing upstream warnings in 54.76 s (includes uncommitted MAPPO tests). Real tests cover all agents, live passive
events, Analyse, reset, feature/mask parity, artifact hashes and no-overwrite.
No long training, real-sensor experiment, SIEM integration or detector fitting.
Environment/Evaluation review remains pending; shared contract not accepted.

After timestamp validation/runtime-manifest refinements, focused tests again
passed (18). CLI smoke: seeds 8123/8124, 30 native steps, round-robin policy,
300 agent snapshots including reset/final views. Artifacts are ignored under
`runs/telemetry-smoke-20261001/` (`telemetry.jsonl`, `manifest.json`).
Final `git diff --check` passed. Existing Git staging was preserved.

PR checklist: producer additive, old consumers unchanged, schema versions recorded,
no privileged labels in collector, no upstream edits or tracked runtime artifacts.
Future consumers migrate after affected-role review; old checkpoints remain
compatible because existing policy features/actions did not change. No teammate
messages or review requests sent. Existing training files/index remain untouched.

Resume: inspect telemetry diff and test results; obtain Environment field-shape
and Evaluation JSONL/time-unit review before merge. Then implement a separate
anomaly experiment with train/validation episode splits and clearly separated
evaluation labels. Example collection command lives in the schema proposal.

**Last updated:** 2026-09-30

**Owner:** Sourav

**Working branch:** `blue` (singular Blue branch; task branches consolidated
and deleted local+remote, `origin/blue` tracks it). Head carries BLUE-02,
BLUE-03 conformance, the docs handoff, and foundation-v2 below.
**Base commit:** `e605ef3` (`chore: import CAGE4 prototype and establish team workflow`)
**Merged in:** `origin/main` at `f8a9deb` — `blue/foundation` was fast-forwarded
into `main`, so both refs are identical and Environment, Red and Evaluation can
branch from `main`.
**Current state:** BLUE-01 foundation is complete as `7b76fc2` plus `58b6cc7`,
merged into `main` at `f8a9deb`/`d05d043`. Landed since, both pushed, both
unmerged: BLUE-02 baselines as `4471c27` on `blue/baseline-policies`
(`blue_baselines.py` + `tests_blue/test_baselines.py`, 9 tests) and BLUE-03
runner conformance as `3b414b4` on `blue/epymarl-conformance` (stacked).
Full suite: 34 passed, 1 skipped (torch-only test, runs in train venv).
Seed-7629 step-200 numbers recomputed under the fixed wrapper (see below);
the historical broken-wrapper targets are superseded.

Read `docs/current-state.md` before this file. It carries the measured facts and
the trap list that everything below depends on.

## Goal

Build a reliable CAGE4 Blue defender, establish strong baselines, then train and
evaluate MAPPO and attacker adaptation. Read root `AGENTS.md`,
`docs/implementation-plan.md`, `docs/contracts.md`,
`docs/archive/blue-agent-plan.md`, and the correction at the top of
`docs/archive/handoff.md` before changing code.

## Current Blue changes

Committed in `7b76fc2` and `58b6cc7` on `blue/foundation`:

- Reworked `blue/cc4_epymarl_wrapper.py`: reset the shared simulator
  once, apply explicit seeds and advance the RNG when none is supplied, reject
  host overflow instead of truncating, track exactly one pending action per
  agent, merge observations for every visible host every tick, keep simulator
  validity masks separate from opt-in evidence masks, and distinguish native
  termination from horizon truncation.
- Capacity raised to the scenario-derived 51 hosts. At seed 7629 agent 4 sees 38
  hosts, so the current dimensions are 510 local observation features, 155
  discrete actions, 2550 concatenated state.
- `CC4BlueWrapper` is a single-agent facade over the same joint-step
  implementation rather than a parallel copy of the bookkeeping.
- Reworked `blue/blue_action_masking.py`: pending actions no longer
  overwrite belief, `Restore` stays reachable in validity mode, and successful
  remediation transitions to `VERIFY` instead of declaring the host clean.
- Added `blue/tests_blue/test_foundation.py`.
- Added live tests for lost target sessions (Analyse/Remove/Restore returning
  `FALSE` when the child session disappears mid-action, with the original target
  still attributed and no clean label inferred), overdue-action failure, reset
  clearing unresolved pending state, and passive Monitor event replacement with
  timestamp advancement.

Drafted this session, not committed to any contract yet:

- `docs/current-state.md` — measured facts, branch topology, trap list.
- `docs/coordination/blue-action-space.md` — per-agent host bounds proposal.

## Verification already completed

- From `cage-challenge-4`: `..\.venv\Scripts\python.exe -m pytest -q tests_blue`
  — **20 passed** (12.7 s).
- Three masked-random episodes (seeds 42, 7629, 7630), 75 steps each —
  completed; per-agent common rewards matched and action masks held.
- `.venv\Scripts\python.exe scripts\check_source.py` from repo root — 163
  tracked Python files parsed.
- Measured this session, masked-random policy, seed 7629 unless noted:
  - 44 ms per joint step, 0.19 s reset, ~18 s per 400-step episode.
  - True-state Red sessions via `get_true_state(info).data`, host-wide: 1 at t0,
    13 user + 21 root at step 100, 17 + 27 at step 200, 18 + 15 at step 300.
  - `host_ground_truth()` over `blue_agent_4`'s own observation view: 0 for every
    host at every one of 399 steps, across seeds 7629, 7630 and 7640. Note the
    true-state count is host-wide and the Blue-view count covers agent 4's hosts
    only, so they are not a like-for-like ratio.
  - 162 of 399 steps carry nonzero reward; the first ~135 do not. Mission phases
    are `(134, 133, 133)`; phase 0 is pre-planning.
  - 1374 of 1995 agent-ticks had exactly one legal action (Sleep) — 69 %.
  - Live nonzero features within a single agent's observation: 22–39 %.
  - Per-agent host counts across seeds 7629–7660: agents 0–3 hold 7–14 hosts
    with exactly 1 router each; agent 4 holds 29–38 with 3 routers. Scenario
    bound is 17 per subnet, 51 for agent 4.
  - `CybORG/Agents/Wrappers/TrueStateWrapper.py:62` raises `AttributeError`
    against this snapshot because `get_true_state(info)` returns an
    `Observation`, not a dict; `CybORG.Agents.Wrappers` also imports Ray.
- Not done: no MAPPO training, no EPyMARL integration, no heuristic benchmark,
  no historical baseline reproduction, no upstream test-suite run.

## Next steps

1. ~~Torch blocker (resolved 2026-09-30, pending Environment review).~~
   `.venv-train/` rebuilt with uv 0.12.5 against the system Python 3.12.10:
   `torch==2.14.1+cpu` (PyTorch CPU index) + sim pins identical to `.venv/`
   (numpy 1.26.4, gym 0.26.2). Verified: torch import/matmul, Linear+Adam
   optimizer step, CybORG import in the same process, all 29 Blue tests green
   under `.venv-train`. uv verdict: yes for 3.12 env management (venv+install
   in seconds, `uv pip` resolves the draft pins cleanly), but uv cannot
   deliver 3.10 here — `uv python install 3.10` downloads yet never executes
   (WinError 4551, Application Control; only system 3.12 runs, and torch 2.2.0
   has no cp312 wheel). So the documented 3.10 target needs an IT-approved
   interpreter install, not a tooling change. Drafted pins:
   `environment/requirements-{sim,train}.txt` (uv-native rebuild commands in
   the train file's header); `.gitignore` covers `.venv-train/`. Note:
   uv venvs ship without pip — manage `.venv-train` via
   `uv pip --python .venv-train\Scripts\python.exe`. `environment/setup_uv.ps1`
   now rebuilds + verifies both venvs from scratch (29/29 suites each).

## BLUE-03 progress (`3b414b4` on `blue/epymarl-conformance`, pushed)

- EPyMARL pinned at `cbc38c09` (`uoe-agents/epymarl` HEAD 2026-09-30, shallow
  clone in machine-temp, not in Git). EPyMARL itself is NOT installed; no
  install was needed for conformance.
- `CC4MARLEnv` now accepts the runner's `common_reward`/`reward_scalarisation`
  kwargs (native reward is already one shared signal, so the scalar is
  `rewards[0]`, never a 5x sum), returns `info={"episode_limit": ...}` (True
  only at the horizon end, for critic bootstrapping), and adds `close()`,
  `render()`, `save_replay()` (raises), `get_stats()` plus a `seed()` setter
  that applies on the next reset (found + fixed: bare `reset()` was ignoring a
  `seed()`-set value instead of applying it once). All additive; defaults
  preserve foundation-v1 behavior. `self.seed` attr renamed `self._seed`.
- Verified 16/16 `MultiAgentEnv` ABC methods present (duck-typed, checked
  against the pinned tree) and `get_env_info()` matches the base shape.
- Train smoke (`blue_train_smoke.py`, train venv, seed 7629, 30 steps, live
  Red): 29 ticks, return -14.0, one finite masked-REINFORCE update
  (loss -0.1556), checkpoint to temp reloaded with mask-legal actions over a
  fresh rollout. Smoke plumbing only, not a trained policy.
- Still open: EPyMARL install (sacred/torchvision stack, Windows risk) and the
  first real MAPPO rollout-plus-update inside their runner.
2. Ask Environment to confirm the per-agent host bounds of 17 and 51 before
   they write any config, and get Evaluation's agreement on the `VERIFY`
   resolution rule using Blue-visible evidence only.
3. Whole-agent primary-session loss: new evidence weakens this. A 200-step
   forced-Sleep breakdown (seed 7629, native Red) found 676/676 forced ticks
   were pending-lockout with zero session losses, so session loss is at most
   rare under these conditions — keep the Environment question open but stop
   treating it as a likely blocker.
4. Get the three stacked PRs reviewed and merged branch-by-branch
   (`blue/baseline-policies`, then `blue/epymarl-conformance` with its
   contract proposal, then this docs handoff). Extend the seed suite beyond
   the 3-seed snapshot below (≥30-eval-seed suite per the Blue plan) before
   any RL comparison.
5. BLUE-03 remainder: install EPyMARL (sacred/torchvision stack, Windows risk)
   into `.venv-train` and run the first real MAPPO rollout-plus-update inside
   their runner, on top of the conformance already landed. No long run before
   that smoke passes.

## BLUE-02 recomputed numbers (this session, fixed wrapper)

Seed 7629, `CC4MARLEnv(steps=400)`, counts are privileged hosts-with-Red-session
(total / root) via `env.env.get_true_state(env.env.INFO_DICT['True']).data`:

| Policy | @100 | @200 | @300 | final | return |
|---|---|---|---|---|---|
| Sleep | 44 / 26 (0.0) | **64 / 54 (-60)** | 69 / 58 (-564) | 71 / 59 | -1821 |
| Masked-random (policy seed 0) | 37 / 22 (-55) | **33 / 25 (-102)** | 38 / 23 (-155) | 36 / 17 | -205 |
| Round-robin heuristic | 26 / 11 (-8) | **38 / 11 (-65)** | 46 / 8 (-74) | 50 / 9 | -85 |

Historical broken-wrapper targets (Sleep 60/43, random 48/35) were produced
before the reset/host-coverage fixes and must not be compared against these.
Masked-random ran under one policy seed only. Correction found while writing
the evaluator: the privileged path on `CC4MARLEnv` is `env.env`, not
`env.environment_controller`; `docs/current-state.md` trap 3 now says so and
`count_compromised()` is the reference.

## foundation-v2 per-agent bounds (this session, on `blue`)

`CC4MARLEnv(per_agent_bounds=True)`: caps `[17, 17, 17, 17, 51]` derived from
the scenario's own subnet counts, giving actions `[53, 53, 53, 53, 155]`,
obs `[170, 170, 170, 170, 510]`, critic state 1190. Host order and indices
are untouched, so masked-random trajectories are identical across modes
(tested). Out-of-agent-range indices coerce to Sleep instead of raising;
`get_env_info()` gains `*_per_agent` keys plus version. Default mode is
byte-identical v1 behavior and stock EPyMARL still requires it (one shared
head cannot span 53- and 155-wide agents). `CC4BlueWrapper` reports its own
agent's widths; `run_episode`/`evaluate_policies` take env kwargs;
`WRAPPER_VERSION` is now `foundation-v2`. Proposal step 1 of 3 — Environment
and Evaluation have not reviewed; no consumer migrated yet.

## Multi-seed suite (this session, `evaluate_policies`, seeds 7629/7630/7640)

Same setup as above; masked-random policy seed fixed at 0, fresh policy per
episode. @200 columns are total / root / return; final column adds full return:

| Policy | 7629 @200 | 7630 @200 | 7640 @200 | finals (total/root/return) |
|---|---|---|---|---|
| Sleep | 64 / 54 / -60 | 55 / 49 / -242 | 58 / 52 / -553 | 71/59/-1821, 64/63/-1537, 63/59/-4138 |
| Masked-random | 33 / 25 / -102 | 35 / 19 / -126 | 26 / 15 / -131 | 36/17/-205, 20/13/-231, 28/15/-233 |
| Round-robin | 38 / 11 / -65 | 25 / 13 / -65 | 30 / 9 / -99 | 50/9/-85, 32/11/-105, 36/10/-123 |

Paired reading: round-robin halves root compromise vs masked-random on every
seed (25→11, 19→13, 15→9) with equal-or-better return at @200 and at final.
Sleep collapses late (returns in the thousands negative). Still only 3 seeds —
the ≥30-seed held-out suite from the Blue plan is Evaluation's build, not this.

## First real MAPPO training (2026-09-30, `blue/mappo-training`, base `377ab29`)

PR #1 (`blue` → `main`) is merged. EPyMARL `cbc38c09` is vendored at
`third_party/epymarl/` (gitignored via new `third_party/` line; LICENSE +
NOTICE + PIN.txt retained, src unmodified) and linked into `.venv-train` by
`.venv-train/Lib/site-packages/cyberally_epymarl.pth`. `smaclite` exists only
as from-source GitHub (not PyPI), so the SMAC-only dead import is stubbed in
our glue with a loud error on real use. No sacred/torchvision/pettingzoo in
the training path — driver calls EPyMARL's `run_sequential` directly with
their EpisodeRunner/buffer/BasicMAC/PPOLearner and a plain stdlib logger.

- `blue_train_mappo.py`: config mirrors their mappo.yaml (episode runner,
  batch 1, common reward, RNN-64 actor + central-V critic, shapes from
  `get_env_info()`), torch threads capped at 2, CLI for steps/t_max/seed,
  per-run manifest.json + stats.json under gitignored `results/`.
- Smoke (2×50 steps) then short run (8×100 steps, seed 7, ~76 s): finite
  pg/critic losses, nonzero grad norms, critic loss 2.94→2.53, checkpoints
  saved every run. Torch 2.14 emits upstream deprecation warnings (non-tuple
  indexing in their buffer) — noise, behavior unchanged; do not patch src/.
- `blue_eval_mappo.py` loads `agent.th` greedily through `evaluate_policies`
  (400 steps, seeds 7629/7630/7640): the 8-episode checkpoint scores like
  Sleep (returns -1651…-4139, roots 41–52 @200) vs round-robin (-85…-123,
  roots 9–13) and masked-random (-190…-276). **Loop proven, not a defender.**
  Masked-random beating Sleep 10× on return says the reward is dense enough
  to learn from — the gap is training volume, not signal.
- Caveats: first reset fixed (7629), later bare resets CybORG-random and
  unrecorded — seed cycling needed before any serious run. Seed 7640 is much
  harsher than 7629/7630 (Sleep -4138 vs ~-1600): train multi-seed. One
  unexplained full-Windows freeze hit the very first attempt; two full runs
  since completed cleanly — cause undetermined, reruns are cheap, watch it.

## Fresh-machine (WSL) rebuild — snapshot 2026-09-30

Provenance: package lists below are `uv pip freeze` snapshots of the working
Windows venvs, inlined here because Environment's canonical
`environment/requirements-*.txt` drafts are uncommitted and do not transfer.
Canonical pins remain Environment's call; this snapshot only unblocks a fresh
clone. EPyMARL pin `cbc38c09` is also recorded in
`docs/coordination/blue-epymarl-contract.md` (on main).

```bash
git clone git@github.com:sourav-s-b/cyberally.git && cd cyberally
git checkout blue/mappo-training
uv venv --python 3.12 .venv            # 3.10 may work here; 3.12 is proven
uv venv --python 3.12 .venv-train
uv pip install --python .venv-train/bin/python \
  --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python <sim pins below>
uv pip install --python .venv-train/bin/python <train pins below>
git clone https://github.com/uoe-agents/epymarl.git /tmp/epymarl
git -C /tmp/epymarl checkout cbc38c09588064eab978501d0f12c2cf58fa7fc2
mkdir -p third_party/epymarl
cp -r /tmp/epymarl/src third_party/epymarl/src
cp /tmp/epymarl/LICENSE /tmp/epymarl/NOTICE third_party/epymarl/
echo "$PWD/third_party/epymarl/src" \
  > .venv-train/lib/python3.12/site-packages/cyberally_epymarl.pth
cd cage-challenge-4
../.venv/bin/python -m pytest -q tests_blue                     # expect 41+1
../.venv-train/bin/python -m pytest -q tests_blue/test_epymarl_conformance.py \
  tests_blue/test_action_space_v2.py                            # expect 13
```

Sim pins (`.venv`): cloudpickle==3.1.2 colorama==0.4.6
farama-notifications==0.0.6 gym==0.26.2 gym-notices==0.1.0
gymnasium==0.28.1 iniconfig==2.3.0 jax-jumpy==1.0.0 networkx==3.2.1
numpy==1.26.4 packaging==26.3 pluggy==1.6.0 prettytable==3.9.0 pygame==2.5.2
pytest==8.0.0 pytest-mock==3.12.0 pyyaml==6.0.1 typing-extensions==4.16.0
wcwidth==0.9.1. Train pins: same list plus filelock==3.32.3 fsspec==2026.7.0
jinja2==3.1.6 markupsafe==3.0.3 mpmath==1.3.0 setuptools==78.1.0 sympy==1.14.0
and torch==2.14.1+cpu (CUDA build optional later: WSL2 sees the RTX 3050).

Notes: the `smaclite` stub lives in committed `blue_train_mappo.py`, nothing
to install. Torch 2.14 prints upstream non-tuple-indexing deprecation
warnings from EPyMARL's buffer — noise, do not patch `third_party/`. The one
unexplained Windows freeze has no Linux relevance until observed there.

## Seed cycling + Linux rebuild (2026-09-30, `blue/mappo-training`, uncommitted)

Fresh Linux checkout (no venvs) rebuilt from this file's recipe with
uv 0.12.15 + CPython 3.12.14: `.venv/` sim pins, `.venv-train/` train pins +
`torch==2.14.1+cpu`, EPyMARL `cbc38c09` vendored at `third_party/epymarl/`
(+ `.pth` link). Suites: `.venv` 41 passed + 1 skipped; train-venv
conformance + action-space-v2 13 passed; `.venv-train` full 42 passed (the
torch-only skip runs there). Upstream torch deprecation warnings only.

Seed cycling landed (the "bare resets are CybORG-random" follow-up):

- `CC4MARLEnv(..., seed_cycle=None)`: per bare `reset()` consumes the next
  entry (wraps), explicit `reset(seed=)`/`seed()` wins once without advancing
  the pointer, every applied seed appended to `env.reset_seeds`. Default
  `None` preserves v1/v2 behavior (ctor seed once, then RNG continuation —
  confirmed `CybORG/env.py:218` keeps `np_random` when `seed=None`).
- `CC4BlueWrapper` passes `seed_cycle` through, exposes `reset_seeds`.
- `tests_blue/test_seed_cycle.py`: 6 tests (order/wrap, explicit override,
  setter precedence, validation, default unchanged, cross-env reproducibility).
  Full sim suite now 47 passed + 1 skipped.
- `blue_train_mappo.py`: `build_config(..., train_seeds=(7629,7630,7640))`
  (CLI `--train-seeds`), factory stashes the runner-built env, manifest gains
  `seed_cycle` + chronological `reset_seeds` (+ train/test interleave note)
  and `n_episodes`.
- Verified end-to-end: 2x50 smoke (4 resets `[7629,7630,7640,7629]` — 3 train
  + 1 greedy test; the test episode also consumes a slot, `while t_env <=
  t_max` runs a 3rd train episode at t_env=98) and 8x100 short run (~3.5 min,
  finite pg/critic losses, return_mean -46.9). Checkpoint eval on
  7629/7630/7640 replicates the Windows finding: ckpt ~ Sleep
  (-1651...-4139, roots 41-52 @200) vs round-robin (-85...-123, roots 9-13)
  vs masked-random(seed 11) (-190...-276). Loop proven multi-seed; policy
  still not a defender — needs volume.

Changed, uncommitted, unpushed: `cc4_epymarl_wrapper.py`,
`blue_train_mappo.py`, new `tests_blue/test_seed_cycle.py`.
(`results/` checkpoints gitignored.) Next: longer multi-seed MAPPO volume
until the policy beats round-robin; then update `blue.md` + push.

## 12k-step multi-seed run (2026-09-30, `blue/mappo-training`, `cc9a5c2`)

`blue_train_mappo.py --steps 400 --t-max 12000 --seed 7` (~31 episodes,
t_env 12369, ~15 min on Linux CPU). Manifest `reset_seeds` cycles cleanly
through `[7629, 7630, 7640]` x10+ (train + greedy test interleaved);
periodic checkpoints (399 ... 12369) all saved. Run dir
`results/mappo_cc4_seed7_20260930T163901Z` (gitignored).

Eval (400 steps, seeds 7629/7630/7640; baselines identical to Windows table):

| Policy | 7629 ret / root@200 | 7630 ret / root@200 | 7640 ret / root@200 |
|---|---|---|---|
| mappo final (12369) | -407 / 38 | -2536 / 54 | -2824 / 49 |
| mappo mid (7581) | -1821 / 54 (= Sleep) | -1857 / 53 | -3198 / 55 |
| round-robin | -85 / 11 | -105 / 13 | -123 / 9 |
| masked-random (seed 11) | -239 / 17 | -190 / 29 | -276 / 21 |
| Sleep | -1821 / 54 | -1537 / 49 | -4138 / 52 |

Training curve unstable: train return oscillates (-95...-2708), critic loss
3.8 -> 61.8, final episodes collapse. Mid checkpoint is pure-Sleep-like;
final improves 7629 only (likely seed memorization) and is worse than Sleep
on 7630. Verdict: volume alone of this setup will not beat round-robin —
the actor lacks the belief/age inputs the heuristic uses (see BLUE-04
inventory below). Next: BLUE-04 explicit temporal features first, plus
training stabilization (lower lr, real `test_interval` for validation
curve) before the next long run. Do not launch a longer same-config run.

## Phase A verdict: training stabilized at lr=5e-5 (2026-09-30, PASS)

Per the lr-only plan (strict feature freeze): probe at 5e-5 showed a flat
critic band (3.9->5.8 over 6 episodes), so the 12k confirmation ran at
`--lr 0.00005` (31 episodes, t_env 12369, ~15 min; run dir
`results/mappo_cc4_seed7_20260930T172801Z`, gitignored; driver `--lr` knob
committed as `e3e8859`).

- Critic loss: 3.9 -> 1.5, bounded throughout; one mid-run wobble (31.3 at
  t_env 8778) self-corrected back to ~2 by t_env 10374. Baseline at 3e-4
  exploded 3.8 -> 61.8 with terminal collapse. Blowup signature gone.
- Train return: first-3 mean -208, last-3 mean -198. No collapse — gate
  passes (no learning either, which is Phase B's problem, not this gate's).
- Final checkpoint eval: -1956 / -1538 / -1937 (roots 49/49/53 @200) —
  pure Sleep-level. Plumbing fixed, policy parked at do-nothing, exactly
  the expected Phase A outcome. Features are now the binding constraint.
- Next: Phase B (BLUE-04 temporal/belief inputs, wider train seeds,
  Evaluation-designated held-out suite). No same-config volume needed;
  no sweep expansion needed unless BLUE-04 reintroduces instability.

## BLUE-04 signal inventory (read-only, 2026-09-30)

Actor's 10 host features are snapshot counts only
(`blue_obs_features.py:35`); none of the already-tracked Blue-visible
temporal state reaches the policy: `tracker.state` (5-way),
`last_analysis`/`last_remediation` ages, `empty_strikes`, `last_result`,
per-field `observed_at` freshness, pending flag, normalized tick as
mission-phase proxy (134/133/133 is a measured scenario constant).
Proposal: ~+10 features/host, all Blue-visible belief (never privileged
truth), feature-version bump, ablated ages -> belief -> mission context.
Caution: existing `has_root_session` risks the plan's warned misreading
(Blue root session != attacker root); consider ablating it in BLUE-04.

## BLUE-04 implementation (2026-10-01, `blue/mappo-training`, committed)

Merged `origin/main` first (spec-safe). Implemented the flagged bundle per
the agreed decisions (bundle behind flags, ages capped at horizon,
`has_root_session` ablation):

- `blue_obs_features.py`: `host_to_temporal()` pure builder (ages 2,
  belief one-hot 5, freshness 2 incl. pending-busy, mission tick 1;
  sentinel 1.0 = never-observed, distinct from fresh 0.0) + `temporal_len`
  + `ROOT_SESSION_INDEX`. `host_to_vector` untouched (10-wide).
- `cc4_epymarl_wrapper.py`: `temporal_features=()` default (v2-identical
  observations) + `include_root_session=True`; dims from flags;
  `WRAPPER_VERSION` -> `foundation-v3`; env_info gains temporal keys;
  facade passthrough. Full bundle: host 20-wide, obs 1020, critic 5100.
- Driver defaults to the full bundle (`--temporal-groups`,
  `--drop-root-session` CLI); eval derives geometry from env_info
  (`policy_dims` helper) with matching rollout-env flags, and EPyMARL/torch
  imports are now lazy so the module imports in the sim venv.
- `tests_blue/test_temporal_features.py`: 11 tests (v2-identity default,
  bundle/per-agent/drop dims, sentinel layout, live Analyse age decay,
  belief wiring, root-index-only removal, masked-random trace invariance
  on/off, geometry helper). Suites: 58+1 (sim), 59 (train).
- Smoke (train venv, 2x50, lr=5e-5, full bundle): run completes, manifest
  records flags + cycled seeds, obs/state 1020/5100 flow automatically.
- Next: ablation runs at frozen lr=5e-5 — ages-only vs +belief vs +mission
  vs drop-root, bar = beat masked-random everywhere, then approach
  round-robin. Old (510-dim) checkpoints fail loudly on load, as designed.

## BLUE-04 ablation 1/4 verdict: ages-only insufficient (2026-10-01)

12k run, `--temporal-groups ages` (host 12-wide, obs 612), lr=5e-5 frozen,
run dir `results/mappo_cc4_seed7_20261001T043619Z` (gitignored):

- Stability: critic 5.1 -> 22.7 (max 26.1) — bounded, no blowup, but
  plateaus an order above the no-temporal run's 1.5. Watch item: wider obs
  with hidden_dim still 64 may be straining the critic.
- Returns flat (first-3 -226, last-3 -280): no collapse, no learning.
- Final eval: -1369 / -2309 / -2055 (roots 38/55/50 @200) vs
  masked-random -239/-190/-276 and round-robin -85/-105/-123.
  Better than Sleep on two seeds, nowhere near either bar.
- Verdict: staleness awareness alone is not the gap. Proceed to ablation
  2/4 (+belief) per plan — the belief one-hot is the round-robin
  notebook's core, untested until now.
- Eval tooling bugs found and fixed while scoring (both failed loudly,
  neither corrupted results): `policy_dims` double-added the agent-id
  one-hot at net construction, and the lazy-torch refactor left
  `reset()`/`select()` without the module ref. Regression test added
  (`test_greedy_policy_loads_matching_checkpoint_and_selects`,
   train-venv-only). Suites now 58+2 (sim) / 60 (train).

## BLUE-04 ablation 2/4 verdict: +belief worse than Sleep (2026-10-01)

12k run, `--temporal-groups ages belief` (host 17-wide), lr=5e-5 frozen,
run dir `results/mappo_cc4_seed7_20261001T045747Z` (gitignored):

- Stability: critic 5.1 -> 14.0 (max 18.2) — bounded, calmer than
  ages-only's 26-plateau. Returns flat (-242 -> -276). No collapse.
- Final eval: -2551 / -2786 / -2412 (roots 42-50 @200) — worse than Sleep
  on 7629/7630, better only on 7640. Belief inputs made behavior actively
  harmful, not merely useless.
- Autopsy (action histograms, native Red, seeds 7629/7630) overturns the
  Sleep-collapse hypothesis for both temporal checkpoints: ages-only acts
  41-43% of ticks (Analyse 23-29%, Remove 14-18%), +belief 35-44%
  (Analyse 21-36%, Remove 5-11%, Restore 2-3%). Exploration is healthy;
  actions are misdirected — remediation without skill, likely mistimed
  Restore disruption and unverified Removes.
- Revised diagnosis: not collapse (entropy fine) but unshaped behavior —
  the scan->confirm->remediate->verify chain never forms. Next diagnostics:
  scan precision (fraction of Analyses targeting compromised hosts,
  privileged eval-only) to split sensing vs remediation failure; then
  curriculum (phase-dense slices) and/or BC warm-start from round-robin
  before any more flat runs. Flat 12k volume is retired as a strategy.

## Scan-precision split + evidence-mode scoring (2026-10-01)

Privileged eval-only analysis (`/tmp/scan_precision.py`, not committed):
fraction of each action type targeting actually-compromised hosts at
decision time, seeds 7629/7630:

| Policy | Analyse precision | Remove precision | Restore precision |
|---|---|---|---|
| round-robin | 21-29% (blind sweep) | 100% | 86-96% |
| ages-only ckpt | 21-55% | 60-72% | never used |
| ages+belief ckpt | 79-85% | 25-34% | 2-4% (wipes clean hosts) |

Reading: belief features solved sensing (85% vs heuristic's 29%) while
remediation stayed blind — round-robin wins entirely on its
CONFIRMED-gated remediation (100%/86-96%), which no checkpoint learned.
`blue_eval_mappo.py` gains `--mask-mode` (validity|evidence) for ablations.

Evidence-gated scoring of the ages+belief ckpt: -1821/-1963/-3196
(Sleep-level) — gating removed the vandalism but nothing useful replaced
it; the policy's edge came from unconstrained remediation and it never
learned correct remediation. Side finding: evidence mode also improves
masked-random (-239->-134 on 7629): the mask helps any policy, but the
trained net still can't beat a gated coin flip. Remediation skill is zero.

Pivot decision: retire flat full-episode runs. Next, in order: (1)
evidence-gated TRAINING (config-only 12k, gate = Remove precision >80%
+ beats masked-random); (2) park mission/drop-root ablations (sensing
refinements for a solved problem); (3) BC warm-start from round-robin
traces; (4) curriculum feasibility probe. Held-out seeds still await
Evaluation; Red pool (started on `red/strategy-adapter`) is the eventual
robustness track, not the current one.

## Evidence-gated TRAINING verdict (2026-10-01, Step 1)

`blue_train_mappo.py` gains `--mask-mode` (was hardcoded `validity`);
probe reuses `env_args` so the flag flows automatically. Ran 12k
(`results/mappo_cc4_seed7_20261001T115017Z`, ages+belief, lr 5e-5,
evidence masks in training): critic 5.9->1.4, healthiest curve yet.

Paired eval, validity mode: ckpt -701/-1084/-3163 vs ungated
-2551/-2786/-2412 and Sleep -1821/-1537/-4138 — beats Sleep everywhere,
3.6x/2.6x better on 7629/7630. Evidence-mode scoring: -2094/-1969/-2532,
no better than the ungated ckpt under the same mask.

Precision autopsy (validity scoring): Analyse 65-74% (was 79-85%),
Remove 36-51% (was 25-34%), Restore ~0-8% (vandalism cured, Sleep 55-58%).

Gate FAILS both criteria: Remove precision 36-51% (< 80%), returns far
from masked-random (-134/-155/-138). Reading: the constraint taught
restraint and some targeting, but not skill — the failure is now confirmed
deeper than exploration. Next: BC warm-start from round-robin traces
(`run_episode` already logs action traces; need BC loss glue + PPO
fine-tune), per plan Step 3.

## BC warm-start arc (2026-10-01, Step 3)

New: `blue_collect_bc.py` (10 round-robin teacher eps, ages+belief,
~20k samples, teacher 55% Sleep), `blue_bc_pretrain.py` (GRU full-episode
CE -> `results/models/bc_rr_<stamp>/0/` resume quad incl. fresh critic +
Adam states), `blue_train_mappo.py --init-ckpt` (EPyMARL checkpoint_path
resume; needs full quad — critic.th + both opts, first attempt crashed
without them), `tests_blue/test_bc_warmstart.py`.

1. Unweighted BC -> Sleep-mode collapse (acc 54.65% = majority). Cause:
   [EDIT 2026-10-01: "hidden RR cursor unobservable" is FALSE — cursor is
   recoverable from obs (proposal 12). Cause is class imbalance + the flat
   head's argmax bottleneck.] Fix: inverse-sqrt class
   weights + zero loss on busy ticks (mask sum<=1).
2. Weighted BC: nonsleep-acc 0.3%->12% (exact-id ceiling is the hidden
   cursor). Zero-shot semantics transfer: Analyse 565-781, Restore
   86-174 at 36-37% compromised-precision (vs any PPO ckpt ~2-3%).
3. BC zero-shot scores -256/-379/-211 — best learned policy of the
   project, beats Sleep everywhere and masked-random on 7640.
4. PPO fine-tune 12k from BC (`mappo_cc4_seed7_20261001T131137Z`):
   catastrophic unlearning — 9975 scores -1960/-2683/-2522, final 12369
   -1762/-2060/-2522. Fresh critic + noisy early advantages wipe the init
   before the value head learns; never recovers.

Standing result: imitation beats all RL here (-211..-379 vs PPO best
-701); PPO as currently configured cannot preserve a good init, let alone
find one. Next candidates: low-lr preserve-fine-tune (config-only),
critic-warmup-then-joint (needs learner support), or accept BC + report.

## CORRECTION + genuine low-lr fine-tune (2026-10-01)

The two "fine-tune" runs above never tested their stated lrs. EPyMARL
`load_models` (`ppo_learner.py:261`) restores optimiser state wholesale
INCLUDING lr (`Adam.state_dict` param_groups), so both runs trained at the
BC quad's stamped lr=1e-3 — 20-100x the intended 5e-5/1e-5. Verified:
`agent_opt.th` param_groups lr 0.001; critic_loss curves byte-identical
across the two "different-lr" runs. From-scratch runs unaffected (fresh
opts). Fix: `blue_bc_pretrain.py --opt-lr` stamps fresh optimiser states
at the intended PPO lr (default 5e-5); regression test
`test_resume_inherits_checkpoint_opt_lr` pins the mechanism.

Genuine 1e-5 fine-tune from a 1e-5-stamped quad
(`mappo_cc4_seed7_20261001T141327Z`): training returns held -150..-190
throughout (never collapsed); final scores -234/-460/-486 vs BC init
-256/-379/-211. Init PRESERVED, no destruction — but also no gain over
the teacher level in 12k steps. Revised ladder: teacher -85 >
masked-random -134 > BC/fine-tuned -211..-486 > PPO-from-scratch -701 >
Sleep. Next optional: warm-critic continuation (resume the 1e-5 ckpt at
5e-5 now the value head is trained — needs another opt-lr-stamped quad).

## Combined 1+2+3 build: teacher v2 + shaped rewards (2026-10-01)

Teacher v2 `SuspicionSweepBaseline` (same remediation core, suspicion-
ordered coverage + cooldown): ties round-robin exactly (-85/-105/-123) on
all three seeds — no gain, so v1 remains the teacher; v2 kept as a future
diversity option, not a claim.

Shaping (path 1) in wrapper: `SHAPING_DEFAULTS` {clear +3, confirm +1,
vandalism -3} + pure rule `shaping_event_bonus()`; `shaping=` kwarg on
CC4MARLEnv/CC4BlueWrapper, `train --shaping`, recorded in get_env_info +
manifest. Reward-channel privileged scan (true state) is legal per
contracts (only OBSERVATIONS are Blue-restricted); failed clears
score 0 by design (correct escalation, not error). Eval stays native.
Tests: `tests_blue/test_shaping.py` (4, incl. zero-failed-clear rule).

Result A — shaping @5e-5 (from BC quad stamped 5e-5,
`mappo_cc4_seed7_20261001T145833Z`): shaped training return -435 -> -68
(bonuses farmed) but NATIVE eval -1013/-736/-1479, worse than the BC init
(-256/-379/-211) and worse than unshaped 1e-5 (-234/-460/-486). Verdict:
5e-5 destroys the init regardless of reward; rising shaped return was
bonus farming, not skill.

Result B — shaping @1e-5 (`mappo_cc4_seed7_20261001T152955Z`), shaping the
ONLY variable vs the unshaped 1e-5 run: NATIVE -723/-337/-597 (mean -552)
vs unshaped -234/-460/-486 (mean -393). Shaping also degrades.

## Combined verdict: PPO fine-tuning is net-destructive here (2026-10-01)
**[RETRACTED 2026-10-01: the 8-seed eval (±313 band) showed these 3-seed
deltas are inside seed noise. Only lr=1e-3 divergence and Sleep-level
collapse stand. Table preserved for the record.]**

Four independent fine-tunes, all starting from the SAME BC init, all
scored on native returns:

| Run | lr | shaped | 7629 | 7630 | 7640 | mean |
|---|---|---|---|---|---|---|
| BC init (no PPO) | - | - | -256 | -379 | **-211** | **-282** |
| fine-tune | 1e-5 | no | **-234** | -460 | -486 | -393 |
| fine-tune | 1e-5 | yes | -723 | -337 | -597 | -552 |
| fine-tune | 5e-5 | yes | -1013 | -736 | -1479 | -1076 |
| (earlier, lr actually 1e-3) | 1e-3 | no | -1960 | -2683 | -2522 | -2388 |

Monotone in lr, and shaping hurts at BOTH lrs. Every PPO update moves the
policy AWAY from the BC optimum; the optimum is the init itself. The
destructive force is structural (sparse delayed credit + fresh-critic
advantage noise), not a tuning artifact — 4/4 fine-tunes degrade.

Standing deliverable: BC-distilled policy (-211..-379), 3x better than
PPO-from-scratch and beating Sleep on all seeds. Beating the teacher
(-85) requires the neuro-symbolic route (path 2): hard-code
CONFIRMED-gated remediation + verify + escalation as a guaranteed floor,
learn only host-prioritisation/timing on top. PPO must not touch the
weights (or may only be used to generate BC data via the shaped env).

## Vendored-learner patch must be reapplied on a fresh clone (2026-10-01)

`third_party/` is gitignored, so the critic-only warmup change to
`src/learners/ppo_learner.py` is NOT in git. It is recorded as
`environment/patches/ppo-warmup.patch` (+ `.README.md`), verified to apply
cleanly against pristine EPyMARL cbc38c09. A fresh clone that skips this
step will accept `--warmup-steps` and silently do nothing. Add it to the
rebuild checklist below.

## CRITICAL: the 3-seed eval cannot resolve these deltas (2026-10-01)

The table above is a five-row comparison whose every adjacent pair is
smaller than the measurement noise. Re-running the SAME BC init over 8
seeds:

| seed | 7629 | 7630 | 7640 | 7701 | 7702 | 7703 | 7704 | 7705 |
|---|---|---|---|---|---|---|---|---|
| BC init | -256 | -379 | -211 | -323 | -134 | -324 | **-1023** | -497 |

mean **-393.4**, std **276.9**. The 3-seed subset [-256,-379,-211] reads
-282; the 8-seed mean is -393. So:

- Seed 7704 alone scores -1023, worse than the lr=1e-3 runaway.
- 95% CI on a 3-seed mean is about **+/-313** — wider than the entire
  "BC init vs low-lr fine-tune" gap (-282 vs -393) and wider than the
  teacher gap we have been chasing.
- Therefore the "4/4 fine-tunes degrade" conclusion above is **not
  established**. It is consistent with the data but the effect is inside
  the noise band. Only the lr=1e-3 collapse is clearly outside it.

Correction to the previous section: the ladder and the "structurally
destructive" claim are overstated. What is actually measured is that no
fine-tune has been shown to *exceed* its init beyond noise, and that
Sleep-level and lr=1e-3 divergence are real.

Consequence for method: any future A/B needs >=8 seeds and must report
mean +/- std, not a 3-seed mean. Cheap seeds (7629/7630/7640) are fine for
regression tests and training-seed cycling, not for ranking policies.

## Warmup attempt (WSRL-style) — implemented, measured, no help (2026-10-01)

The literature review (`docs/research/blue-sparse-reward-literature.md`)
identifies value divergence at the onset of on-policy fine-tuning as the
mechanism (WSRL, ICLR 2025). Implemented the published fix: a critic-only
warmup that freezes the actor for the first `warmup_steps` while fitting the
critic to on-policy data.

- `blue_train_mappo.py --warmup-steps N` / `--no-warmup-critic-only`
- learner freeze in `third_party/epymarl/src/learners/ppo_learner.py`
  (`_warmup_active`, guarded by `getattr` so upstream configs still load)
- `tests_blue/test_ppo_warmup.py`: 5 tests, incl. actor bit-identical during
  warmup while the critic still moves, and the opt-out ablation arm.

Run `mappo_cc4_seed7_20261001T162853Z`, lr=1e-5, warmup=4000, ages+belief:

| run | 7629 | 7630 | 7640 | 3-seed mean |
|---|---|---|---|---|
| BC init | -256 | -379 | -211 | -282 |
| no warmup | -234 | -460 | -486 | -393 |
| warmup 4000 | -315 | -406 | -643 | **-455** |

No improvement. Two diagnostics explain why it could not have worked here:

1. **Parameter drift is nearly identical** between the arms (relative L2
   0.0047 warmup vs 0.0048 no-warmup). Freezing the actor early did not
   reduce total movement, so this was never the binding constraint.
2. **Behavioural KL(pi_bc || pi_finetuned) is ~0.001 nats** measured on
   4000 teacher-visited states. The fine-tuned policies are almost
   *identical* to the init. Tiny KL, ~170-point return gap => the gap is
   mostly seed noise, per the section above, not policy drift.

The freeze is correct, well-tested and off by default, so keep it as a tool,
but the experiment does not support it and it is not the fix.

## Corrected picture and the real blocker

With KL ~0.001 nats the policies barely differ, so "PPO destroys the BC
policy" was the wrong diagnosis. The actual gap is capability: BC is at
~-393 (8 seeds) and round-robin is -85/-105/-123, and **no amount of
fine-tuning closes that**, because the sweep cursor round-robin uses is not
in the observation. BC cannot learn an ordering the features do not contain.

## CORRECTION: the sweep cursor IS in the observation (2026-10-01)

The two sections above blame a *representation gap*: "round-robin's sweep
cursor is not in the observation, so no fine-tune can recover it". **That is
false, and it is checkable in one experiment.** I tested it.

Implemented `StalestFirstBaseline`: the teacher's exact remediation core
(CONFIRMED -> Remove, re-detected -> Restore, VERIFY -> Analyse) but with
the cursor replaced by the observation-derived rule "Analyse the legal host
with the largest time-since-last-analysis, never-analysed first". That
quantity is literally the `ages` feature, `min(1, (tick - last_analysis) /
cap)` with 1.0 for never-analysed, plus `tick` from `mission`.

| policy | 7629 | 7630 | 7640 | 7701 | 7702 | 7703 | 7704 | 7705 | mean | std |
|---|---|---|---|---|---|---|---|---|---|---|
| round_robin (cursor) | -85 | -105 | -123 | -85 | -135 | -64 | -53 | -98 | -93.5 | 27.8 |
| stalest_first (from obs) | -85 | -105 | -123 | -85 | -135 | -64 | -53 | -98 | -93.5 | 27.8 |

Not just equal returns: **the action traces are byte-identical** (1995
actions per episode, 0 mismatches, verified on 7629/7640/7704). The cursor
carries no information the observation lacks. The teacher's advantage is
fully expressible in Blue-visible features.

So the blocker is not the representation. Re-reading the geometry makes the
real obstacle concrete:

- Observation is a FLAT, POSITIONAL, fixed-slot tensor: 51 host slots x 17
  features = 867 dims (+5 one-hot agent id = 872, matching `fc1: [64, 872]`).
- `17 = 10` base `+ 2` ages `+ 5` belief one-hots.
- Action space is `155 = 2 + 3 x 51`: one index per (host, action) pair.

Choosing a host is therefore an **argmax over 51 slots**, emitted as a single
index into a 155-way head. The information is present, but a policy that must
implement a cross-slot comparison by routing it through a shared MLP + GRU
bottleneck is the wrong shape for it: the comparison is global, the encoder
is local. BC reaches only ~12% non-sleep exact-action accuracy, which is what
failing to express a global argmax looks like.

Revised next step: change the *architecture*, not the inputs. Give the actor
a per-host-slot scoring head whose outputs are combined across slots (masked
softmax/argmax over the 51 slots, then expanded into the 155-way index), so
"which host" is computed by the architecture instead of being learned inside
a dense layer. Keep flat 867-dim obs; keep the fixed CONFIRMED/VERIFY
skeleton as a hard floor. This is a smaller and more honest change than
re-designing the feature set, and it is testable against the -93.5 teacher
number on >=8 seeds.

## Architecture review (2026-10-02)

Deep literature review complete; decision doc:
`docs/research/blue-architecture-review.md` (new, committed).

- Official CAGE-4 analysis (Kiely et al., AAAI 2025, PDF extracted locally):
  top-3 teams all sweep-and-remediate heuristics (UC -113 ± 35, lancer
  -118 ± 40, punch -142 ± 44); best MARL was cybermonic's GNN at -193 ± 84.
  Eval is 100 x 500-step episodes; our -93.5 is over 400 steps, so compare
  per-step rates only (-0.234 vs -0.226/step), never raw totals.
- Winning designs map directly onto our hybrid: lancer's per-host priority
  (decay on touch, boost on Monitor) ~= `HybridBluePolicy(priority_fn)`;
  punch's file-density>0.9 host flag -> belongs in our belief features;
  UC's persistent malicious-event flags + present-host encoding (killed
  invalid actions) -> feature work.
- Four subagent reviews (parallel): TERLA (HGT + 5-action collapse + action
  waiting + shaped training reward); SR-DRL/GACD/CyberDreamcatcher
  (host-then-command factorization wins, OT/GAT-REINFORCE rejected);
  Set-Transformer/REFIL/factored-actions (Thm 1 formalizes our MLP-bottleneck
  diagnosis; REFIL mask pattern ports to EPyMARL); HPPO/H-MARL (learned
  gating ~= null result; expert-rule master already equals our fixed rules).
- Decision: (1) harden hybrid first (S); (2) host-then-command factorized
  actor + optional 1-layer entity attention (M); (3) phishing/stealthy/
  aggressive-style red variants as held-out suite. Parked/rejected: full
  GNN, learned PPO master, curiosity, shaped training rewards,
  factored-additive Q. Next concrete task: lancer-style priority + density
  flag + `HybridBluePolicy(None)` == round-robin parity proof, >=8 seeds.

## Hybrid parity proven (2026-10-02)

Proposal 01 step 1 done. `blue/blue_hybrid.py` (now tracked)
fixed so `priority_fn=None` runs a cursor round-robin identical to
`RoundRobinBaseline` (first draft's `cands[0]` would have stuck on one
host). New regression `tests_blue/test_hybrid_parity.py` passes. 8-seed
manifest (400 steps, native): identical returns AND byte-identical
1995-entry traces on all of 7629/7630/7640/7701-7705 (mean -93.5 both;
numbers in `docs/proposals/01-hybrid-priority.md`). Sim suite: 82 passed,
5 skipped. Next: lancer-style priority + density/persistent flags, same
seeds, then risk scorer.

## Parallel eval harness (2026-10-02)

Per approved plan: `blue/blue_policy_registry.py` (picklable
name -> constructor specs, incl. `mappo_ckpt` torch entry),
`blue_eval_parallel.py` (process pool over policy x seed cells; fork for
heuristics, spawn + train-venv requirement for torch),
`blue/blue_compare.py` (table, paired diffs, trace parity,
proposal-ready markdown). Manifests committed under
`docs/proposals/manifests/`. Correctness: `tests_blue/test_eval_parallel.py`
(pool == serial, cross-worker determinism, torch-spec fails loudly) passes.
Live proof: 8-seed parity re-run through the pool reproduces the serial
record exactly (16 cells, 66 s on 6 workers; manifest
`parity-pool-20261002.json`; compare reports +0.0, MATCH). Sim suite: 86
passed, 5 skipped. Subagent layer: one Task subagent per proposal owns its
eval end-to-end (run shard, analyze, update proposal file).

## Lancer v1 beats teacher (2026-10-02, needs replication)

`LancerPriority` in `blue_hybrid.py` + `hybrid_lancer` registry entry;
`tests_blue/test_hybrid_priority.py` (6 tests) passes. Pool
`lancer-v1-20261002`: hybrid_lancer -63.2 ± 26.0 vs round_robin
-93.5 ± 27.8, paired diff +30.2 (6/8 seeds; t ~= 2.6, p ~= 0.04
uncorrected, first variant — encouraging, not victory). Wins by
remediating less (fewer Restore disruptions); fails on 7704/7705 via
sticky-suspicion re-analysis loops + Restore storms. v2: decay suspicion
bonus with fruitless re-analyses (empty_strikes). Sim suite: 92 passed,
5 skipped. Numbers in `docs/proposals/01-hybrid-priority.md`, manifest
`docs/proposals/manifests/lancer-v1-20261002.json`.

## v2 + held-out: fixed constants exhausted (2026-10-02)

v2 (`fruitless_decay` 0.5 on the suspicion bonus; unit-tested incl. a
caught-and-fixed logic bug) regresses to -75.2 on the same 8 seeds —
still beats teacher (-93.5) but worse than v1 (-63.2). Held-out, 8 fresh
seeds 7801-7808: v1 collapses to -110.1 ± 130.4 (seed 7802: -414)
vs teacher -85.1 ± 46.1; v2 tracks teacher at -91.2 ± 48.5. v1's +30.2
was selection bias; v2 regularizes to parity. Verdict in proposal 01:
no improvement claim stands; next is the adaptive risk scorer, not more
constant-tuning. Manifests `lancer-v2-20261002.json`,
`lancer-heldout-20261002.json`. Sim suite: 94 passed, 5 skipped.

## Snapshot risk scorer killed (2026-10-02)

`blue_risk_data.py` (245k rows, fresh seeds 7901-7908) + `blue_train_risk.py`
(numpy logreg; AUC 0.67 undetected) + `RiskPriority` scorer + registry
`hybrid_risk` + 11 tests, all passing. Pool: hybrid_risk -196.6 / -190.8 vs
teacher -93.5 / -85.1 (worse 15/16 seeds). Cause confirmed: 803 analyses on
27 hosts vs 793 on 67 — pure proba fixates, no touch dynamics. AUC without
ordering dynamics is worthless. Path closed in proposal 01; best remains
lancer_v2 parity. Next: proposal 02 (factorized actor). Sim suite: 102
passed, 5 skipped.

## Factorized actor: head validated, fine-tune diverges (2026-10-02)

Proposal 02 built with zero vendor edits (combined-logit trick):
`blue_factorized_agent.py` + `--agent rnn_factorized` in train/BC drivers +
`GreedyCheckpointPolicy(agent_type=...)` + `mappo_ckpt_factorized` pool
entry (spawn path proven: 16 cells, 156 s). BC-distill 21.8% nonsleep-acc
vs flat 12.2% — architecture VALIDATED. MAPPO fine-tune from distill:
-296 -> -261 (ckpt 2793) -> -583 (7581) -> -1709.5 (12369, 8 seeds). Same
divergence disease as flat head, faster. In-training single-episode probe
(-75) exposed as seed-lottery noise. Also repaired a 6-char typo corruption
in vendored `rnn_agent.py` (`fc2(h)openco`, isolated, restored to upstream;
prior torch runs prove prior intactness); pool CLI now forwards env flags
to torch probe construction. Sim suite 102/6-skip (importorskip guard);
train subset 13 passed. Full record in proposal 02. Next: stabilized
fine-tuning (KL-to-teacher, schedules, behavior constraints) — not more
architecture.

## Review fix batch (2026-10-02)

Three-audit review (docs/code/git) + own verification. Findings fixed:
-02 mean -1770 -> -1709.5 (recomputed from manifest cells); v2now AUC
stale-manifest anomaly resolved (buggy-auc era file; regenerated 0.682 —
docs' "0.68 now" stands).
- Retraction banners: literature F1 header, 2 cursor lines, bc_pretrain
comment, session history (net-destructive verdict + cursor cause), 01 stale
lines; 01 status -> tested, verdict closed; README taxonomy extended.
- Safe code: HybridBluePolicy tick-regression auto-reset (+ test), _n
removed, hybrid_risk/RiskPriority killed-markers, --markdown no-op help,
BC denom guard, pool probe mask_mode forwarding, compare seed-set check,
FRAGILE index comment; new tests: spawn parity, ckpt-resume, stalest
determinism. Lancer behavior frozen (measured artifacts).
- claim_check rebuilt as registry `stalest_first`: pool stalest-20261002
byte-identical traces on all 8 seeds (stronger than the lost 3-seed
scratch); proposal 12 updated.
- professor-brief.md deleted (stale, untracked).

## KL-to-teacher slows collapse only; line closed (2026-10-02)

Frozen-demonstrator KL in the vendored learner (`teacher_kl` + teacher MAC,
`--kl-teacher-ckpt/--kl-teacher-coef`, recorded as
`environment/patches/ppo-kl-teacher.patch` + README, diff-generated and
byte-verified; applies after ppo-warmup.patch). Math unit-tested (3 tests;
caught a flipped expectation). KL run (coef 0.1, same config): KL stat
0.0003 -> 0.07, 8-seed means ckpt-5187 -940 (was -1072), final -1265 (was
-1709.5). Slower collapse, same destination; KL 0.07 nats with returns at
-1000s = razor-thin landscape, and the anchor caps at distilled -205
anyway. Closed absent a better distill. Sim 102/7-skip (torch tests skip);
train 16 passed. Full record in proposal 02.

## Generalization suite phase 1 (2026-10-02)

Wrapper `red_agent=` flag (discovery/finite/verbose/random/sleep; default
preserves all prior results) + pool `--red-agent` + `test_red_variants.py`
(3 tests). 5 reds x 3 policies x fresh seeds 8001-8008 (120 cells):
finite much harsher than discovery (-139 vs -59 teacher); verbose bit-
identical to finite (printing-only subclass — expected, good determinism
cross-check); random mild; sleep-red all zeros (flag sanity). lancer_v2 ≈
teacher on every red (±15, noise) — regression win does not transfer.
Proposal 15 + manifests `red-*-20261002.json`. Green rates/durations need
simulator hooks: coordination proposal `docs/coordination/blue-red-
variants.md` (draft, needs Environment review; Blue will not modify core
sim).

## Distill ladder: attention reaches teacher parity (2026-10-02)

Phase 2. Clean confusion (teacher-driven states): distilled errors are
26-32% wrong-host-Analyse, ~1% wrong-command, 0% omission/commission —
commands perfect, host selection broken. More demos: no gain (21.7% vs
21.8%). Aux host-CE (1.0): HURTS (-503 vs -307 same demos). 1-layer
TransformerEncoder over slot embeddings (`--attn-layers`, default 0 =
identical behavior; 101-indivisible-by-4 fixed by attending on 32-dim
emb only): distill 25.7%, pool -85.5 ± 31.1 regr / -93.9 ± 45.8 heldout
vs teacher -93.5/-85.1 — FIRST learned teacher parity, no RL, worst
heldout seed -147 (vs lancer -414, no-attn -1959). Cross-run trace hashes
identical. Cost ~500 s/8 cells. Full record proposal 02 Exp3, proposal 03
tested. Ladder gate PASSED; KL-PPO unlocked with stop-rules. Sim 108/7;
train 22 passed.

## Risk x recency gate failed (2026-10-02)

Phase 3. `RiskRecencyPriority` (decay/bonus/gate) + 3 registry entries;
unit-caught init-order trap fixed (overridden reset mid-construction).
Pool 5x8x2 (80 cells): decay -203/-105, bonus -186/-251, gate -96/-165
vs teacher -93.5/-85.1 and lancer_v2 -75.2/-91.2. Gate (beat lancer_v2
held-out) FAILED all three: decay adds noise not signal, bonus inherits
fixations, gate doesn't abstain safely. Lesson: 0.67-AUC snapshot signal
can't survive the coverage trade with or without dynamics; only supervised
ordering-learning (attention distill) reached parity. Proposal 01 CLOSED.
Sim 112/7. Manifests `riskx-20261002.json`, `riskx-heldout-20261002.json`.

## Second literature sweep: RL recovery (2026-10-02)

User asked for 200–500 recent papers across weaknesses, max subagents. Ran
10 parallel tracks (cyber-MARL, exploration, offline/IL, BC→RL fine-tune,
MARL credit, architectures, belief/world-models, robustness/UED, hierarchy/
shielding, eval+security-signals): ~300 entries, ~260 unique after cross-
track dedup. Deliverable `docs/research/blue-rl-recovery-literature.md`:
weakness-mapped top-15 bets, track catalogs, ordered P0–P9 program. Top
bets: IQL-discrete on lancer logs, AWAC/PEX/JSRL from attention ckpt,
HAPPO + history-critic audit, PLR⊥ red curriculum, E3B/NovelD + dynamic
PBRS, entity-RL/SR-DRL/GTrXL actor path, DVRL/VariBAD belief, rliable
reporting now. Caveat: search-existence checked, not read; verify DOI
before citing/implementing. Next: pick P0–P2 to convert into proposals.

## Recovery proposals 14/16/17/18 (2026-10-02)

Converted survey P1/P2/P4–P8 into four build proposals, each a response to
a measured failure: 14 offline stitching (IQL-discrete + RvS, do first —
routes on data-vs-algorithm ceiling); 16 collapse-proof fine-tune (D0
plasticity Dx → JSRL+AWAC → PEX, kickstarting-decay fallback); 17 critic
audit (Lyu, parallel) → conditional HAPPO + PBRS-proof densification +
E3B/NovelD as new-family exploration (distinguished from rejected 07/09);
18 entity-RL actor + DVRL/VariBAD belief + PLR⊥ now / ACCEL-PSRO later,
CONDITIONAL on 14–17 producing a surviving updater, with POMCP as the
no-training planning baseline and an explicit deferred list (diffusion,
GAIL, DreamerV3-full, program synthesis, Mamba) with trigger conditions.
README index updated. No code; awaiting build order.

## Proposal 14 rung 1: RvS ties teacher (2026-10-02)

Collector extended (--teacher/--mix + team rewards); 24 mixed eps
8101–8124 (lancer_v2/RR/random, returns -44…-304 bimodal).
`blue_rvs_pretrain.py` factorized+RTG (`rtg_dim` split, default path
unchanged): 22.6% nonsleep-acc. Eval via `rvs_ckpt` + `observe_step`
hook (no-op for heuristics). Target -50 → -112.6±87 (tail -313);
target -80 → regression -87.1±28.1 (parity), held-out -94.0±45.3 vs
RR -85.1±46.1 (paired -8.9, one -60 tail; cf lancer_v2 -6.1). RvS
TIES: conditioning works, stitching missing — Brandfonbrener holds.
Routing: rung 2 IQL-discrete. Sim 112/8; torch rvs/factorized/baseline
tests pass. Manifests rvs/rvs-t80/rvs-heldout-20261002. Ckpt local-only
(results/models/rvs_14/).

## Proposal 14 rung 2: IQL stitches in-distribution, gate failed (2026-10-02)

`blue_iql.py`: expectile-V + Q backup + AWR extraction into stock
factorized GRU (pool via mappo_ckpt_factorized). Pure AWR collapses a
seed (-826, 66 vs 86 hosts: drops zero-advantage sweeps — mechanism
confirmed, beta can't fix, `--awr-alpha` blend is the fix). Alpha=0.5:
regression -82.0±27.7 vs RR -93.5 (paired +11.5 — FIRST learned
regression-beat); held-out -96.0±47.5 vs -85.1 (paired -10.9, no
catastrophe, two seed wins). 60-ep and strong-40 logs both lose to the
24-ep mix on regression (weak tails may sharpen envelope — open). Verdict:
PARTIAL — update vindicated, transfer is the gap; route to 16 (IQL ckpt
replaces attention as best init) + 17. Sim 112/9. Manifests
iql/a05/a03/a07/full/strong/heldout-20261002. Ckpts local-only.

## Phase A: Q-instability kills the scaling story (2026-10-02)

60-ep 50k-iter retrain DIVERGED (loss_q 4→421, adv_max 1159): more budget
without stabilization fails; 20k was early-stopped luck. Train seeds 1–2
on 24-ep: loss_q 8.4/6.4 (vs 1.6 seed 0) → regression -105.6±90.4
(7640 -319 tail) / -108.1±31.6. loss_q predicts return; seed-0 -82 was a
lucky ticket — soften single-seed conclusions incl. data gaps. Gate: no
champion → Phase B held-out look CANCELLED, one-look budget preserved.
Lesson: rung-2 IQL is a lottery ticket; rung 3 needs value stabilization
first (17-adjacent). Manifests iql-s1/s2-20261002 added.

## MLP-structure intervention (2026-10-02)

User asked: would changing the MLP solve it? Did it (LayerNorm +
--reward-scale/--layernorm in blue_iql.py): values fixed (loss_q
1.6→0.062, zero clipping) but seeds collapse the other way (adv_std
0.01 — extraction degenerates to BC). Regression: stab0 -88.8 (+4.8, wins
+50/+40/+37, losses -64/-29); stab1 -107.8 (-244); stab2 -161.2
(-543/-230). MLP was A lottery layer, not THE lottery — extraction
(GRU cloning, never validation-stopped) is seed-fragile on its own.
Missing discipline found: validation-split early stopping on extraction
CE. Manifests iql-stab/stab1/stab2-20261002.

## Second sweep: extraction-lottery literature (2026-10-02)

User ordered deep search on current failure modes pre-/compact. 8 tracks
(OPE/selection, BC fragility, AWR mechanics, transfer, recurrence,
coverage cloning, ensembles, validation); 7 returned ~200 papers (~190
unique). Deliverable `docs/research/blue-extraction-lottery-literature.md`:
failure modes F1-F6 with numbers, top-8 bets, 7 track catalogs, ordered
V1-V8 program (V1 validation+early-stopping first — cheapest, unlocks
all). BC-fragility track empty; re-run post-compact. Top actionable:
ESS monitor (one line), FQE-V(s0)/BVFT selection (ends test-env picks),
snapshot/SWA de-lottery, SPOT/TD3+BC support knob, burn-in/hidden-reset
ablations, diversity-over-size logging.

## Stream C done: FQE-V(s0) rollout-free selection (2026-10-03, V3)

**Superseded interpretation:** the research audit at the top of this file found
that the implementation fits candidate actions to rewards generated by logged
actions. The measurements below remain a historical record, but their FQE
ranking and value-indistinguishability verdict are invalid pending repair.

New `blue/blue_fqe_select.py`: per-candidate MSE FQE fit (fixed 30k-iter
budget, 2 fit seeds) under candidate greedy actions (zero-hidden
memoryless scoring) + V(s0) rank + MC anchor (-133.1 undiscounted) +
fit-seed stability flag. CPU venv `.venv-train` (torch 2.14.1 CPU-only);
~5 min/fit. Manifest `docs/proposals/manifests/fqe-v3-20261003.json`.
RESULT on all six lottery ckpts: value band [-23.1,-20.5] with ~1.2 fit
noise — value-indistinguishable; regression gaps (-82 vs -108) are NOT
offline value differences. Batch1 rank reproduces regression order
(a05>s1>s2), batch2 swaps stab/stab1, both flagged UNSTABLE (spread ~=
range). Verdict: selector correctly refuses to certify near-ties;
reframes F1 as extraction/rollout noise, not value signal. Next
policies must separate by >>1.2 in V(s0). Next: Stream A (V1 validation
splits BC/RvS).

## Stream C redo: TRUE FQE (2026-10-03, audit-driven)

Rewrote `blue_fqe_select.py` as Le et al. 2019 Alg.3: regression on
LOGGED (s,a), bootstrap Q(s',pi_masked(s')) with carried (not zeroed)
GRU hidden + deployment mask, discounted MC anchor (-32.1; undisc
-133.1). v3 manifest marked SUPERSEDED in-file (failure record
retained). New manifest `fqe-v3r2-20261003.json`. Batch1 (IQL seeds):
FQE order a05>s1>s2 reproduces regression, STABLE (range 5.8, spreads
<=2.2). Batch2 (stab): FQE stab1~stab2>stab DISAGREES with regression
(stab>>stab1>>stab2), self-flags UNSTABLE (stab spread 4.0 vs range
2.4). stab2's -161 rollout tail invisible in FQE value (-17.4, trio
best). NOTE (review 2026-10-03): the drift-detector reading is WITHDRAWN --
Stream B later showed FQE-vs-rollout disagreement on policies with no drift
story, so disagreement is not a drift signal. FQE-vs-rollout divergence is
uninterpreted until a validator is calibrated.
Next: Stream A (V1 validation splits BC/RvS).

## Stream A done: V1 validation splits, gate FAILED on rollout (2026-10-03)

New `blue/blue_val_split.py` (episode-blocked 80/20, Prechelt stopper
+ best-restore) wired into `blue_bc_pretrain.py` + `blue_rvs_pretrain.py`
(--val-frac/--val-seed/--early-stop-patience; 0 = legacy). Class weights
now train-episodes-only. BC gate: stopped == legacy (best epoch 30 =
last; 12-ep log, 2-ep val, no overfit signal). RvS gate on
offline_logs_14 (5 val eps): best val @25, restored; rollout target -50
regression: legacy(epoch30) -81.8 vs stopped(@25) -101.9, paired -20.1
(5/8 seeds worse). Manifest `val-v1-20261003.json` + pool manifests
`rvs-v1legacy/rvs-v1stop-20261003.json`. Mechanism works (selects,
restores, reports) but stopped underperformed last-epoch by paired -20.1
on ONE run, 8 seeds, deltas -78..+77: no evidence either way about val CE
as a selector (review 2026-10-03 softens the earlier
replication claim). Do NOT trust early stopping
from val CE alone. Next: rollout-proxy validators (true-FQE rank
stopped-vs-legacy ckpts; perturbed-trajectory val metric), then
Stream B (V2 ESS gating in IQL).

## Stream B done: V2 ESS-gated extraction (2026-10-03; numbers corrected on review)

`blue_iql.py`: `ess_frac` monitor + `auto_beta` bisection (MPO
dual-style) hitting `--ess-target 0.3`, `--awr-mode fixed/auto/binary`
(CRR), uniformity-escape restandardization; manifest records beta_used +
ESS. Reran a05-regime (tau .7/alpha .5) seeds 0/1/2: betas solved
0.72/0.022/0.193 (30x adaptation across spike regimes), ESS exactly
0.30, zero clipping all three. CORRECTION: rollout regression is auto
-89.5/-86.6/-76.0 (s0 was misreported -102.0; true mean of
-58/-38/-100/-93/-93/-58/-120/-156), NOT -102.0/-86.6/-76.0. Corrected:
mean -84.0 vs fixed -98.6 (+14.6), range 13.5 vs 26.1 (roughly halved) --
suggestive but n=3 per arm on selection seeds, no evidence either way;
all earlier claims built on -102.0 are withdrawn (see CORRECTION note in
`ess-v2-20261003.json`). FQE gate fails: order inverted vs rollout,
UNSTABLE, worst for most off-log s2 (resid 4.4). Ordered follow-up:
fixed seeds 3,4 + auto seeds 3,4, then held-out. Manifests
`ess-v2-20261003.json` + `iql-v2auto-s{0,1,2}` pool.

## Stream D done: V6 hidden-reset (2026-10-03; headline softened on review)

`GreedyCheckpointPolicy(reset_interval)` + registry pop-through +
`--reset-interval` pool flag (RvS excluded). Cache key verified by code
inspection to include reset_interval (policy_kwargs in _cell_key + ckpt
sha + source bytes), so ri0/ri1/ri50 runs are keyed apart. stab2:
carried historic -161.2 (per-seed -105/-59/-126/-62/-543/-48/-117/-230,
median -111) vs ri1 -131.4 (with -465 @7704) vs ri50 -194.8 (with -832
@7702) -- single runs where one outlier dominates each mean (non-outlier
means ~-84 ri1, ~-104 ri50; medians -77.0/-112.5 vs carried median -111)
-- could equally be noise in an already volatile policy, NOT evidence of
catastrophe-shifting. Solid finding:
control a05 ri1: -82 -> mean -1725 (7/8 seeds below -1300): memoryless
scoring destroys a good ckpt, so the GRU carries obs-absent information
and resets are no cheap fix. Caveat cutting the other way: ri1 hurts a05
far more than stab2, so stab2's tails are NOT pure memory drift either.
Missing: paired ri0 rerun on same code path, hidden-norm inspection.
Ordered: stab2 ri0/ri1/ri50 reruns with medians. Manifest
`drift-v6-20261003.json` + three pool manifests (verdict text there also
softened).

## Review follow-up: corrections + ordered experiments (2026-10-03)

Review caught a wrong s0 mean (-102.0 reported, -89.5 true: per-seed
-58/-38/-100/-93/-93/-58/-120/-156). ess-v2 manifest carries a
CORRECTION note (not silent); B/D/A verdicts softened; drift-detector
claim withdrawn; cache key verified by inspection (reset_interval in
_cell_key via policy_kwargs). One further correction TO the review:
ri50 non-outlier mean recomputed -103.7, not ~-89; medians
ri0/ri1/ri50 = -111/-77/-112.5.
Held-out (7801-7808, teacher lancer_v2 -85.1): v2auto s0 -77.1, s1
-105.8, s2 -136.8 (tail -413 @7804). s0 beats teacher on means, single
run, needs replication; selection-best s2 becomes held-out-worst --
transfer gap hits the best selection ckpt hardest.
5-per-arm (fixed s3/s4, auto s3/s4 new): fixed mean -99.8 median -105.6
range 36; auto mean -90.8 median -89.5 range 32.1; same-seed paired
+9.0 mixed (3 better/2 worse). No evidence on spread.
stab2 paired reruns: ri0 fresh-compute reproduces historic bit-exact
(-161.25, determinism across code versions); ri1/ri50 served 8/8 from
content-hash cache (bit-identical repro). Per-seed ri1-ri0: 4 better /
4 worse -- pure redistribution, noise verdict stands.
Manifest `review-followup-20261003.json`. Standing: nothing demonstrates
a reliable learned > heuristic; every positive is selection-seed and/or
single-run.

## Powered comparison plan (review#2, 2026-10-03; FROZEN)

Stop comparing checkpoints. Two frozen recipes, 10 seeds each:
- Arm IQL-auto: blue_iql.py tau .7 / alpha .5 / awr-mode auto / ESS .3,
  q auto (~20k), pol 30 (seeds 0-4 exist, train 5-9).
- Arm BC: blue_bc_pretrain.py --agent rnn_factorized on the SAME
  offline_logs_14.npz, fixed 30 epochs, patience 0 (seeds 0-9 new).
Eval: all 20 ckpts + round_robin + lancer_v2 on FRESH 8201-8216
(16 seeds, paired; 8200-8420 verified unused as eval seeds).
7801-7808 declared CONTAMINATED (3 ckpts viewed) -- no more decisions
on it. Report: rliable IQM + 95% stratified-bootstrap CI + P(improve)
vs teacher. Selector test: FQE vs random top-k normalized regret on the
20 rolled-out ckpts. Closer: FiniteStateRed 100x500 (seeds 8301-8400)
for winner + teacher, the one official-comparable number. If intervals
overlap the teacher, recipe is answered; next is host-ordering on the
teacher's sweep.

## Phase -1 done: housekeeping, full packaging (2026-10-04)

Deleted dead scripts (iforest x2, compare, train_smoke; history keeps
them). blue/ repackaged: core/ (wrapper, obs_features, baselines,
masking, telemetry, collect_telemetry), policies/ (hybrid, factorized,
registry, eval_mappo, eval_rvs, eval_parallel), training/ (bc, rvs,
iql, mappo, risk, risk_data, collect_bc), analysis/ (fqe,
compare_power), common/ (logutil, val_split); short names, absolute
blue.* imports, entry via `python -m` from repo root (defaults now
blue/results/...). Registry specs dotted; _CACHE_SOURCES repo-relative
(one scheduled full invalidation); hardcoded home paths normalized to
repo-relative; tests on conftest path bootstrap (cwd-independent).
Gate passed: check_source 207 files; pytest 146 passed 1 skipped from
repo root; pool smoke fork+spawn green; RR 8201 recomputed -120.0
bit-exact vs historic manifest. Stack: fa2b6b8 deletions, 1a11b78 core,
4e2a7bc policies, b9cf785 training, 172e67b analysis/common, 8af9bff
tests, 1c3854d indent fix. Docs commands in history unchanged; new
-m convention applies going forward.

## Phase 0 done: lancer audit + relabel (2026-10-04)

`docs/research/lancer-audit-20261004.md`: decoys structurally absent
(no Deploy action in wrapper space — environment gap, not impl gap);
priority dynamics present (touch-decay, detect/novelty boosts,
fruitless-decay); rules 1-3 are local evidence-gating, not published
reproduction; Monitor-equivalence assumed via wrapper merge. Relabel:
"lancer-style priority sweep with evidence-gated remediation (no-decoy
local variant)". History keeps old names.

## Phase 2 done: ordering headroom is real, ~16 points (2026-10-04)

New `blue/analysis/ordering.py`: parity / lancer-v2 values /
oldest-first / obs-signal-only / privileged-oracle orderings under
fixed rules 1-3, with coverage, max-age, detection-delay (privileged
onset ground truth, eval-only), undetected, remediation metrics.
32 dev seeds (7629-7705 + 7706-7729, dev-consumed). Means: parity
-84.6, lancer -79.4, oldest -75.2, obsbump -366.7 (tails -947),
oracle -63.2. Paired: lancer-parity +5.2 [-3.8,+14.2] (n=8 suggested
+18 — small-sample exaggeration, why we upsized); oldest-lancer +4.2
[-3.4,+11.8] null; oracle-lancer +16.2 [+6.7,+25.7] RESOLVED.
Verdict: ordering matters (obsbump proves the downside; coverage drive
mandatory), lancer captures most but not all — headroom ~16 pts, above
the 10-pt regression margin. Pilot target: beat lancer by ~10+ at
coverage 1.0. Manifest `ordering-phase2-20261004.json` (160 cells).

## Parallel-track merge (2026-10-04)

Commit 9aa89ec (other session) built the canonical track in parallel:
`blue/policies/ordered.py` (rules + SweepScheduler guard OFF/ON +
CursorSweep/LancerValues, trace-identical to HybridBluePolicy both
configs) + `test_ordered_parity.py` (verified passing here) +
`blue/training/scorer.py` Phase 3 imitation (44% top-1 agreement, val
49%; stateless 18%; gap = carried dynamics, PPO's job). My parallel
`guided.py` passed its own bit-exact gate first, then was removed to
keep one source of truth; its `ResidualAnchor` Phase 4 contract was
ported into ordered.py. scorer rows: 3306 from 4 dev eps
(`scorer-phase3-20261004.json`).

## MAPPO smoke + throughput (2026-10-04)

`python -m blue.training.mappo --steps 30 --t-max 120` completes
end-to-end under the new packaging (rollout + PPO update + save,
15.7 s wall for 120 env steps; pilot timing later showed ~19 s/ep,
~21 steps/s sustained — the smoke figure was mostly start-up).
Also fixed mappo results default to blue/results (smoke run wrote to
repo-root results/, removed).

## Phase 4 pilot done: clean run, no improvement (2026-10-04)

New `blue/training/residual.py` (residual MLP + value head, PPO-clip
on masked categoricals, combined logits = base + M*tanh(r), Phase-3
body init with zeroed head) + `blue/training/residual_pilot.py`
(fresh on-policy rollouts, MC returns to end, coverage/agreement/KL
HALT triggers, greedy eval vs lancer + scheduler control).
`OrderedPolicy.hook` sampler hook added (guard-first; parity re-green).
20 iters x 8 eps on dev 7706-7729 (~51 min): coverage 1.00 throughout,
no halts, agreement 1.0 -> ~0.5, KL ~0 (tiny updates), train returns
flat ~-81. CAUGHT contamination bug first pass: eval controls ran with
the trained-residual hook active (-442/-657 phantom tails); bisect
proved ordered.py clean (no divergence vs hybrid through tick 399),
fixed with non-recording GreedyHook + hook=None controls. Clean eval
(dev 7629-7705): learned -83.0 vs lancer -75.2 vs sched -90.2, paired
-7.8 SD 43.2 (inside null band). Verdict: first pilot = safe null
(coverage held, no catastrophe, no gain). Manifest
`resid-pilot1-20261004.json`. Next: replication or design change (more
signal per update: GAE/larger batches/lr) — decide before Phase 5.

## Review response: tie-break, guarded oracle, guard redesign (2026-10-04)

All review points verified against data, then acted on:
- s0 -89.5, ri50 non-outlier -103.7 (review's ~-89 corrected), medians
  -77.0/-112.5 confirmed; 5-arm numbers confirmed.
- Tie-break bug REAL: hostnames sorted ascending, so torch-argmax
  (first) opposed reference max-by-(score,host) (largest) on init ties.
  Fixed via canonical `argmax_pick` in ordered.py, used by scheduler +
  GreedyHook + Recorder agreement; new zero-residual-hook trace test
  passes (3/3 parity green).
- Guarded oracle (32 seeds): -85.7 vs lancer-guarded -82.5, paired -3.1
  [-12.2,+5.9]; vs unguarded lancer -6.2. Guard costs the oracle ~22
  pts (-63.2 -> -85.7). Guarded headroom NEGATIVE -> STOP current
  guard per the pre-registered rule; pilot ceiling was at/below lancer
  by construction. Next: weaker guard (max-age bound), re-measure,
  then pilot.
- Guard cost on lancer: -15.0 on 8 seeds (6/8 worse), -3.1 on 32-seed
  remeasure (same direction, smaller).
- Learned-schedcontrol (right paired control): +7.2 SD 48, null.
- Throughput corrected to ~19 s/ep (~21 steps/s sustained); Phase 5
  (10x160 eps) ≈ 9 h serial.
- Held-out 7801-7808 declared spent for decisions; 8501+ reserved for
  Phase 6 fresh seeds; final block sized by power calc (~126).
- Phase 3 rows came from eval seeds 7629-7701: noted bias toward
  teacher (not toward beating it); final block stays disjoint.

## Phase 1 done: clean rebuild, bit-exact first try (2026-10-04)

New `blue/policies/ordered.py`: fresh rules 1-3 + explicit
SweepScheduler (coverage guard OFF = reference argmax; ON = unvisited
restriction with resweep for the learner regime) + fresh CursorSweep /
LancerValues scorers sharing the priority_fn signature. Acceptance in
`blue/tests_blue/test_ordered_parity.py`: both configs trace-identical
to HybridBluePolicy on full episodes — PASSED first attempt (1 of 20
verify cycles used). No fallback needed.

## Phase 3 done: imitation init at 44% agreement (2026-10-04)

New `blue/training/scorer.py` (collect/train/eval): reference-policy
decision rows (candidates + pick, decision-time views) from 4 dev eps
(3306 rows), shared MLP scorer, CE over candidates, blocked split.
Stateless 10-dim: 18% agreement. +history (analysis/remediation age,
CONFIRMED/VERIFY flags): 44% top-1 (val 49%). Remaining gap = carried
fruitless/novelty dynamics, not statically reproducible — recorded as
the PPO pilot's job, not a defect. Manifest
`scorer-phase3-20261004.json`. Next: Phase 4 budgeted PPO pilot
(throughput first, coverage/divergence as stop triggers).

## Powered comparison executed (2026-10-03/04)

20 ckpts (BC s0-9 + IQL-auto s0-9, same logs) + round_robin +
lancer_v2, all on fresh 8201-8216 (16 paired seeds). 21 pool manifests
`*-fresh-20261003.json`. `blue/blue_powered_compare.py`: stratified
bootstrap (resample runs, all tasks; rliable installed via uv but its
arch-dependent bootstrap path is version-broken both directions, so
estimators reimplemented per Agarwal et al. -- documented in-script).
Fresh means: BC arm -115.6 [-133.8,-99.1] IQM -73.4; IQL-auto -97.9
[-104.9,-92.0] IQM -88.7; RR -94.1/-82.2; lancer -83.6/-72.8.
P(IQL>RR)=0.48 [0.41,0.56], P(IQL>lancer)=0.36 [0.30,0.41];
P(BC>RR)=0.66, P(BC>lancer)=0.61 (pairwise wins most cells, loses means
-- heavy-tail signature, not a beating claim). Verdict: IQL-auto ~= RR,
lancer clearly ahead; recipe answered, no reliable beating. NOTE: an
earlier script version negated returns (inverting the report); caught
before any commit, fixed, rerun. Random top-k regret baselines recorded
(top1 .363 / top3 .130 / top5 .078); FQE side pending (parked -- see
delivery plan).

## Richer logging installed (2026-10-04)

New `blue/blue_logutil.py` (Progress: [done/total] t= ETA + fmt_dur;
stdlib only). Wired: BC/RvS per-epoch ETA + train_log.jsonl curves;
IQL q-loop it/s + pol-epoch ETA + phased train_log.jsonl; FQE fit iters
+ candidate progress; pool switched map->as_completed with per-cell
`cell [i/N] t= eta=` lines. Standing convention: every long command
runs `2>&1 | tee /tmp/<run>.log | tail`. Smoke-verified (BC 2-epoch,
pool 2-cell); smoke manifest deleted.

## Phase C: local speedups landed (2026-10-02)

No cloud needed. Four changes on blue/mappo-training: (1) `--q-epochs`
auto-scales Q-iters to data in blue_iql.py (210-epoch stable regime;
codifies the Phase A lesson); (2) `--workers` fork-parallel collection
in blue_collect_bc.py, verified bit-identical vs serial; (3) per-worker
policy cache in the pool (`_cached_build`, reset-per-episode reuse proven
identical by new test); (4) persisted content-hash cell cache
(blue/.cache/, gitignored; key = code + ckpt bytes + config + seed) —
repeat teacher runs go 24.5s → 0.0s. Sim 114/9; torch 27 pass. Next: 16
(JSRL/AWAC from IQL ckpt) + 17 (critic audit), now 5-10x cheaper to run.

## Repo layout cleanup (2026-10-02)

cage-challenge-4/ is now the pristine simulator only (CybORG/ untouched
since bootstrap — verified zero commits; plus setup/Requirements/README/
LICENSE/visualise/team-guide). All Blue code moved to blue/ (23 blue_*.py
+ cc4_epymarl_wrapper.py + tests_blue/ + results/); plan docs to
docs/archive/; pptx+pdf to assets/. Only bridge: wrapper derives the
cage path from __file__ (not cwd). Run Blue with cwd=blue/ (results/ and
relative ckpt paths unchanged); manifests still root-anchored. Fixed
iforest hardcoded paths + telemetry ROOT + doc pointers (bulk sed) +
AGENTS.md ownership/plan pointers + README layout rule. Verified: sim
112/9, torch rvs/iql/factorized 20, heuristic pool smoke, torch spawn
cell rvs_7629=-93.0 identical to pre-move manifest. CI syntax check 200
files OK.

## Resume prompt for a new conversation

> Continue the Blue defender work in your checkout (was `G:\Projects\cyberally`
> on Windows; now also/instead WSL — paths below are relative). Read
> `AGENTS.md`, `docs/current-state.md`, `docs/status/blue-session.md`,
> `docs/status/blue.md`, `docs/contracts.md`, `docs/implementation-plan.md`,
> `docs/coordination/blue-action-space.md`, `docs/archive/blue-agent-plan.md`,
> and the correction at the top of `docs/archive/handoff.md`. Preserve my
> work: inspect `git status --short --branch` and fetch origin first. Blue
> work is on `blue/mappo-training`, pushed, tracking `origin/blue/mappo-training`
> (PR #1 merged to main; stale remote `blue` deleted). The `environment/`
> requirement/script drafts stay uncommitted for Environment; root `.gitignore`
> (`.venv-train/`, `third_party/`) is committed. Do not reset or rewrite
> shared history. If this is a fresh WSL clone, follow the "Fresh-machine
> (WSL) rebuild" section in this file first (it inlines the venv pins because
> `environment/requirements-*.txt` are uncommitted), then run both suites
> green before anything else. Next tasks: seed cycling for training resets,
> then longer multi-seed MAPPO runs until the policy beats round-robin; hand
> Environment the vendor recipe. Never report an unreproduced number as a
> result.

## Update rule

At each meaningful Blue handoff, replace "Current Blue changes," "Verification"
and "Next steps" with the latest state. Include branch and base commit, whether
changes are staged/committed/pushed, exact commands and results, open contracts
and the next task. Update `docs/status/blue.md` as the short index. Never report
a run that did not actually complete.

## Metric-semantics repair + max-age guard (2026-10-04, `blue/mappo-training`)

Branch `blue/mappo-training`, base `2900711`. Uncommitted at the time of
writing. **No training run was executed in this session**: everything below
is measurement, code correctness and evidence repair.

### 1. The evaluation metrics were measuring the wrong thing

`blue/analysis/ordering.py` (Phase 2/5 harness) had five defects, all of
which inflate apparent coverage and detection quality:

| defect | effect |
|---|---|
| recorded the tick an Analyse was **requested**, not completed | investigation/detection delays were understated by the 2-tick Analyse latency at best, and by far more when the request never completed |
| `setdefault` kept only the **first** analysis per host | every revisit was invisible, so the reported age never aged |
| a **failed** request refreshed the age | failed work counted as coverage |
| compromise counts taken network-wide | the 8 non-defendable `contractor_network` hosts entered the metric population although Blue can never act on them |
| `max_age` was the **final-tick** age, reported as the maximum | constant 398 on every re-run: no host was ever counted as overdue |

New implementation: `blue/analysis/metrics.py` (definitions, explicit
censoring reasons, one record per compromise episode, per-agent coverage)
and `blue/analysis/recorder.py` (builds the timeline from **execution
outcomes**: `last_analysis` stamps, `last_result == ("Analyse","FALSE")`,
`state` transitions into `CONFIRMED`, `last_remediation` stamps, and one
privileged compromise read per tick). 23 deterministic tests in
`blue/tests_blue/test_metric_semantics.py`; 7 live-episode cross-checks in
`blue/tests_blue/test_recorder_live.py` assert the recorder against the
wrapper's own tracker fields.

Consequences that had to be reported rather than quietly fixed:

- `investigations_unresolved_at_end` is ~1.97 per episode, i.e. **one pending
  request per agent at the episode boundary** — expected from the
  one-pending-action-per-agent design, now visible instead of hidden.
- Analysis **failures are zero across all 32 seeds** (26,248 completions).
  The failure path is therefore covered by synthetic tests only; there is no
  live evidence about failed-Analyse behaviour.
- The defendable universe is **66 hosts (5/12/14/9/26)**, not the 87 I
  recorded earlier in this file's working notes. Coverage 1.00 refers to
  those 66.

### 2. Policy identity proven on the repaired harness

`blue/analysis/compare.py` re-ran the unguarded lancer arm on the 32
development seeds: **32/32 returns exactly equal** to
`ordering-phase2-20261004.json` (variant `lancer`), and 3/3 for the oracle
arm (7629/7630/7640 → -26/-24/-103). Bit-exactness is therefore a property
of the repaired measurement path, not only of the old one.

Cost fix: `OracleOnset` called `env._compromised_set()` once per host per
decision (~435 calls/tick). Cached per tick it is 1 call/tick, and the
per-agent onset bookkeeping is untouched, so scores stay bit-identical
(verified above). The recorder reuses the same cached read.

### 3. Max-age guard, pre-registered threshold

`blue/policies/ordered.py`: explicit guard modes (`GUARD_OFF`,
`GUARD_STRICT`, `GUARD_MAX_AGE`, mutually exclusive) plus `MaxAgeGuard`.
Ages come from `last_analysis` (Blue-visible), never from privileged state —
asserted by a spy on `_compromised_set` over a real episode. Urgent rules
keep priority and are counted as **deferrals**, not interventions. 32 tests
in `blue/tests_blue/test_max_age_guard.py`, including a synthetic scorer that
names the opposite host so the guard test cannot pass vacuously.

Threshold `A = 48` was fixed from the **baseline age profile only** (rule and
evidence in `docs/proposals/manifests/guard-maxage-20261004.json`, written
before any guarded return was computed): 2 x the baseline median
end-of-episode age (22.05), chosen so the guard binds on the starved agent
(`blue_agent_4`: median age 51.2, p90 124.3) and abstains on the four agents
that are already well covered (p90 25-34). Sensitivity arms at 24 (expected
to approach the strict guard) and 96 (expected to approach unguarded).

`A` is an **intervention threshold, not a guaranteed maximum**: busy agents,
the 2-tick Analyse latency, illegal-to-analyse hosts and the urgent rules all
cause overshoot, and `MaxAgeGuard.stats` reports the observed overshoot.

Also removed: building the full per-decision candidate/score trace on every
sweep decision roughly doubled episode wall time; it is now opt-in via
`record_decisions=True`, with counts/pick/branch/guard record always kept.

### 4. Historical evidence now labelled

Unchanged on disk, invalidated in the manifest and in this record:

- `ordering-phase2-20261004.json`: `max_age`, `det_delay_median`,
  `n_undetected`, `coverage` invalid. `return`, `steps`, `n_compromised`,
  `n_remediations` kept (and independently re-verified).
- `ordering-guard32-20261004.json`: paired CI and verdict invalid (built on
  the defective metrics); returns kept.
- `resid-pilot1-20261004.json` (-83.0): preserved as history, **not**
  evidence for the repaired implementation; not re-run.

### 5. Result: the max-age guard does not advance (32 seeds, 8 arms)

`docs/proposals/manifests/guard-maxage-matrix-20261004.json`, raw cells in
`blue/results/matrix-a/` (gitignored). Baseline `unguarded_lancer`
-79.41 ± 34.38, and **32/32 returns identical** to the historical manifest
(identity re-verified on the final harness).

| arm | mean return | vs unguarded (paired, 95% CI) | verdict | max age during episode (mean of medians / mean of maxima) | coverage |
|---|---|---|---|---|---|
| unguarded_lancer | -79.41 | — | — | 96.8 / 274.3 (global worst 370) | 1.00 |
| unguarded_oracle | -63.19 | +16.22 [+6.66, +25.56] | advance (diagnostic only) | 167.5 / 371.0 (global worst 397) | **0.28** |
| strict_lancer | -82.53 | -3.12 [-10.25, +4.06] | stop | 88.5 / 179.1 (global worst 277) | 1.00 |
| strict_oracle | -85.66 | -6.25 [-12.75, +0.28] | stop | 88.9 / 172.9 (global worst 324) | 1.00 |
| maxage24_lancer | -83.25 | -3.84 [-11.88, +3.53] | stop | 88.4 / 144.1 (global worst 206) | 1.00 |
| maxage48_lancer | -82.75 | -3.34 [-9.81, +3.00] | stop | 86.9 / 148.2 (global worst 217) | 1.00 |
| maxage48_oracle | -84.72 | -5.31 [-16.19, +5.12] | inconclusive | 83.1 / 133.3 (global worst 186) | 1.00 |
| maxage96_lancer | -80.69 | -1.28 [-6.66, +2.88] | stop | 98.3 / 159.8 (global worst 238) | 1.00 |

(P0 correction 2026-10-05: the two age columns are means across seeds, not
worst cases; global worst-case added in parentheses. "Stop" means no
detectable benefit at this resolution — MDEs ~7–16 — not a proven zero.)

Four things this actually shows:

1. **The mechanism acts but does not pay.** Means of per-episode maxima fall
   from 274.3 to 133.3-179.1 (global worst 370 to 186-324), coverage stays
   1.00 and no host is ever abandoned — no coverage collapse. (P0: 274 was
   a mean, not a worst case.) Return is 1.3 to 6.3 *worse* in every guarded
   arm, and every upper bound sits below the pre-registered +5 — at a design
   resolving only ~7-16, so this is no detectable benefit, not a proven
   zero effect.
2. **Monotone in how hard the guard binds** (24: -3.84, 48: -3.34, 96: -1.28),
   which says the neglected-age tail is not where the return is lost.
3. **`A` is provably not a maximum**: observed overshoot is 62.8-119.1 ticks
   above threshold, with 42-198 urgent-rule deferrals per episode and one
   pending action per agent. Reporting the overshoot was the right call;
   claiming a bound would have been false.
4. **The headline "ordering headroom" was a coverage artefact.** The privileged
   scorer beats the unguarded lancer by +16.22 (26 wins / 6 losses) — but with
   coverage 0.28, a mean 54.97 never-investigated hosts of a seed-dependent
   57-96 (mean 76.3) defendable universe. That association with the return
   gain is not a demonstrated cause, and the scorer is not an upper bound on
   ordering choices (greedy onset scorer ignoring cost/timing; its own
   mean-of-maxima age is worse, 371.0 vs 274.3). Inside a coverage-guarded
   regime the same oracle is worth **-3.12 (strict) / -1.97 (max-age48)**
   versus its own lancer, with upper bounds +6.00/+7.22 that do not exclude
   a +5 effect. The Phase 2 ordering result and the Phase 5 guard result are
   the same finding measured two ways.

### 6. Consequence for the residual pilot: original gate blocked it (SUPERSEDED)

Gate applied: the pilot may only start with measurable ordering headroom
**inside** the regime the learner will be trained and evaluated in. The
original write-up called the privileged oracle "the upper bound on ordering
choices" and concluded the learner was "chasing a ceiling that does not
exist". P0 correction 2026-10-05 (see `blue-handoff-20261004.md` §3): the
scorer is not an upper bound, and the within-regime upper bounds
(+6.00/+7.22) do not exclude a +5 effect — the guard result is "no
detectable benefit", not "no headroom". The gate decision is therefore
superseded: the bounded **unguarded** pilot proceeds (handoff P4; now the
expert-guided MAPPO in `blue/training/mappo_guide.py`), starting from the
unguarded baseline the guard would only have made 3.3 worse.

Two ways the gate could legitimately be reopened, both requiring more than
this run: (a) a within-regime headroom above +5, which needs either more seeds
or a lower-variance contrast (common random numbers over identical compromise
scenarios); (b) a change of objective — aiming the residual at
post-compromise investigation delay (23.2 -> 3.4 under the unguarded regime
when ordering is prioritised, at the cost of coverage) rather than at bounding
investigation age.

Power caveat, stated rather than buried: with n=32 and paired sd 14-28 the
minimum detectable effect is ~7-16, at or above the +5 threshold for most
contrasts. These arms can resolve large effects only, so "stop" means no
detectable benefit, not a proven zero effect.

### 7. Open items not resolved this session

- Seed ledger conflict untouched: `docs/status/blue.md` still says
  `8201+ reserved` although 8201-8216 are consumed; `blue-session.md` claims
  8200-8420 are verified free while `8301-8400` belong to finite Red. Left
  alone deliberately — `8301-8400`, `8401+` and `8501+` are untouched.
- The residual/PPO audit is written and green (15 tests,
  `blue/tests_blue/test_residual_audit.py`, torch-gated): returns-to-go index
  the decision tick and clamp, do not leak across episodes; padded candidates
  get zero probability and padded base scores stay zero so the rollout's
  additive mask and the update's multiplicative mask agree; the rollout and
  update log-probs are identical (the on-policy contract); the buffer is
  rebuilt per iteration; train and eval seed blocks are disjoint; stop triggers
  halt instead of logging.

  **Defect found by the audit and now fixed:** `residual_pilot cmd_eval`
  contrasted the learned arm (guard ON, hook ON) against `lancer` (guard OFF,
  hook OFF), changing the guard and the learner at once, so no difference was
  attributable. Arms now come from `eval_arms()`. (P0: `learned - lancer` is
  the primary deployment comparison — replacing the incumbent is a
  total-system question; `learned - sched_control`, identical guard, is the
  secondary attribution contrast. "Confounded" describes attribution, not
  validity.) No eval was re-run, so nothing new is claimed; the -83.0 pilot
  remains invalidated.
- Seed ledger conflict between `blue.md` and `blue-session.md` still needs a
  coordination proposal; both files now state the discrepancy instead of
  quietly disagreeing.
- Not attempted, and deliberately so: no training, no held-out seeds, no
  residual pilot, no external or deployment action.

**Legacy harness fenced off, not rewritten.** `blue/analysis/ordering.py`
keeps its own privileged tick loop, so it is superseded by
`blue/analysis/compare.py` (corrected metrics, paired stats, streaming cells).
Rather than leave a foot-gun, the four invalid columns are now *withheld by
default*: `run_ordering_episode` returns `None` for `coverage`, `max_age`,
`det_delay_median`, `n_undetected` and attaches `legacy_invalid_metrics`
with the reason; `--emit-invalid-metrics` reproduces the old numbers for
audit, and the CLI prints those columns tagged `[INVALID COLUMNS]`.
`return`/`steps`/`n_compromised`/`n_remediations` are identical either way, so
historical returns stay reproducible
(`blue/tests_blue/test_legacy_ordering_gate.py`, 4 passed). A 60-step smoke
run shows why the columns cannot be trusted: `parity` reports `cov=0.80`
alongside `undet=18/22`.

**Validation.** Sim venv, `.venv/bin/python -m pytest blue/tests_blue`:
**178 passed, 11 skipped** in 579 s (baseline on this branch before the
refactor: 149 passed, 1 skipped; the extra skips are torch-gated modules,
which `--collect-only` confirms are skipped as whole files). Targeted runs:
23 metric-semantics, 30 recorder/metric live, 32 max-age guard, 17 ordering
parity, 4 legacy gate. Train venv, `.venv-train/bin/python -m pytest
blue/tests_blue`: **227 passed, 1 skipped** in 653 s, which additionally runs
the 16 residual-audit tests and the torch-gated modules the sim venv skips;
the single skip is the pre-existing `test_rvs.py:73` "rvs_14 ckpt not
trained". No `pyflakes`/`ruff` exists in either venv, so unused imports were
cleaned by hand (an `ast` scan) and every touched file passes `py_compile`.

## Session boundary, 2026-10-04 (evening)

Stopping here by request. The next session must start from
`docs/status/blue-handoff-20261004.md`, not from this file: the handoff
corrects the max-age guard conclusion recorded above (the oracle is not an
upper bound; the guard result is "no detectable benefit", not "no headroom";
host counts are seed-dependent 57-96; 274 was a mean of episode maxima, not a
worst case) and carries the agreed P0-P7 plan, statistical design and resume
prompt. At that point no agent implementation, training run or checkpoint
existed (see next section for what has since run).

## MAPPO-guide pilot 1 (smoke), 2026-10-05 — implementation done, no improvement

`blue/training/mappo_guide.py`: expert-guided shared-actor MAPPO for
investigation scheduling (frozen lancer rules + base scorer, guard OFF;
shared residual actor over local 14-dim host rows; NEW central-V critic over
joint Blue-visible context; fresh joint rollouts; PPO-clip; explicit
`torch.Generator` sampling). 9 torch-gated tests pass (logprob-rebuild
identity on live rollouts, exact returns math, both-nets-update, generator
repeatability, save/reload + resume continuation); `test_residual_audit.py`
still green (24 passed total).

Bounded pilot (detached): 6 iters x 4 eps x 400 steps, dev seeds 7706-7709,
temp 0.5, ~7 min. Train returns stayed lancer-level (-90 to -75, cov 1.00)
while argmax agreement decayed 1.00 -> 0.46 and critic vf loss fell 494 ->
80. Artifacts: `blue/results/mappo_guide1/` (actor/critic/opt/rng .th +
manifest + train_log.jsonl).

Eval smoke (8 dev seeds, point estimates only, NOT a decision-rule call):
learned -197.6 vs lancer -75.2 (paired -122.4), vs Sleep +2068.9, vs masked
random +22.9; coverage 1.00 throughout. The zero-head hook reproduces lancer
bit-for-bit (verified -52.0/-54.0 on 2 seeds), so the gap is real learning
damage, not a hook bug — directionally a regression signal, consistent with
high-variance MC returns + sampling(temp 0.5)/greedy mismatch. The
implementation milestone (verified training run + reloadable Blue-team
checkpoint) is complete; the improvement claim is not.

Code landed after this pilot (untested on a full run so far): forced-action
split (lockout_sleep/urgent/verification/idle via `env._awaiting`), per-row
sampling entropy + `--temp-end` anneal, per-episode random-arm seeding,
resume-from-state, `weights_only=False` on own-local loads, dirty-tree hash
in the manifest. P0 manifest/status repairs were committed on this branch
(`blue/metric-repair-maxage`, `8613bac`); P1 proposals committed (`e97e173`).

## MAPPO-guide pilot 2 (annealed, 10x6), 2026-10-05 — still regressing

The detached run finished all 10 iters before a machine shutdown (only the
`/tmp` log was lost; `blue/results/mappo_guide2/` is intact). Temp annealed
1.0 -> 0.3 over iters 1-10, 6 eps x 400 steps, dev seeds 7706-7709. Train
returns noisy (-68 to -125), agreement decayed to 0.37, sampling entropy
stuck ~2.27-2.44 (the anneal did not sharpen much).

Eval smoke (`mappo_guide2_eval.json`, 8 dev seeds, point estimates only):
learned -156.6 (sd 92.4) vs lancer -75.2 (sd 31.5): paired -81.4, paired SD
116.2, coverage 1.00. Better than pilot 1's -122.4 but still a regression
with very high variance — the learned policy is erratic, not just shifted.
Sizing warning for P5: at s_Δ ≈ 116 the §4.3 formula gives
n ≈ (2.8·116/5)² ≈ 4200 for lower-bound > +5, i.e. infeasible without
variance reduction or a much better policy; the provisional s_Δ = 18.7
(guard-vs-guard contrast) does not transfer to learned-vs-lancer. The
improvement claim remains unmet; no decision-rule call on a smoke.

## Phase B finite-Red variation, 2026-10-05 — actor collapses under harsher attack

Same attribution script (`--red-agent finite`, 8 dev seeds; script now
writes resumable per-seed partials after a shutdown killed the first
attempt). Lancer confirms the harsher baseline (-89 to -208 per seed).
Learned loses all 8: paired **-399.6** (worst 7703: -1113 vs -126).
Override rate 0.827 (higher than discovery's 0.75), margin still 0.092.
Reading: near-tie flips that merely hurt under discovery become
catastrophic under finite red — the actor has no regime sense. This is the
case for Phase C (margin-gated Lancer fallback), not for more training.

## Phase C shield fallback, 2026-10-05 — worst case bounded at Lancer

`ShieldHook` (`mappo_guide.py`): actor pick used only when its
combined-score margin (top1-top2) reaches `--shield-margin`, else Lancer's
argmax; override counters recorded. Tests: margin=inf reproduces Lancer
exactly, margin=0 reproduces greedy (10 guide tests pass). Eval smoke
(`deviation_shield05.json`, discovery, 8 dev seeds, margin 0.5): learned ==
Lancer on all 8 seeds (paired +0.00), 96% of decisions shielded. The 4%
decisive overrides changed nothing here. Success criterion met: worst case
bounded at Lancer. Shield margin is now the single knob trading Lancer
parity against actor autonomy; lowering it re-admits the Phase A damage,
so any lower-margin claim needs the frozen-eval interval, not a smoke.

## Headroom hunt (GPT review), 2026-10-05 — no deployable ordering beats Lancer
Question: one concrete scenario where Lancer chooses poorly and another
available Blue action improves the outcome. Method: paired screen
(`blue/analysis/heuristic_screen.py`, 4 parallel shards) of 5 alternative
investigation orderings vs Lancer on all 32 dev seeds, plus per-seed mining
of the committed guard-matrix cells.

Result (32 seeds): roundrobin/stalest/suspicion return **identical** numbers
32/32 (paired -5.2, W13/L18) — same remediation core, and systematic
coverage orders are return-equivalent. uniform_inv -18.6 (sd 83.7),
zero_res -19.7. Lancer is the best deployable ordering overall. Its
worst-8 seeds show +20 to +31 for the alternatives, but with sd ~84 the
post-hoc slice SE is ~30 — noise, not a scenario. Same for the guard
cells' per-seed wins (e.g. strict +46 on 7706): max over 4 arms x 32 seeds
= 128 draws at sd ~20, whose expected max (≈+47) matches the observed
+46 exactly. Selection noise, not opportunity. The only large gaps anywhere
are the privileged oracle's (coverage abandonment, not deployable).

Verdict: **no headroom in investigation ordering.** `mappo_guide2` frozen
as a failed learning experiment; no further training on this recipe.
Untested direction left standing (needs its own headroom test first):
response prioritization/coordination under finite red — every baseline
shares the same urgent rules, so that decision space was never compared.

## Shield margin sweep (4 parallel evals), 2026-10-05 — autonomy costs, bounded

Margin curve, 8 dev seeds each (point estimates, smoke labels):

| attacker | greedy (no shield) | margin 0.2 | margin 0.5 | margin 1.0 |
|---|---|---|---|---|
| discovery | -81.4 (75% overrides) | -4.6 (0.2% dev, 94% shielded) | +0.0 (96%) | +0.0 (98%) |
| finite | -399.6 (83% overrides) | -5.0 (0.1% dev, ~95%) | +0.0 (97%) | — |

Even a handful of this actor's overrides (2-4 per episode at margin 0.2)
cost ~5 points on both attackers — its judgment is bad even when its
margin is decisive, including the single -40 flip on finite 7701. Margin
0.5+ fully bounds at Lancer on both attackers. Conclusion: the shield
works as a safety net, but there is no margin setting where this actor
helps. Next improvement attempt must change what the actor learns (richer
critic input, value normalization, or reward shaping), not how much it is
trusted.

## Phase A decision attribution, 2026-10-05 — overrides are near-tie flips

`blue/analysis/deviation.py` vs `mappo_guide2/actor.th` on the 8 dev seeds
(discovery red): override rate **0.75**, spread across all agents and rising
over the episode (q1 752 -> q4 1067). Mean override margin only **0.094** —
the actor flips picks where combined scores are nearly tied. Picked vs
lancer rows differ mostly in `n_processes` (idx 1) and `n_connections`
(idx 8); history flags barely differ. Episode outcomes: helped 2/8 (7702
+12, 7705 +45), hurt 6/8 (worst 7629 -310); paired -81.4, reproducing the
eval smoke exactly. Reading: the actor re-ranks near-tied hosts on noisy
activity features and usually picks wrong — evidence for the Phase C
fallback (override only on decisive margins) rather than more training of
this recipe.

## Steps 5-7 (review plan), 2026-10-05 — pool, finite top-up, gate

Step 5: `scenario-pool-v1.json` committed — regimes {discovery, finite} x
dev seeds with result pointers, wrapper foundation-v3, eval block
7809–8200 with consumed sub-ranges (7801–7808, 8001–8008, 8201–8216)
excluded from any frozen prefix, held-out rule, belief-signal spec
(Blue-visible only; hidden labels and live LLM endpoints forbidden).
Step 4 recorded SKIPPED in-pool: no headroom found, no alternative skill
specified, no learned manager authorized.
Step 6 cross-scenario table (smoke labels; discovery heuristics 32 seeds,
everything else 8 dev seeds — seed sets differ, read columns separately):

| arm | discovery mean (paired vs lancer) | finite mean (paired) |
|---|---|---|
| lancer | -79.4 / -75.2 | -144.4 |
| roundrobin/stalest/suspicion (identical 32/32) | -84.6 (-5.2, W13/L18) | -151.8 (-7.4, sd 50, W6/L2) |
| uniform_inv | -98.0 (-18.6, sd 84) | -259.5 (-115, W0/L8) |
| zero_res sampling | -99.1 (-19.7) | -167.1 (-22.8, sd 80) |
| learned greedy (guide2) | -197.6 (-122.4) | ≈-544 (-399.6) |
| shield 0.2 / 0.5 / 1.0 | -4.6 / +0.0 / +0.0 | -5.0 / +0.0 / — |
| sleep / masked-random | -2266 / -220 | — |

Reading: under finite red the systematic-coverage triplet wins 6/8 seeds
yet loses on average (one -127 tail) — variance dominates, no systematic
edge. Uniform collapses everywhere (0/8 finite). Nothing deployable beats
Lancer on either regime; shield 0.5+ ties it on both.
Step 7: `docs/proposals/manager-gate-20261005.md` pre-registers the
primary (learned manager vs deployed unguarded Lancer), per-scenario
metrics, §4.2 decision rules, stop conditions, and a ban on
retro-attaching old runs to the gate.

## Steps 2-3 (review plan), 2026-10-05 — metrics verified, no detection headroom

Step 2a: the four onset cases already have tests and all pass
(`test_metric_semantics.py`, 23 passed, sim venv): pre-onset analysis
ignored (case5b), post-onset first detection exact (delay == 4, two
episodes), repeats keep earliest post-onset (reinfection distinct, case6),
never-detected censored never proxied (case3/3b/3c). No code change needed;
`ordering.py`'s setdefault columns stay fenced as legacy-invalid.
Step 2b: `docs/status/blue-timeline.md` reconstructs event order from git
timestamps + manifest dates; this log is labeled concatenated where order
is unrecoverable.
Step 3: mined matrix-a episode records (2714 lancer episodes): Lancer
misses observable detection in 988 (36%), but every deployable arm misses
~35% identically (guards 0.34-0.37; only the coverage-abandoning oracle
differs at 0.53). Misses are structural, not ordering-fixable. Combined
with the ordering hunt: **no demonstrated headroom in either dimension.**
Response prioritization under finite red remains untested (all baselines
share the urgent rules) — flagged as untested, not promised. No training
authorized by this result.

## Response-rule probe, 2026-10-05 — urgent rules are load-bearing, full stop

Last untested decision space: every baseline shares Lancer's urgent rules,
so two single-knob ablations were added as `OrderedPolicy` flags (defaults
preserve behavior exactly; parity tested in `test_response_variants.py`):
`no_restore_escalation` (always Remove, never Restore) and `no_verify`
(skip VERIFY re-analysis). Eval on finite-red 8 dev seeds, paired vs
Lancer (-144.4 mean):

- no_restore: catastrophic all 8 seeds (-1879 to -5032, mean ~-3570).
  The Restore escalation is load-bearing — Remove alone cannot clear
  privileged attackers and the defense collapses without it.
- no_verify: -168.8 mean, paired -24.4 (W2/L6, best +11). Verification
  pays; removing it costs ~24 points.

Verdict: response rules are essential as-is, not optional overhead.
Combined with the ordering and detection hunts: **no demonstrated headroom
in any Blue decision space tested.** Full stop on headroom hunting and on
training. Defended result stands: Lancer + margin-0.5 shield (ties Lancer,
never worse). Any future manager proposal must first name a concrete
failing decision with a better available action — none is currently known.

## Coordinator plan + Phase A close-out, 2026-10-05

Detailed plan committed at `docs/plans/coordinator-scripted-pool.md`:
MARL coordinator over a scripted scenario pool, Lancer fallback, gates
before every training step. Phase A re-verified just now:
`test_metric_semantics.py` 23/23 green (sim venv). Onset-case mapping:
pre-onset analysis ignored = case5b; post-onset first detection exact =
delay-4 test (two episodes); repeats keep earliest post-onset =
reinfection-distinct case6; never-detected censored never proxied =
case3/3b/3c. Chronology authority is `docs/status/blue-timeline.md`;
this log is concatenated where order is unrecoverable.

## Phase B weakness found, 2026-10-05 — agent-4 zones starved in every regime

Mined matrix-a episode records (2714 lancer episodes): detection-miss rate
by zone: admin 0.59, office 0.60, public_access 0.50 vs operational/
restricted zones 0.26-0.31. The three bad zones are all blue_agent_4's
(the 21-39-host overloaded agent). Crucially the pattern is invariant:
a4-miss ≈ 0.56-0.60 under EVERY deployable arm, guard, and scorer (only
the coverage-abandoning oracle differs, worse at 0.81). This is structural
capacity starvation, not a tunable ordering — and it is the specified
weakness: an alternative action exists (prioritize agent-4's sweep by
suspicion instead of lancer order, lancer everywhere else), testable as a
fixed skill. Proceeding to Phase D gate on this variant.

## Agent-4 suspicion skill gate, 2026-10-05 — exploratory positive, mechanism unconfirmed

Correction: the skill is agent-4 investigation reprioritization
(never/stalest-first sweep for agent_4, Lancer elsewhere), not preemptive
containment — Remove stays gated on CONFIRMED/VERIFY. Labeled as the
narrower experiment.
Reward (16 paired episodes, exploratory): discovery +3.4 (sd 41.5, W3/L5,
noise); finite +23.75 (sd 29.3, W5/L3, 95% CI ≈ [-0.8, +48.3] includes
zero — not a gate pass).
Detection review (corrected onset-aware metrics, finite 8 seeds): lancer
a4-miss 0.585 / other 0.323 / delay-median 19 vs a4susp 0.582 / 0.293 /
delay-median 26. Miss rate unchanged, delay slightly worse — the reward
gain does NOT come from detecting more. Note a4susp faced fewer compromise
episodes overall (484 vs 552), so red-schedule coupling may explain part
of the gap. Mechanism unconfirmed; keep exploratory until a larger paired
eval with CIs. No training launched; no RL gain demonstrated.

## 32-seed confirmation: skill gate FAILS, 2026-10-05

`blue/analysis/a4susp_confirm.py`, finite Red, all 32 dev seeds, measured
episodes (reward + compromise burden + onset-aware detection per seed),
mechanical gate (mean >= +5 AND 95% CI excludes zero, t_31 = 2.04):
paired **+0.44** (sd 72.5, CI [-25.7, +26.6]), W19/L13 — FAIL on both
criteria. The 8-seed +23.75 was noise. Detection on 32 seeds: skill
a4-miss 0.649 vs lancer 0.617, delay-median 26 vs 19 — reprioritization
does not fix the starvation it was built for. Per the plan: no manager
training authorized. The agent-4 suspicion skill joins the frozen list;
Lancer + shield stands.

## Mode-vs-regime matrix, 2026-10-05 — no mode clears the gate, stop before training

Frozen manifest first (`mode-regime-matrix-20261005.json`, committed
before results): lancer / a4susp / strict x discovery / finite, 8 dev
seeds, 48 cells. Mid-episode Red switching confirmed impossible (Red fixed
at `wrapper.py` construction); regimes vary per episode only.
Result: discovery/a4susp +3.4 CI[-31,+38]; discovery/strict -15.0;
finite/a4susp +23.8 CI[-0.7,+48.2]; finite/strict -0.2. Gate required
mean >= +5 with CI excluding zero in some regime — nothing clears it
(finite/a4susp closest, still crosses zero). Per the review plan: a
context router has nothing reliably worth selecting, so NO belief manager
and NO training. Regime-adaptation line ends here absent new regimes or
simulator support for within-episode switching.

## Deck Stage-2 featurizer check, 2026-10-05 — anomaly score as input was already tested

Deck Stage 2 ("Telemetry Featurizer -> Isolation Forest scoring -> POMDP
zone observation", role: encodes logs for MARL) already exists here as
`blue/core/obs_features.py` (10 Blue-visible features, shared contract for
risk model AND MAPPO input) + `blue/training/risk.py` (L2 logistic,
numpy-only, AUC 0.68 on 245k rows; sklearn absent so no literal IF).
Evidence `riskx*-20261002.json`, already evaluated 2026-10-02:
lancer_v2 -75.2 regression / -91.2 held-out vs rx_bonus (Lancer base +
risk*w) -186.2 / -251.1, rx_decay (risk only) -203.4 / -104.5. Adding a
learned per-host risk signal to the ordering is NOT untested — it collapses
return roughly as badly as every other suspicion-priority attempt
(oracle, a4susp). Consistent mechanism across all five attempts: chasing
"risky" hosts starves coverage, and coverage is what the native reward
pays for. NOT yet tested: risk score as an input FEATURE to the learned
actor (deck's actual Stage-2->Stage-3 wiring) under the margin-0.5 shield,
which is the only variant where chasing risky hosts cannot collapse
coverage. That remains the one untried combination.

## Risk-as-feature test (deck Stage2->3), 2026-10-05 — 5/8 seeds better, mean negative

`blue/training/risk_actor.py`: learned P(compromised) appended as a 15th
input column to the residual actor (NOT as the ordering - that already
failed). Teacher-at-init preserved by zeroing the new column; verified the
zero-head actor reproduces Lancer exactly before training. Pilot 4x4,
temp 0.5, dev seeds (returns tracked mappo_guide2 closely: -90.2/-79.2/-78.5
/-70.8, agree 1.00->0.54).

Eval (8 dev seeds, discovery, point estimates): shield-0.5 **+0.00**
CI[0,0] (identical to Lancer on all 8 - the fallback works). Greedy actor
-15.75 mean, CI[-76.1, +44.6] - but per-seed is bimodal: +25/+11/+8/+14/+37
on five seeds vs -25/-8/-188 on three (7703 collapses to -245). Net FAIL
against the +5 gate, and the variance is far worse than either previous
recipe. Read: the risk feature genuinely helps on most seeds; one collapse
destroys the mean. Not deployable as-is; a per-episode safety switch on the
risk column's own confidence is the obvious next probe. Recorded as
exploratory, no gate pass, RL gain still not demonstrated.

## Risk-actor confidence gate, 2026-10-05 — gate removes the tail, still net negative

Two corrections to the 7703 diagnostic (reviewer-caught, both mine):
(1) the "809/809 decisions disagree" line was a bug - the Counter compared
the AGENT ID to Lancer's host string, so it was always False; only the
636/809 = 0.79 pick-disagreement figure was valid. (2) the "mean risk
0.453" averaged proba over ALL candidates, not the chosen hosts, so it did
NOT show the actor selected false positives. Both claims withdrawn.

Calibration of the risk model on seed 7703 (1560 host-ticks, base rate
0.283, mean proba 0.454) - answers whether 0.5/0.7 are meaningful:

| proba bucket | n | actually compromised |
|---|---:|---:|
| 0.0-0.2 | 27 | 0.074 |
| 0.2-0.4 | 664 | 0.131 |
| 0.4-0.6 | 585 | 0.301 |
| 0.6-0.8 | 192 | 0.521 |
| 0.8-1.0 | 92 | 0.826 |

Monotone and usable: 0.8+ is 83% precise, 0.6-0.8 is 52%. The 0.4-0.6
mass (585 rows) is ~30% real - mostly noise, which is the band the actor
churns in.

Gate sweep (8 dev seeds, per-action gate on the pick's proba):
greedy -15.75 CI[-76.1,+44.6] 5/8 wins; **conf0.5 -2.50 CI[-12.9,+7.9]
4/8**; conf0.7 +0.00 CI[0,0] (never fires - the actor's pick is rarely
>=0.7, i.e. the residual is not simply following proba). The gate DOES
remove the catastrophe (7703: -245 -> -47, better than Lancer's -57) but
pays for it elsewhere (7640 -63 -> -85). Against the frozen +5 gate all
three variants FAIL. No fresh-seed confirmation is warranted because no
threshold passed on dev. Status: promising RL lead under test, NOT an RL
gain. Next probe if pursued: gate on the top-two proba GAP (precision of
the decision) rather than the absolute pick proba.

## Risk as TRAINING signal, 2026-10-05 — best result so far, still fails gate

Question: the risk model is useless as the decision rule and unsafe
ungated at eval - can it help during TRAINING instead? Yes. Filtering the
PPO buffer to informative decisions (`--train-min-proba 0.5`: execute
every decision, record for gradient only when the pick's proba >= 0.5)
concentrates gradient away from the 30%-real band. Trained rows 749-862 of
~2700 per iteration; KL rose 10x (0.015-0.020 vs 0.001-0.003), i.e. the
updates are now real.

Eval (8 dev seeds, paired vs Lancer):

| variant | mean |95% CI | wins | worst seed |
|---|---:|---|---:|---:|
| risk feature, unfiltered training | -15.75 | [-76.1, +44.6] | 5/8 | -188 |
| **risk feature, filtered training** | **+4.50** | [-22.9, +31.9] | 5/8 | **-44** |
| filtered training + proba-0.5 eval gate | -1.88 | [-14.4, +10.7] | 4/8 | -37 |

Training-time filtering moved the mean by +20.2 and shrank the worst seed
from -188 to -44: the catastrophe is gone and the actor is now slightly
ahead of Lancer on average. It still MISSES the pre-registered +5 gate
(+4.50, CI crosses zero), so no fresh-seed confirmation is due. This is the
strongest candidate so far and the answer to "can the featurizer help RL":
as a training signal yes, as a decision rule no.

## Premise check for the training filter, 2026-10-05 — holds, weaker than claimed

Reviewer-caught caveat: the "30% real / mostly noise" figure was measured
over ALL candidate hosts, not over the hosts the actor chose and PPO
learned from. Measured directly (privileged, diagnostic only) on 4 dev
seeds: precision of the actor's chosen hosts is 61%/36%/45%/31% at
proba>=0.5 versus 13%/7%/18%/15% below it. So the filter does concentrate
signal ~3-4x, but the kept set is still majority noise on 3 of 4 seeds,
which bounds what it can buy and explains +4.50 rather than more. Also
recorded: the filter biases the gradient (selected-experience update, not
standard PPO over the full buffer) and thresholds were chosen after
inspecting a collapse seed, so +4.50 stays exploratory. Plan for the
improvement path: `docs/plans/risk-actor-next.md`.

## Scripted Red recheck and task-modular architecture preparation (2026-10-24)

The Qwen event-time main comparison is paused on `blue/event-time-rl` at the
user's request. `main_mc_s0` (lambda 1.0, training RNG 0) has **7/12
iterations** durably checkpointed. The trainer and launcher were stopped after
iteration 7 completed; `checkpoint.pt`, `manifest.json`, and `actor.th` are
present, with no temporary checkpoint file. The restartable
`blue/training/event_time_main.sh` resumes this run from the saved optimizer
and RNG state, then continues the remaining runs. No final evaluation has run.

At the user's request, reran `blue/tests_blue/test_red_variants.py`: **3
passed**, including construction/stepping of both scripted `discovery` and
`finite` Red and the Sleep-Red sanity check. Also attempted the upstream
1,000-step FiniteStateRed regression at
`CybORG/Tests/test_cc4/test_heuristic_agents.py::test_issue_finite_state_agent`;
pytest could not collect that directory because its `conftest.py` imports
optional `ray`, absent from this training venv. No dependency was installed.

Architecture prep is a draft, not a new training run:
`docs/proposals/blue-task-modular-architecture-20261024.md`. It separates
host/topology representation, own-action outcome memory, (interface-gated)
teammate-message attention, and centralized counterfactual credit. The first
comparison proposed is current `SetActor` vs a small masked host-attention
encoder, with the strict guard, action scope, reward, credit method and budget
held fixed. The message channel is currently absent, so no communication model
can be fairly compared until an explicit Blue message interface exists. Do
do not start architecture training before the ten-run event-time comparison
resumes, finishes, and is analyzed so its credit target can be frozen.

## Architecture comparison implementation prep, 2026-10-25

Per the user's direction, Qwen's long-running event-time comparison is left for
Kaggle cloud execution. The local `blue/event-time-rl` worktree has no Qwen
trainer running; its restartable checkpoint remains at 7/12 iterations of the
first run. No Kaggle transfer or cloud job was launched from this worktree.

Prepared a separate candidate actor at
`blue/harness/attention_actor.py`: one masked self-attention block over valid
Analyse candidates, using the existing Blue-visible candidate features and
heuristic base scores. It implements the same residual-scoring API as
`SetActor` without changing the frozen Qwen actor or its runner. At the
proposed settings it has 18,649 parameters versus 19,009 for SetActor, and
starts with zero residual. Targeted tests for teacher-mixture parity,
equivariance, invalid-candidate masking, gradients, and empty sets pass. The architecture proposal now fixes
the first contrast and comparison controls; it also records that a separate
episode-level discovery/finite Red factory is needed because the frozen Qwen
runner only accepts LLM/Finite.

Validation run on 2026-10-25: `test_attention_actor.py` and
`test_red_variants.py` — **8 passed**. `git diff --check` passed. No training
or Qwen code was run. Next: build a separate comparison runner that supports
balanced episode-level discovery/finite sampling and both actor factories;
freeze credit assignment only after Kaggle finishes and reports the Qwen
comparison. Then preregister fresh seeds and run the small pilot before any
confirmation block.


## Architecture pilot and Qwen cloud transfer, 2026-10-25

The user directed us to move the paused Qwen comparison to Kaggle, implement
the architecture comparison runner, and run it without blocking on Qwen. The
local Qwen checkpoint remains unchanged at 7/12 iterations in `main_mc_s0`;
it was packaged into a private Kaggle dataset. Kaggle kernel v5 reached training
but failed its frozen model identity check because it installed latest Ollama,
not the required 0.40.0. Kernel v7 is now running with the official Ollama
v0.40.0 Linux release archive pinned by SHA256 and a model identity probe.
No resumed Qwen training result is available yet; poll
`souravsreekumar02/cyberally-qwen-event-time-rl-resume`.

Implemented `blue/training/architecture_compare.py` and
`blue/training/architecture_pilot.sh`; the runner compares the existing
SetActor against a candidate-set self-attention actor on balanced Discovery and
Finite episodes, same strict Lancer comparator, and two training RNGs. The
attention actor consumes the complete redesign feature vector, starts at zero
residual, and has 19,027 parameters versus 19,009 for SetActor. The first
attention attempt exposed a feature-dimension mismatch; corrected it, reran the
attention arms, and preserved the failed partial directory separately.

The pilot completed (2 training RNGs per architecture, 2 evaluation seeds per
Red type). Descriptive learned-minus-Lancer mean differences: SetActor
Discovery +6.75 / Finite -33.50; attention Discovery -1.00 / Finite -9.00.
The eval seeds are shared across runs and this sample is too small to rank
architectures or claim improvement. Detailed values are in the ignored result
artifact `blue/results/architecture_cmp_v1/summary.json`; per-run reports and
checkpoints remain under that results directory. Targeted tests:
`test_attention_actor.py` + `test_red_variants.py`, **8 passed**; pilot launcher
exited 0 after all four eval reports were written.

Next: retrieve Kaggle v7 logs. If the exact Ollama/model identity checks pass,
let the frozen Qwen launcher resume and later download its result artifact for
analysis. If the identity still differs, inspect the printed actual model
digest and stop rather than silently changing the freeze. Architecture next step
is to use the pilot only to refine a preregistered, larger comparison; do not
open confirmation seeds from these outcomes.

Kaggle check, 2026-10-25 18:11 local: authenticated Kaggle CLI reports
`souravsreekumar02/cyberally-qwen-event-time-rl-resume` as `RUNNING`. The
current pulled kernel source includes the exact Ollama 0.40.0/model checks,
adds both repository and CybORG paths to `PYTHONPATH`, and invokes the frozen
launcher to resume `main_mc_s0` at iteration 8/12 before proceeding through
remaining arms. `kaggle kernels output` returned no artifacts while the job is
running, so current training iteration and fresh logs cannot be verified yet.

Poll at 2026-10-25 18:40 local: Kaggle still reports `RUNNING`; output download
still returns no artifacts. Kaggle's listing retains lastRunTime 09:24 UTC, but
the status API provides no reliable completion ETA or live progress. Locally,
the gate ablation has completed all RNG 0 training/evaluations. RNG 1 is at
SetActor 4/6 iterations and fixed/hybrid 3/6; all three training workers remain
active. RNG 1 evaluations are pending; estimated local completion is about
50–65 minutes from this poll. RNG 0 paired evaluation means favor fixed blend
over untrained by +8.1 Discovery / +10.0 Finite, but medians are +0.5 / 0 and
win counts 8/16 / 7/16. The learned gate is +4.3 / −14.8 by mean with medians
−1.5 / −4.5. This is one training RNG and the fixed-blend means are tail
sensitive, so the screen remains inconclusive until RNG 1 finishes.

## Situation-routed hybrid longer run, 2026-10-25

The next architecture uses both candidate mechanisms through a learned global
state gate: `g(s)` blends SetActor and candidate-attention residual scores for
each decision state. The gate sees masked mean/max candidate evidence, Lancer
score mean/spread, and candidate count. At initialization it is 0.5 and both
branches emit zero residual; during training the gate and both branches update
through the existing MAPPO loss. Evaluation records the attention-branch gate
weight per free decision.

Frozen protocol: 2 training RNGs, 6 iterations each, 4 balanced 400-tick
Discovery/Finite episodes per iteration (24 unique training environment seeds
per RNG; 48 total); 8 held-out evaluation seeds per regime (16 total), with
strict Lancer and untrained-hybrid controls. Seed audit cleared 8253–8300 for
training and 8401–8416 for evaluation. Primary comparison is paired native
return against strict Lancer within each Red regime; the two-RNG study remains
descriptive and cannot open confirmation seeds. Preregistration is
`docs/proposals/blue-routed-hybrid-architecture-20261025.md`.

Implementation: `blue/harness/routed_hybrid_actor.py`, plus `hybrid` support in
`blue/training/architecture_compare.py` and restartable
`blue/training/architecture_hybrid_long.sh`. A synthetic forward/backward and
gate-capture smoke passed. The full two-RNG training/evaluation run has now
completed: 6/6 iterations per RNG, 16 evaluation seeds in each of Discovery
and Finite per RNG. This is twice the 8-per-regime count in the frozen proposal;
the evaluator iterated over all 16 seeds in both regimes. No seed IDs beyond
the audited 8401–8416 block were used. Kaggle Qwen transfer is also active at
kernel v8 after adding the repository's CybORG path to the exact-runtime/model
identity probe; no Qwen resume outcome is confirmed yet.

Completed hybrid paired summaries (means are native-return differences):

| RNG / Red | learned − Lancer | learned − untrained hybrid | median / wins for learned − untrained |
|---|---:|---:|---:|
| 0 / Discovery | +11.4 | +12.1 | +6.5 / 10 of 16 |
| 1 / Discovery | +1.6 | +8.9 | +2.5 / 8 of 16 |
| 0 / Finite | +31.6 | +14.6 | +9.5 / 10 of 16 |
| 1 / Finite | +39.9 | +9.2 | +1.0 / 9 of 16 |

Pooled across 64 seed/RNG/regime rows, learned-minus-untrained mean is +11.2,
median +5.5, IQM +6.7, with 37/64 wins. These 64 rows are not 64 independent
training runs: there are only two trained RNGs. Large learned-minus-Lancer
gains include stochastic-control jackpots; e.g. Finite seed 8407 under RNG 1
returned -543 for Lancer, -128 for untrained hybrid and -127 for learned
hybrid. Gate capture also shows strong RNG dependence: attention-weight means
are about 0.60 for RNG 0 and 0.08 for RNG 1, but nearly unchanged between Red
regimes within each RNG. Thus the gate did not demonstrate a reproducible
Discovery/Finite routing distinction. Raw reports and gate captures are in
ignored `blue/results/architecture_hybrid_long_v1/evaluations/`.

## Value-aware router follow-up plan, 2026-10-25

Added proposed plan `docs/proposals/blue-value-aware-router-experiment-20261025.md`.
It compares SetActor PPO with a categorical value-aware mixture over SetActor,
candidate attention, and the fixed Lancer prior; it adds a branch-conditioned
team critic and a three-head uncertainty estimate. The plan requires finishing
the current hybrid run first, implementing and testing a separate runner,
re-auditing candidate seeds, and treating the two-RNG screen as descriptive.
Candidate seed blocks 8465–8480 (train) and 8417–8432 (development) currently
pass `seed_audit --check`; re-run the audit before freezing because reservations
can change. Primary literature is cited in the plan; uncertainty-aware routing
is explicitly marked as a proposed adaptation, not an established CAGE4 result.

The complete hybrid results above changed the sequence: before implementing the
larger value-aware router, first isolate whether an adaptive gate helps. Compare
SetActor, a fixed 0.5 SetActor/attention blend, and the learned state gate under
the same PPO budget. Treat learned-minus-untrained hybrid as a required effect
alongside learned-minus-Lancer. Inspect gate use and branch score disagreement;
do not add a gate-balance penalty simply to force attention usage.

**Superseded progress note (2026-10-25 15:31 local):** this snapshot predates
completion of RNG 1 and the final evaluations. The completed results and actual
16-seed-per-regime count are recorded above.

## Gate utility ablation (2026-10-25, complete)

The completed run is under `blue/results/architecture_gate_ablation_v1/`.
Frozen plan and source hashes: `docs/proposals/blue-gate-ablation-experiment-20261025.md`
and `docs/proposals/manifests/blue-gate-ablation-20261025-frozen.json`. It used
three arms (SetActor, fixed 0.5 SetActor/attention blend, learned gate), two
training RNGs, 6 iterations × 4 balanced 400-tick episodes per RNG, and paired
train seeds 8465–8480 / development seeds 8417–8432. All training and
evaluation cells completed. Focused tests passed: 6 passed in
`test_attention_actor.py`; runner compile/syntax and `git diff --check` passed.

Paired analysis: `blue/results/architecture_gate_ablation_v1/analysis.json`.
Learned gate minus fixed blend macro mean is −11.7 native return (−14.25 for
RNG 0, −9.13 for RNG 1); its mean difference is negative in both Red regimes
and both training RNGs. Fixed blend minus its untrained control macro mean is
+9.8, with per-RNG macro means +9.03 and +10.56; medians are smaller, so retain
a tail-sensitivity caveat. Fixed blend minus strict Lancer macro mean is +12.2,
positive in both RNGs. Only two trained RNGs were evaluated, so this remains a
descriptive screen, not confirmation of a robust RL improvement.

The learned gate's episode-average attention weight was about 0.659 for RNG 0
and 0.500 for RNG 1, nearly unchanged across Red regimes; within-episode gate
standard deviation was about 0.001. The gate behaved almost like a
training-seed-dependent constant. Full gate traces and branch-score
disagreement/context were not persisted, so situation-specific routing was
not demonstrated. Do not add a gate-balance penalty; the next step is either
retain fixed blend as an RL lead and confirm it with more RNGs, or instrument
branch disagreement before designing another adaptive router.

The Kaggle Qwen kernel
`souravsreekumar02/cyberally-qwen-event-time-rl-resume` reports `COMPLETE`.
Its archive is downloaded to ignored
`blue/results/event_time_rl/kaggle_output/qwen_eventtime_results.tar.gz` and
extracted under `.../kaggle_output/extracted/event_time_rl/`; the archive SHA256
matches the kernel log. Five GAE runs (`lambda=0.9`) averaged -162.8 training
return per episode, versus -165.6 for five Monte Carlo runs (`lambda=1.0`); all
reported 1.0 training coverage. The archive contains no held-out evaluations,
so this is not evidence of generalization or a confirmed GAE advantage. The
reference-KL policy screen below keeps `lambda=1.0` to isolate its policy-update
change.

## Persistent-reference policy screen (2026-10-25)

Frozen protocol and exact local source hashes:
`docs/proposals/manifests/blue-reference-kl-policy-screen-20261025-frozen.json`.
The experiment compares existing PPO against the same fixed 0.5 SetActor /
attention policy with an additional persistent `0.1 * KL(reference || current)`
penalty to the frozen zero-residual Lancer-mixture distribution. Both arms keep
the existing PPO KL stop and Lancer anchor. Training uses two RNGs, six updates
per run, 24 balanced 400-tick episodes per RNG, and identical development
seeds 7746–7753 across Discovery and Finite Red. The seed audit cleared
7730–7753 immediately before freeze. This two-RNG screen is descriptive only.

The implementation is in `blue/harness/learning.py`, with the run and analysis
entry points `blue/training/policy_reference_screen.sh` and
`blue/training/policy_reference_analysis.py`. Verified-remediation counts are
not available from the current evaluation harness and will not be inferred from
requested actions. Results are pending.

**Execution correction:** the first local launcher used the CPU-only PyTorch
build. It was stopped after three PPO seed-7730/7731/7732 episodes, before an
update or checkpoint; the partial cell is marked aborted in ignored
`blue/results/policy_reference_kl_v1/models/ppo_s0/manifest.json`. Per the
standing GPU requirement, v2 uses a separate CUDA-enabled Python environment
and a fresh audited block 7754–7777. Protocol and source hashes are in
`docs/proposals/manifests/blue-reference-kl-policy-screen-gpu-v2-20261025-frozen.json`.
The synthetic PPO GPU update and a short policy rollout passed. The GPU rerun
is active in `blue/results/policy_reference_kl_v2_gpu/screen.log`; its first
training episode completed on seed 7754. Initial `nvidia-smi` sample showed 8%
GPU use and 234 MiB allocated; the CybORG simulator remains CPU-bound.
PPO RNG 0 iteration 1 has now completed (four episodes, mean return -117.5,
measured PPO KL 0.00223, no early stop). Critic explained variance is 0.003
after this first update and will be monitored. Based on ~28 seconds per episode,
the full four-cell train/evaluate sequence is estimated at about 2.25 hours.

Execution note for the hybrid evaluation: `architecture_compare.evaluate()`
loops over every supplied `--eval-seeds` value under each Red regime. The long
launcher therefore evaluates all 16 preselected seeds (8401–8416) for
Discovery and again for Finite, rather than splitting them into 8 per regime
as the proposal intended. This was noticed after the first 11 Discovery pairs
had printed. No seed was added or selected based on returns; the actual run is
more extensive (16 seeds per regime per training RNG), and reports will use
that actual count. Treat it as an evaluation-budget deviation, not as the
original 8-per-regime protocol.

## Closed-loop LLM candidate evolution (2026-12-30, in progress)

Branch `blue/closed-loop-llm-kaggle-plan` adds an offline, local-Ollama
candidate proposer to the CAGE4 closed-loop driver. `loop_eval/llm_candidates.py`
constrains each proposal with a strict JSON schema (architecture, training RNG,
iterations, even episodes/iteration, steps, bounded notes), validates bounds
and rejects unexpected/duplicate fields, and logs every request to
`llm_calls.jsonl` (model/digest, Ollama version, prompt/response hashes, usage,
accept/reject reason). Accepted candidates drive real
`blue.training.architecture_compare` train/eval commands; the driver keeps
control of seeds, paths and carry-forward initialization, and only held-out
gates can promote a candidate. The driver now also supports `--device
cpu|cuda` and `--seed-hold-generations N` so generations can reuse a fixed
training/eval block for several generations before shifting seeds.

Tests: `loop_eval/tests` 66 passed, 1 skipped. Local Ollama dry-run with
`qwen2.5:3b` accepted 2/2 valid candidates and showed their parameters in the
actual train/eval commands. Local real tiny run (1 generation × 1 candidate,
1 iter × 2 eps × 40 steps) accepted the Ollama proposal and completed real
CAGE4 train/eval; gate rejected (new-suite mean 0.0, CI [−0.75, 0.75]).

Kaggle `souravsreekumar02/cyberally-closed-loop-llm-real`: v2 (deterministic
provider, no LLM) completed and both generations were rejected by the gate
(gen-1 new mean −9.75, CI [−35.25, 9.5]; gen-2 new mean −13.5, CI
[−35.25, −1.75], old regression −11.5). v3 failed on missing `zstd`; v4 pulled
`qwen2.5:3b` but its `/api/tags` readiness check only read `name` while newer
Ollama may return `model`. v5 detected Tesla T4 CUDA and pulled `qwen2.5:3b`,
but `/api/tags` was empty after pull with the custom `OLLAMA_MODELS` path, so
setup exited before training. v6 removes the custom model-dir override, adds
raw tag/list/store diagnostics and a direct `/api/chat` smoke test before
training, and falls back to `/api/show` in the candidate client when
`/api/tags` omits a working local model. v6 uses 4 generations × 3 candidates,
`--device cuda`, `--seed-hold-generations 2`, and LLM bounds `iters<=4`,
`eps_per_iter<=2`, `steps<=200`. No LLM candidate has been promoted; do not
claim a proven self-evolving winner.
