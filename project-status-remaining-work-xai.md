# Cyberally — Full Status, Remaining Work, and XAI

*Compiled from `Final_Review _Phase_1.pdf` (Final Review / Interim Evaluation, Oct 2026),
`Project_phase_3_report.pdf` (Phase I report), `docs/reviews/phase-one-final-review-analysis.md`,
`docs/current-state.md`, `docs/implementation-plan.md`, `docs/status/*`, and verified on this
machine (`phase-one-final-review` branch; full test suite **442 passed, 9 skipped**; dashboard
serving at `http://127.0.0.1:8765`; 142 bundled models; `.venv-train` Python 3.12.16 +
torch 2.2.0 CPU + scikit-learn 1.7.2 + vendored EPyMARL).*

---

## 1. Project idea (from uploaded review + report)

**Project:** *Self-Evolving AI Cyber Range for SOC Automation* (shared student project, Oct 2026).

**Problem:** SOCs are overwhelmed by false-positive alerts ("alert fatigue") and slow responses
to real threats. Traditional inflexible if-then / SOAR rules cannot handle non-linear or
evolving attacks.

**Motivation:** repeatable attack + defense experiments in a safe isolated sandbox before
trusting SOC automation on operational networks.

**Target users:** SOC researchers, cyber-defense students, security teams evaluating response policies.

### Objectives (all four are aspirational; not all are met)
1. **Isolated multi-zone containerized cyber range** with strict network egress controls
   (Docker/K8s; currently **CAGE4 simulator only**).
2. **LLM-driven Red team** for multistage exploit chaining + dynamic mutation
   (currently **bounded LLM planner + tactical executor** over native CAGE4 actions; no payload
   mutation / "zero-day"; separate OWASP-inspired **Juice Shop toy** simulator; no real app or
   CAGE4 bridge).
3. **Decentralized Blue MARL** for subsecond, cooperative zone containment
   (currently **five-agent CAGE4 policy research** with centralized-critic / local-observation
   (CTDE), incl. MAPPO; **no robust learned win**; no real-time containment; no inter-agent
   messaging; no demonstrated cooperation; no subsecond claim).
4. **Adversarial closed-loop retraining** + **LLM reasoning auditor** + **SIEM export**
   (**SIEM-style audit NDJSON export** exists on `phase-one-final-review`; **closed loop**,
   **reasoning auditor**, real **SIEM**, MITRE mapping, real telemetry not built; **XAI** absent).

### Scope today
Local CybORG/CAGE4 Enterprise; 5 native Blue agents; scripted Red (DiscoveryFSRed, FiniteStateRed);
planner-driven **LLM Red** (report §3.2.5 says **Llama 3.1 8B**; uploaded Final Review says
**Fixed Qwen 2.5 3B** planner + executor; repo dashboard default **Qwen 2.5 3B**; Ollama
`/api/chat`; model identity differs per study); background Green; Blue-visible observations only;
privileged truth evaluation-only. Uploaded Phase-1 documents describe a static HTML/CSS/JS /
no-backend-API prototype; repo status says that is **superseded by `phase-one-final-review`**:
API-backed React + Tailwind + Vite dashboard.

### Implemented dashboard (current branch)
- Frontend `frontend/` → `frontend/dist`; server `blue/dashboard_server.py`; loopback only; port 8765.
- API: `GET /api/state`, `/api/blue-view`, `/api/models`, `/api/export`;
  `POST /api/start`, `/api/control`, `/api/stop`.
- Zone-aware interactive host graph; pending/recent **Remove (orange) / Restore (green) /
  Analyse (purple)**; topology; compact Blue + Red traces; reward-over-steps chart; speed control;
  Logs page; analyst page; per-host `pending_action`, `last_action`, `last_result`;
  evidence + freshness; legal-action masks; reward-over-steps; SIEM NDJSON **audit export**
  (not real telemetry); optional capped LLM Red; per-artifact actor/scorer SHA-256 hashes.
- Bundled `blue/assets/dashboard-models.zip` (~43 MB): **142** options = 137 `agent.th` checkpoints
  + verified `reference_s0` SetActor pilot + `main32` risk+novelty PPO actor +
  3 `architecture_gate_ablation_v1` retrains; seven-entry candidate shortlist + family groups.
- Blue actions per CAGE4: **Analyse / Remove / Restore** per host + **Monitor / Sleep**;
  no zone-level traffic blocking; Remove success ≠ host clean; verified clearance tracked separately.

---

## 2. Full outcome so far (honest status)

### CAGE4 Blue harness + evaluation infrastructure (complete, verified)
- Seeded joint reset; shared world per episode; per-agent host bounds **17 / 17 / 17 / 17 / 51**
  (agents 0–3 one subnet each; agent 4 = public_access + admin + office); per-agent widths;
  host zone mapping; observation alignment + padding; evidence + freshness (`evidence_age`);
  observation vs. evidence masks separated; **validity masks** separate from **policy restrictions**;
  pending-action lock (one action per agent; durations Analyse 2 / Remove 3 / Restore 5; forced Sleep);
  pending-action attribution correct; remediation → VERIFY; action **completion** vs. **verified
  remediation** vs. privileged truth distinguished; Remove no longer falsely marks clean;
  reward channel separate; native reward is the only score; response rules; **coverage (age) guard
  (age-80)**; **Remove/Restore** + Analyse; regression tests; upstream `cage-challenge-4/CybORG`
  unmodified.
- **Per-agent action-space scaffolding** (`per_agent_bounds=True`): 53/53/53/53/155 actions,
  obs 170×4 + 510, critic state 1190; legacy 155 / 510 / 2550 configs keep working; consumer
  migration + global-default removal **not** done.
- **Policy harness**: risk scorer (Histogram Gradient Boosting, HGB; logistic comparison),
  optional novelty; MAPPO ranking of legal investigation targets; layered policy
  (response rules + coverage guard + MAPPO); traces + manifests + artifact provenance + seed lists;
  fixed horizon 400; paired 95% CIs; **training RNG as unit**; **predeclared gain gate**
  (positive lower bound vs. Lancer + coverage guard); **never merge** results across Red policy /
  seeds / horizons.
- **Blue-visible-only** discipline audited; no privileged state in actor/mask/scorer;
  evaluation-only labels (`TrueStateWrapper` path documented; broken upstream helper; correct call
  `env.env.get_true_state(env.env.INFO_DICT['True']).data`); `_compromised_set()` reward shaping
  is explicitly not policy input; shaping scaffolding must ablate.

### Baselines
- **Rule-based:** round-robin, **Lancer / age-80**, `hybrid_lancer_v2`, Sleep, masked-random.
- **Best consistent baseline:** **Lancer / age-80** (repo: "dependable scripted baseline";
  historical numbers vs. controlled main32 numbers are *not* interchangeable).
- Historical: round-robin −93.5 ± 27.8 (regression) / −85.1 ± 46.1 (held-out); Lancer ~−79.91;
  `hybrid_lancer_v2` −75.2 / −91.2; attention-1 distill ~−85.5 / −93.9; Sleep much worse.
- Simulator measured: joint step ~44 ms; reset ~0.19 s; 400-step ~18 s; ~41% steps nonzero reward;
  first reward ~135; phases (134,133,133); ~69% agent-ticks forced Sleep (pending lockout;
  policy-dependent; remediation coverage per sweep, not raw rate, is what matters); observation
  mostly padding/zeros; no Blue-visible compromise signal before scan; `Analyse` is evidence
  channel; end `terminated=True` at `steps-1`; `truncated` not firing.

### Learned policies tried
BC / distillation; PPO; MAPPO; risk + novelty; coverage-guard ablations; JSRL; GAE / MC;
offline **IQL**; **RvS**; AWDC; learned state gate; **SetActor**; **attention models**;
**BC→PPO warmup**; KL-to-teacher hooks (repo patches; KL-anchored PPO *unlocked*, not proven);
**EPyMARL MAPPO** etc. 142 checkpoints available in dashboard; artifact provenance recorded.

**Current reading:**
- **Predeclared primary criterion (main32, Discovery Red): NOT met.** All three intervals cross
  zero; none beats both Lancer + coverage guard. Controls: Lancer −79.91; coverage −78.22;
  masked −245; Sleep −2267; earlier RL etc.
- **Best learned lead:** **SetActor + candidate-attention blend**, **fixed 0.5**; +12.2 vs. Lancer
  in small test; +12.2 vs. learned gate; independent-seed confirmation **not** done.
- **Coverage guard:** prevents a real learned failure (investigation concentration). LLM-Red
  3-seed pilot: Lancer −670.7; actor no guard −1333.7; same actor + guard −557.7; guard-vs-
  unguarded +776 CI [221.6,1330.4]; guarded-vs-Lancer crosses zero. 24-seed suggestive
  Lancer −637.3; guarded actor −516.7; **+120.6 CI [+1.4,+239.8]; 16/24**; **source-caveat**
  (rows 0–42 used lost uncommitted evaluator; rows 43–47 committed); one checkpoint; one
  training seed; **clean 48-episode re-run** needed. Guard buys freshness in one screen, not
  coverage; no return benefit in main32 32-seed.
- **Conclusion (report + repo):** robust learned Blue policy **not yet established**; Lancer
  remains baseline; **learned lead exists but not confirmed**; no claim LLM Red payload mutation,
  exploit chaining, evolving attacker, real zero-day, real-world containment, sub-100ms,
  sub-5s, >90% FP reduction, full enterprise SIEM, completed closed-loop evolution.

### Detector finding
- **HGB PR-AUC 0.728 vs. logistic 0.631** on reused development episodes; paired +0.097
  CI [+0.069,+0.125]; **better ranking shown; defensive return NOT shown.**
- Policy risk-input −81.21 vs. zero-input −74.59; CI crosses zero; risk-input vs. Lancer,
  risk-novelty etc. crosses zero. Novelty PR-AUC 0.251 vs. prevalence 0.241. Threshold and
  FP denominator (per host-step / alert / incident); fresh scenarios + attack regimes needed;
  real telemetry dataset + producer needed. `blue_iforest_*` historical broken
  (hardcoded `/home/sourav/...`); Isolation Forest experimental; no active LOF.

### Red
- Native scripted: DiscoveryFSRed / Discovery; FiniteStateRed / Finite.
- Red-only adapter (separate branch `red/strategy-adapter` + repo status): versioned config;
  parity; reset; tests; no Blue/simulator changes; no payload mutation. 
- **LLM Red** (`red/planned_agent.py`, `red/llm_agent.py`, `red/blue_env.py`; `CC4LLMEnv`):
  observation-only planner; bounded `goal` + optional `focus`; validated against current native
  action space; persistent tactical executor; observed-decoy exclusion; persistent native
knowledge; full memory reset; per-agent + per-episode plan quotas; pending handling; failed
planning keeps prior plan; no DiscoveryFSRed fallback. **Model identity differs per study:**
report §3.2.5 says **Llama 3.1 8B**; uploaded Final Review says **Fixed Qwen 2.5 3B**;
repo dashboard default **Qwen 2.5 3B**; all local Ollama; no claim model/prompt are
universally identical.
- 3-seed LLM Red strength vs. fixed Blue: LLM −680; DiscoveryFSRed −55ish/−72 variants;
  tactical-only −113. LLM Red caused more mission damage on tested seeds; **not** proof of
  universal strongest; no strategy-switching demonstrated; planning latency seconds, not
  defender latency. Separate `origin/environment/owasp-juice-shop`, `blue/telemetry-schema`,
  `ml-anomaly-scoring`, `blue/llmred-fresh24`, `blue/finite-red-check`, etc. unmerged.

### SIEM / audit (currently partial)
- Dashboard episode audit trail → **SIEM NDJSON** (Elasticsearch `_bulk`-style); simulator
  actions + Blue-visible evidence + results; not real sensor/simulator telemetry.
- Structured traces / JSONL / JSON / YAML artifacts + manifests; **no** full incident schema;
  no correlation of IPs / hashes / credentials / affected machines into attack vectors; no
  incident summaries; no validated MITRE ATT&CK trail; no connected enterprise SIEM;
  no independent LLM reasoning auditor; no alerting pipeline.
- Step-based investigation/detection delays + censored cases partially implemented
  (`blue/analysis/metrics.py`, `recorder.py`, `deviation.py`); no real wall-clock mapping;
  no verified-clearance + reinfection + service-impact metrics; no false-positive denominator
  agreed; no operational alert stream.

### XAI / explainability (not implemented)
- Acronym **XAI does not appear** in uploaded docs or repo. Nearest stated intents:
  **LLM reasoning auditor**; abstract "audits reasoning"; **SIEM export + audit trail**;
  repo tracked **"LLM reasoning auditor, validated MITRE ATT&CK trail, enterprise SIEM"**;
  planned **"Add an LLM auditor only after evidence trail is reliable."**
- Scaffolding only: per-decision `pending_action` / `last_action` / `last_result`; Blue-visible
  evidence + freshness; masks; risk/novelty scores; coverage-guard reasoning; Red planner
  `goal`/`focus`/`plan_status`; analyst page; logs; `blue/analysis/deviation.py`
  (**decision attribution** for offline MAPPO research, not end-user XAI); LLM Red trace
  (validated goal + optional focus + native action + plan status + latency).
- Repo explicitly warns: **"An LLM explanation is not itself evidence of a correct
  remediation."** / **"An LLM explanation is not proof of a correct decision."**
- **Conclusion:** XAI must still be implemented; it belongs in Remaining Work; current
  objective only promises a reasoning auditor. End users need to understand *what happened,
  why actions were taken, what was verified, what remains, residual risk, and whether trust
  is warranted* — accuracy alone is insufficient.

### Environment / runtime (this machine + repo)
- **Corrected + extended repo applied** (uncommitted): `dashboard_server.py` `_build_policy` +
  error cleanup + JSON 500; `remote_train.py` `shutil.rmtree`, `LATEST_ITER`; test portability;
  EPyMARL `ppo-warmup` + `ppo-kl-teacher` repo patches; vendored EPyMARL linked into venv.
- Currently runnable: `.venv-train` Python 3.12.16 + `torch==2.2.0` CPU + `scikit-learn==1.7.2`
  + `numpy 1.26.4`, `gym`, `gymnasium`, `pettingzoo`, `networkx`, `prettytable`, `PyYAML`,
  `pygame`, `pytest`, `pytest-mock`, `joblib`, `threadpoolctl`, `EPyMARL`; `scikit-learn`
  scorer; no `ray`, `vmas`, `torch_geometric`, real telemetry, Docker range.
- **Pinning not currently complete.** Agreed target **Python 3.10** not installed. Original
  report says main32 Python 3.11.16 + NumPy 1.26.4 + SciPy 1.12.0 + Torch 2.2.0 + sklearn 1.7.2;
  repo status mentions `.venv-train` torch `2.14.1+cpu`, `environment/requirements-*`;
  actual validated pin on this machine = **`torch==2.2.0`**. Conflicts to reconcile.
  User instruction: install heavyweight dependencies **only in virtual env**; disk space concerns.
- Full test verification on this machine after fixes:
  `blue/tests_blue red/tests` → **442 passed, 9 skipped, 1 warning** (skips incl. POSIX `fork`,
  `bash`, Windows case, pre-existing rvs checkpoint; warning e.g. optional VMAS absent).
  Suite must not be weakened; provenance kept; checks run against real code.

---

## 3. Remaining work — what still needs to be done

### A. Required by uploaded documents (own "Remaining Work" + schedule + conclusion)

1. **Juice Shop / cyber-range.**
   - *Either* deliver **isolated real OWASP Juice Shop** (+ DVWA per original Zeroth claims)
     with **tested CAGE4 bridge**: time/reset ownership; Red actions; Blue-visible logs;
     rewards; scenario factory; observation/action contract; reset; seeds; replay; artifact
     manifest; no external targets; no real network attacks; *or* explicitly **relabel as toy**.
   - **Fix observation leakage** (toy currently exposes true state); **fix seed/reset**;
     separate Blue-visible vs. privileged; verified outcomes.
   - **Containerization**: Docker range; multi-zone; pinned image; network policy; denied egress
     tests; reset isolation; bandwidth-limited links; threat boundary; air-gap verification;
     service impact. Keep vulnerable targets isolated; avoid dual-homed external restore.
   - Repo: separate unmerged `environment/owasp-juice-shop`; OWASP-inspired toy only; review
     says separate safe integration; CAGE4 checkpoint won't control web app; needs adapter +
     fresh evaluation.

2. **Red evolution cycle (closed-loop adversarial retraining).**
   - Runnable **versioned** cycle: **candidate generation → selection → Blue retraining →
     manifests**; **fresh on-policy rollouts**; collect against old + new scenarios; don't
     naively replay off-policy transitions for PPO; evaluate **new-only vs. mixture**;
     **new + old suites**; **retention**; **promote / reject**; stop-rules; source commit;
     config; preprocessing version; artifact hash; seed lists; Red + Blue versioning;
     no claim "checkpoint creation = co-evolution."
   - **Self-evolving scope:** LLM Red dynamic exploit chaining + payload mutation + lateral
     pivoting + strategy variation (currently absent); replayable Red strategy/config variants;
     scenario pool; Red difficulty calibration; Green rates/durations hooks; no real zero-day;
     no external targets; evaluation on fresh held-out variants; "attack-strategy
     generalization" not zero-day discovery.
   - **Blue retraining under evolving Red:** retrain with **coverage guard active during
     training** (currently `risk_actor.py guard=False`; `--sweep-guard` evaluation-only);
     **retrained/guard honesty**; **fresh seed block**; development vs. reserved seeds; don't
     touch protected blocks; paired comparison `learned − lancer` + `learned − sched_control`;
     **EWC** only if simpler mixture training leaves *measured* forgetting; no "experience
     replay" claim unless valid PPO semantics; no claim EWC/federated required; curriculum
     learning (6 scenarios; per-phase training); phase-specific training; hierarchical agents
     (CC-A, SA-A, M-A, R-A, AC-A, SC-A, IR-A, TM-A); context-aware 8-bit communication +
     bandwidth + firewall boundaries; message-vs-no-message ablation only if communication
     required.

3. **Final evaluation / held-out validation & benchmarks.**
   - Fresh held-out seeds + scenario + attacker + strategy; old + new retention; paired 95%
     CIs; unit = independent training RNG / seed block; predeclared protocol; no cross-leaderboard
     mixing; provenance + clean re-run.
   - Required metrics (currently missing or partial): **MTTD / detection delay**;
     **MTTR / response time**; **verified clearance**; **reinfection**; **censoring**;
     **containment**; **correlation accuracy**; **false-positive rate + denominator**;
     **benign-noise suppression**; **alert volume reduction**; **analyst workload**;
     **service impact**; **availability**; mission reward; **remediation coverage per sweep**;
     **overdue / max-age + overshoot**; **freshness vs. coverage**; **Remove verification**;
     **Restore verification**; action completion vs. verified; failed actions; residual risk;
     agent concentration / coverage gap; policy inference p50/p95; end-to-end dispatch +
     completion; simulator vs. real time; **sub-100 ms**; **sub-5 s**; **>90% FP reduction**;
     claimed numerical targets are gates, not results.
   - Scenario suites + attacker suites + horizon + Red policy separation; scenario/metric
     contract; artifact manifests; recorded validation + benchmarks report; end-to-end tests;
     retention checks; clean evaluator provenance (`recovered_from` caveat); source output
     recovery for held-back four-model Red table; repo paused **mixed Finite/Discovery
     investigator PPO** + eval; **KL-anchored PPO**; **main32 confirmation**; **Fresh24
     clean 48**; **architecture confirmation**; **Phase 1 → Phase 2** staging.

4. **SIEM export + audit trail (full incident pipeline).**
   - Versioned event schema; per-episode + per-decision **action / evidence / result** records;
     Blue-visible + verified + evaluation-only separation; event-time; source provenance;
     **correlation**: IP addresses, file hashes, credentials, affected machines, services,
     sessions, attack vectors; false positives; false negatives; alerts; incident summaries;
     containment; recovery; reinfection; service impact; **reasoning audit**.
   - **MITRE ATT&CK mapping**: reviewed + tested per mapping; no tags invented; **LLM reasoning
     auditor** after evidence trail reliable; validate LLM claims against trace; don't use LLM
     explanation as proof; **enterprise SIEM** ingestion; schema compatibility; end-to-end
     ingestion validation; alerting; retention; Elasticsearch `_bulk` + other SIEM formats;
     no real SIEM claim. **Repo currently:** SIEM-style **audit NDJSON** + JSON/JSONL;
     SIEM audit export only; no live telemetry.
   - **XAI + SIEM + reporting** combined per incident: human-readable + machine-readable;
     evidence links; uncertainty; verified vs. proposed; residual risk.

5. **XAI / explainability for end users — explicitly requested; not implemented.**
   *(Not separately named in uploaded "Remaining Work", but required by user; aligns with
   objective "LLM reasoning auditor", abstract "audits reasoning", SIEM audit trail, repo
   analyst page + traces + evidence + scoring + verification + attribution hooks.)*

   **Minimum viable XAI:**
   1. **Episode outcome summary (plain language)**: what was suspected; what Blue investigated;
      what it remediated; what was verified; what remains open; reward contributors; penalties;
      service impact (if measured); residual risk; confidence; **generated from recorded facts;
      every claim links to trace evidence; no invented facts**; optional LLM narrator with
      faithfulness checks.
   2. **Per-decision "why this action?"**:
      - host + zone; current Blue-visible observation; `evidence_age`; evidence + freshness;
        pending + recent action + `last_result`; `last_action`; observation history;
        `valid mask`; `simulator-validity mask` vs. evidence policy restriction;
      - which mechanism chose it: **response rule**; **remediation + verification**; **Monitor**;
        **Sleep**; **coverage guard** (overdue); **age-80**; **MAPPO ranking**; learned
        component; rule-based Lancer; etc.;
      - risk score + **top contributing features**; novelty; candidate hosts ranked + scores;
        score margins; masks blocked alternatives; `Sleep`/`Monitor` reason; `Remove`/`Restore`
        reason; `Analyse` reason; `pending` reason; cooldown; forced Sleep;
      - **HGB**: SHAP / permutation attribution per host; **logistic**: coefficients;
        **MAPPO**: candidate scores + ranking + margins; *repo `blue/analysis/deviation.py`
        method scaffolding*.
   3. **Three-way outcome per action**: `requested/completed` vs. `Blue-observed verified` vs.
      `privileged (evaluation-only) actual change`; **never expose privileged truth to policy**;
      verified remediation ≠ action completion; successful `Remove` ≠ clean; verified clearance
      ≠ action completion; remediation `VERIFY` step status.
   4. **Counterfactuals / what-if (next)**: Lancer vs. learned same seed; guard on/off;
      action vs. Sleep; restore vs. remove; don't replay invalid actions; paired same-condition
      comparisons.
   5. **Incident correlation + MITRE (later)**: only after schema + mapping validated; map
      observed events → ATT&CK; distinguish observed vs. inferred; no hallucination.
   6. **End-user delivery**: dashboard analyst + Logs + incident report; per-episode summary;
      per-decision expandable explanation; evidence viewer; SIEM fields; web + optional
      HTML/PDF; calibrated uncertainty; glossary; no privileged info.

   **Repo touchpoints:** `frontend/src/` analyst + Logs + traces; `blue/dashboard_server.py`;
   `blue/core/wrapper.py`; `blue/core/masking.py`; `blue/core/baselines.py`;
   `blue/harness/`; `blue/analysis/deviation.py`; `blue/analysis/metrics.py`;
   `blue/analysis/recorder.py`; `blue/telemetry`; `red/planned_agent.py`; `red/llm_agent.py`.

   **Validation required:** faithfulness/fidelity to recorded evidence + triggered rules;
   no hallucinations; LLM narrator can't claim verification unless recorded; completeness;
   calibration; stability; per-agent fairness; correlation with verified clearance; human
   usefulness (analyst correctly says what happened / why / verified / residual risk);
   **explanation vs. correctness** separation; regression tests; no leakage; Blue-visible-only
   policy inputs.

### B. Other repo-identified remaining gaps (staged; not all in uploaded "Remaining Work")
- **Shared contracts**; observation/action + event-log + metric + artifact schema; integration
  seams; Blue/Red/Environment/Evaluation review; versioned breaking changes; migration.
- **Runtime reproducibility**; Python 3.10 target; sim-only vs. train profiles; minimal pinned
  dependencies; lock files; per-experiment runtime + hardware; no global pollution; no
  independent pin upgrades; reconcile `torch==2.2.0` vs. doc claims; `requirements-train`
  update; full `blue/harness/requirements.txt`; `scikit-learn==1.7.2`; Ollama + LLM runtime
  separately; EPyMARL patches recorded; `third_party` pinned revision; model provenance.
- **Real telemetry**; one real producer; eBPF; packet; Packetbeat; OSQuery; Packetbeat;
  real logs; event-time normalization; missingness; provenance; replay fixtures; privacy +
  security; Blue-visible mapping; real data set; field mapping; baseline vs. held-out;
  benign/attack labels; no real-world deployment implied.
- **Real containment / response**; separate secured actuator; container quarantine; packet
  drop; honey-net; token/session revoke; traffic control; service disruption; recovery;
  safety tests; failure tests; verified cleanup; don't claim CAGE4 proves containment.
- **Juice Shop + container track** staged; CAGE4 checkpoint ≠ web app; needs adapter; fresh
  evaluation; no real external testing; keep authorized targets only.
- **Dashboard hardening**: server restart after rebuild; auth? local only; error paths; no
  secrets; real telemetry not claimed; no real host control; LLM Red capped demo; artifact
  hashes; episode validated runs; XAI + incident report; SIEM schema.
- **Documentation honesty**: Zeroth slide targets are aspirational; uploaded Phase-1 documents
  say static / no-backend-API prototype but current branch has API; `docs/current-state.md`
  supersedes historical docs;
  `team-guide.md` superseded + contradictory; correct claims (CTDE ≠ messaging; SIEM export
  ≠ SIEM; agent trace ≠ MITRE; MAPPO started ≠ EPyMARL main32; `Lancer` vs. `hybrid_lancer_v2`;
  Discovery vs. Finite vs. LLM Red; development vs. held-out vs. reserved seeds; recovered
  provenance); no arbitrary "4 of 5 milestones / 80%" claim.
- **Known repo traps**: `TrueStateWrapper` broken; `CybORG.Agents.Wrappers` pulls Ray;
  receiver matters (`env.env.get_true_state(...)`); `blue_iforest_*` hardcoded `/home/sourav`;
  no `max_hosts=16`; no shared 155 shape; per-agent 17/51; derive shapes from
  `get_env_info()`; Windows case-insensitive collision; POSIX-only tests; don't change shared
  schema/rewards/topology/agent names without review; don't switch shared worktree branches;
  don't auto-stash; don't commit unless asked; don't push without explicit request.
- **Other unmerged branches to consider** (not completed work in this checkout):
  `environment/owasp-juice-shop`; `ml-anomaly-scoring` (old HTML/JS + SIEM eval; superseded
  UI); `blue/telemetry-schema`; `blue/llmred-fresh24`; `blue/finite-red-check`;
  `blue/mappo-training`; etc.; merge only via reviewed PR; preserve user work.

### C. Currently open on this checked-out branch
- `phase-one-final-review` dashboard built + tested + green; my fixes **uncommitted**; nothing
  committed/pushed unless explicitly requested.
- `environment/requirements-train.txt` likely stale; actual validated pins on this machine listed
  above; `.venv-train` currently has heavy packages installed **only in venv**; disk usage
  consideration; keep `node_modules` / `dist` / results / venv out of Git.
- Full suite re-run green on this machine after my fixes.

---

## 4. Recommended order

1. **Freeze CAGE4 contracts + reproducible runtime + clean provenance.**
2. **Finish CAGE4 evidence:** clean held-out paired comparison; strong controls; confirm or
   falsify learned lead; correct provenance + clean rerun; metric denominators; no cross-
   protocol leaderboard.
3. **Retrain correctly:** **coverage guard during training**; fresh on-policy rollouts; fresh
   seed block; mixture vs. new-only + retention; checkpoint honesty; no naive replay.
4. **SIEM/audit schema first**; then **XAI**:
   - per-decision "why";
   - per-episode outcome + verified + residual risk;
   - attribution;
   - honest evidence links;
   - calibration;
   - no hallucination;
   - expose in dashboard + incident report.
5. **XAI + SIEM integration** → validated **MITRE ATT&CK** → **LLM reasoning auditor**
   (only after evidence reliable) → measured incident metrics (detection, correlation,
   containment, response time, service impact, false-positive rate, verified clearance).
6. **Closed-loop Red evolution** with retention + manifests; curriculum; scenario pools;
   candidate generation + selection; Blue retrain; evaluate new + old; promote/reject.
7. **Juice Shop track in parallel (small slice):** isolated **Juice Shop** + tested **CAGE4
   bridge** *or* **relabel toy**; fix leakage + reset; then telemetry + Blue adapter; response
   actions; zones; verified metrics. **Containerized air-gapped range + real telemetry + real
   containment + EWC/federated + enterprise SIEM + sub-100ms/sub-5s + >90% FP + real
   exploit chaining/mutation + real zero-day + real-world deployment** are **separate stages**
   with independent evaluation; don't bundle as one Phase-2 deliverable.

---

## 5. One-paragraph bottom line

The project's **idea is confirmed**: a self-evolving, sandboxed cyber range to reduce SOC alert
fatigue and response latency by testing evolving Red attacks against adaptive Blue defenders,
with LLMs, MARL, anomaly risk, audit/SIEM, and retraining. **Phase 1 has delivered a corrected
CAGE4 Blue harness + strong baselines + wide policy experiments + partial LLM Red + measured
null/partial results + an API-backed React dashboard with 142 models + SIEM-style audit NDJSON
+ a repo review saying what's real vs. planned; the full test suite passes on this machine.**
No robust learned policy beats Lancer; no completed closed-loop evolution; no real Juice Shop
(only an unmerged toy + separate branch); no XAI/explainability; no real telemetry/SIEM/MITRE/
LLM auditor; no real containment; no containerized air-gapped range; no real exploit chaining;
no sub-100ms/sub-5s/>90% FP claims. **Remaining work** = Juice Shop bridge or relabel;
closed-loop Red→Blue retraining + retention; full held-out evaluation + benchmarks; SIEM +
audit + MITRE + reasoning auditor; containerization; real telemetry; real response actions;
runtime pinning; **XAI for end-user understanding (per-decision "why" + per-episode "what
happened / what was verified / what remains", attribution, evidence links, calibrated honesty)
must be implemented** on top of existing traces, evidence, scoring, coverage-guard, verification,
and audit-export hooks.

---

## 6. Best way to complete the project (recommended path)

**Chosen target:** complete a **narrowed, honest CAGE4-only Phase-2**, not the full Zeroth
vision. **"Done"** = reproducible **closed-loop retraining + retention** + **XAI** +
**verified audit** + **clean held-out evaluation** + honest final verdict. Full
container/real-telemetry/real-containment/enterprise-SIEM/MITRE/real-Juice-Shop tracks are
**separate**, not required.

### Keep
- **Reproducible runtime + contracts + provenance** first.
- **CAGE4 corrected harness + Lancer/age-80 baseline.**
- **One learned challenger**, preferably repo's **fixed SetActor + attention blend (0.5)**;
  secondary **Risk+novelty PPO `main32`**; only one **KL-anchored PPO** variant.
- **Coverage guard active during training + evaluation**; **fresh on-policy rollouts**;
  **fresh seed block**; **new + old + retention**; **paired intervals**; **predeclared gate**.
- **Versioned Red evolution in simulator:** candidate generation → selection → Blue retrain →
  evaluate new + old + retention → promote/reject → manifests. Candidates = versioned
  scripted/LLM-Red **goal/focus** + scenario variants; **not** real payload mutation.
- **LLM:** already-implemented **bounded LLM Red**; optional **faithful LLM narrator** for XAI;
  **LLM reasoning auditor only after evidence + XAI reliable**.
- **XAI minimum viable:** per-decision *why* + per-episode outcome + **completed vs. verified vs.
  privileged evaluation-only** + **evidence links** + attribution + confidence + residual risk +
  no hallucination; dashboard + incident report + SIEM NDJSON; faithfulness tests.
- **SIEM/audit supported by CAGE4:** event schema; per-decision + per-episode; detection delay;
  verified clearance; reinfection; censoring; containment-where-possible; response time
  where wall-clock meaningful; service impact if measured; FP denominator; incident summary.
- **Honest verdict:** if learned doesn't clearly beat Lancer + coverage + retention on fresh
  held-out, **ship Lancer + XAI + audit + evaluation**. Completed project doesn't require
  positive novel-policy result.

### Cut / defer (not blockers for narrowed completion)
- Real OWASP Juice Shop + CAGE4 + DVWA; container air-gap + egress; multi-zone containers;
  bandwidth; real telemetry (eBPF/packet/Packetbeat/OSQuery); real containment (quarantine,
  packet drop, honey-net, token/session revoke, traffic control); real actuator; enterprise SIEM;
  MITRE validated; real LLM exploit chaining + payload mutation + lateral pivoting; real
  zero-day; EWC; federated; inter-agent communication; hierarchy; curriculum; real-world SOC;
  **sub-100ms / sub-5s / MTTR / >90% FP / subsecond containment**; production safety + privacy +
  compliance. **Relabel Juice Shop + Zeroth claims honestly.**

### Juice Shop choice
**Choose relabel-as-toy now.** If evaluators require external app testing, add **one sandboxed
OWASP Juice Shop slice after CAGE4 closed loop reliable**: reset + leakage + rewards + verified
outcomes + Blue-visible logs + Red actions + minimal CAGE4 adapter. **No real external targets**;
egress + safety + service-impact + fresh evaluation; don't bundle. 

### Ordered steps
1. Freeze contracts + pinned runtime + tests + clean reproducible run.
2. Clean baseline vs. coverage + one learned challenger on fresh held-out.
3. Fix learned-path correctness if needed (masks; transition end; verified results; FQE/IQL/RvS
   issues only if that challenger depends on them).
4. Train challenger **with coverage guard**; independent confirmation; retention.
5. Build XAI + audit + incident outputs; test faithfulness + human understanding.
6. Build one closed-loop versioned cycle; evaluate retention; promote/reject; manifests.
7. Full validation + claims audit + final report + reproducible resume.

### Time
- **4–8 weeks** narrowed CAGE4 + XAI + closed-loop + evaluation; ship Lancer if no learned win.
- **8–12 weeks** incl. one sandboxed Juice Shop slice.
- **~6–12 months** full original vision + XAI incl. container + real telemetry + real
  containment + enterprise SIEM + MITRE + LLM auditor; **longer/unproven** for performance
  targets. No precise %/date without rubric + team + weeks-left + acceptance tests.

---

## 7. Work log / change tracking

Status vocabulary: **planned / in progress / implemented-unverified / verified / blocked /
deferred**. Every change gets an entry. No commit/push unless explicitly requested. Existing
uncommitted repo changes were present before this work and must be preserved.

### Inspection (2026-12-09)
- **Verified:** repo `C:\Projects\cyberally`, branch `phase-one-final-review`; pre-existing
  uncommitted changes in `blue/dashboard_server.py`, `blue/tests_blue/*`, `blue/training/*`;
  earlier full `blue/tests_blue red/tests` = **442 passed, 9 skipped**; dashboard 142 models.
- **Verified:** per-decision traces currently contain step/agent/action/target/result/reward;
  `RoundRobinBaseline`, `SleepBaseline`, `MaskedRandomBaseline`, learned checkpoint policies;
  Blue-visible evidence + `pending`, `pending_action`, `last_action`, `last_result`; `VERIFY`
  after remediation; `CONFIRMED`; `UNKNOWN`; `CLEAN` not proof; privileged `evaluation_only`
  separate; `/api/state` + `/api/blue-view` + `/api/export`; SIEM NDJSON exporter currently
  lacks XAI; **XAI not implemented**.
- **Verified:** currently available dashboard baselines = `round_robin`, `masked_random`, `sleep`
  + model checkpoints; **Lancer/age-80** exists in repo evaluation, not currently injected by
  this dashboard `_policy`.

### Change 000 — status document location + corrections
- **File:** `project-status-remaining-work-xai.md` (actually saved in repo root
  `C:\Projects\cyberally`, not `C:\Projects`).
- **Changed:** corrected LLM model identity; Final Review vs. report vs. repo dashboard;
  static/no-API prototype vs. current API; added recommended completion path + work division.
- **Validation:** content re-read.

### Slice selected — Minimum verified factual XAI
- **Goal:** first honest XAI slice for currently exposed episodes/policies; **Lancer not
  required to validate**. Build reusable per-decision + per-episode output **without adding
  claims not in recorded trace**; no LLM; no attribution scores unless instrumented; no real
  SIEM/MITRE/container/Juice Shop; no closed-loop changes.
- **Per-decision output:** `xai_version`, step, agent, action, target, policy, `why`,
  `triggering_facts`, `result`, `result_status`, `completed`, `failed`, `evidence_before`,
  `evidence_after`, `pending_before`, `pending_after`, `last_action`, `last_result`,
  `submitted_legal`, `mask_size`, `mechanism`, `policy_rationale` *(null if not recorded)*,
  `verified` = `not_separately_recorded`, `privileged_evaluation_only` = false,
  `evidence_links`, `limitations`, `confidence` = `factual_recorded_only`.
- **Per-episode output:** `xai_version`, episode id, policy, Red, seed, tick/horizon/status,
  `narrative`, counts per action, result counts, `completed`, `failed`, `issued`, `pending`,
  `investigated_hosts`, `remove_hosts`, `restore_hosts`, `remediated_hosts`, `failed_hosts`,
  `currently_confirmed`, `currently_suspicious`, `currently_verify`, `currently_unknown`,
  `currently_clean`, `open`, `reward`, `what_was_suspected`, `what_was_investigated`,
  `what_was_remediated`, `what_was_verified`, `what_remains`, `residual_risk`,
  `reward_contributors`, `evaluation_only`, `provenance`, `limitations`.
- **Constraints:** no invented reward contributors; no claim verified clearance unless recorded;
  no policy-internal score unless provided; no hallucination; Blue-visible only; evaluation-only
  privileged Red session counts separated; output honestly says missing rationale/attribution.
- **Validation target:** backend unit tests + dashboard tests + full suite + frontend build +
  status update per change.

### Change 001 — backend reusable factual XAI + per-decision capture + per-episode summary
- **Added:** `blue/xai.py` with `XAI_VERSION="cyberally-xai-v1"`,
  `build_decision_explanation`, `build_episode_summary`, `result_status`, strict honesty
  limitations; no invented policy-internal reasoning, attribution, verified-clearance,
  reward-component breakdown, privileged truth, LLM narration, MITRE, counterfactual.
- **Changed `blue/dashboard_server.py`:**
  - per-decision `explanation` on `_event("defense", ...)` + `blue_trace`;
  - pre-step per-agent snapshot: `evidence_before`, `pending_before`, `last_action`,
    `last_result`, `submitted_legal`, `mask_size`, action/target; post-step `evidence_after`,
    `pending_after`, `result`, policy name, `mechanism`, optional `last_reason`,
    `last_mechanism`, zone; Sleep/Monitor `result` excluded from XAI result scoring;
  - `_state_locked` adds `xai_episode`; idle adds empty `xai_episode`; `blue_view` adds
    `xai_per_decision` + `xai_episode_source` *(per-episode on `/api/state`, `/api/export`)*.
- **Added tests:** `blue/tests_blue/test_xai.py`; pure XAI + dashboard tests.
- **Validation:** `pytest test_xai test_dashboard_blue_trace test_dashboard_control` =
  **8 passed**; `py_compile` passed.
- **Status:** backend **implemented-unverified** against full suite; per-episode XAI
  **implemented-unverified** in API; frontend/SIEM **in progress**.

### Change 002 — frontend XAI + SIEM + faithfulness fixes
- **Frontend `AnalystView.jsx`:** per-episode `XaiEpisodePanel`; per-decision expandable
  `XaiDecisionDetails` + raw XAI; `why`, triggering facts, `completed` / `failed`,
  `verified`, `privileged_evaluation_only`, `result_status`, `evidence_before/after`,
  `pending_before/after`, `submitted_legal`, `policy_rationale`, `confidence`, `limitations`;
  output separation; no nested button inside details; older entries honestly say no XAI.
- **Frontend `DashboardView.jsx`:** passes `episode.xai_episode` to Analyst view.
- **SIEM `format.js`:** per-decision `xai`, `why`, `triggering_facts`, result fields,
  `verified`, `policy_rationale`, `privileged_evaluation_only`, `confidence`, `completed`,
  `failed`, `result_status`; per-episode `xai_episode_summary` NDJSON with XAI + limitations
  + evaluation-only separation; JSON episode export inherits `xai_episode` + per-decision.
- **Faithfulness fixes found by real CAGE4 smoke test:**
  - Sleep/Monitor no longer inherit `UNKNOWN` host evidence; `no host evidence applies`.
  - Sleep/Monitor no longer count as completed/failed scans; no-target `result` not scored.
  - `what_was_suspected` = currently CONFIRMED + SUSPICIOUS only; not merely investigated.
  - `post_remediation_analyse_recorded` requires recorded `last_analysis > last_remediation`
    + `Analyse` + result `TRUE`; **not** called verified clearance.
  - Dashboard `last_analysis`, `last_remediation`, `last_action`, `last_result` available
    (Blue-visible); XAI accepts `evidence` or `blue_evidence`.
  - Existing test doubles without `last_analysis` / `last_remediation` safe.
- **Validation:** `npm run build` passed; targeted backend XAI + dashboard tests passed;
  real short CAGE4 smoke test run; output inspected; fixes applied. Full suite pending.
- **Status:** XAI dashboard + SIEM + per-episode **implemented-unverified** until full suite +
  rebuilt UI checks; no claim human faithfulness testing / attribution / verified clearance.

### Change 003 — full-suite + UI verification of XAI slice
- **Ran:** `.venv-train` `pytest blue/tests_blue red/tests -q` → **446 passed, 9 skipped,
  1 warning** (537s; +4 tests vs. 442 baseline from new `test_xai.py`; skip/warning set
  unchanged — POSIX/branch, VMAS-absent). `frontend` `npm run build` → success
  (`dist/assets/index-D5JyhAJQ.js` 320.66 kB, `index-CvSAw3tq.css` 53.02 kB).
- **Scope verified:** backend reusable factual XAI (`blue/xai.py`), per-decision capture,
  per-episode summary, frontend analyst XAI panels, SIEM per-decision + per-episode XAI NDJSON,
  faithfulness fixes. No commit/push made (per AGENTS.md).
- **Status:** XAI minimum-viable slice **verified** at unit/full-suite/build level. Still
  **not** claimed: human faithfulness study, attribution/SHAP, calibrated confidence,
  verified-clearance metric, LLM narrator, MITRE mapping, counterfactuals.
- **Uncommitted:** all changes still local on `phase-one-final-review` (9 modified + 3 untracked);
  await explicit commit/push request.

### Change 004 — committed XAI slice on dedicated branch
- **Branch:** created `blue/xai-factual-slice` from `phase-one-final-review` (per user request, not
  main). Two commits: `0e19198` portable remote-train/Windows-safe tests; `8a0fec9` factual
  per-decision + per-episode XAI with SIEM export (12 files incl. `blue/xai.py`,
  `blue/tests_blue/test_xai.py`, frontend, SIEM format, status doc). Repo-local git identity set
  to existing author on user's instruction. Working tree cleaned of these changes.

### Change 005 — clean held-out eval (#2) + versioned closed-loop driver (#3), not committed
- **#2 held-out eval:** ran `architecture_compare eval` for `set`/`fixed`/`hybrid` **RNG 0** on the
  pre-registered block **8417–8432**, both Red regimes, 400 steps, strict Lancer+guard and untrained
  controls, ~30 min (3 workers × 1 thread). Analysis via new `loop_eval/analyze_arch_eval.py`
  (paired bootstrap 10 000, seed 20261025). **Verdict: fixed-0.5 blend does NOT reproduce its
  +12.2 claim** (macro −0.09; all CIs cross zero). Learned gate `hybrid` +7.41 vs Lancer and +7.50
  vs fixed, but CIs cross zero → **no robust learned win**; Lancer+guard remains baseline.
  Single training RNG → descriptive, not confirmation.
- **#3 closed-loop:** added `loop_eval/closed_loop.py` (schema `cyberally-closed-loop-v1`):
  generation freeze → per-RNG candidates → retrain with coverage guard → eval new/old/retention →
  predeclared paired gate (new lower bound > 0, no old/retention regression) → promote/reject →
  versioned manifest. Tests `loop_eval/tests` **15 passed**. Skeleton
  `docs/proposals/manifests/closed-loop-skeleton-20261210.json` (dev seeds 7632–7639 audited free,
  smoke only). Mechanics **smoke run** (1 iter × 2 ep × 60 steps) completed end-to-end, gate
  `rejected`, full `cycle_manifest.json` — pipeline validated, not a policy result.
- **Files:** `loop_eval/{__init__,closed_loop,analyze_arch_eval}.py`,
  `loop_eval/tests/{test_closed_loop,test_analyze_arch_eval}.py`,
  `docs/status/heldout-and-closedloop-20261210.md`, skeleton manifest. **Not committed.**
- **Validation:** `pytest loop_eval/tests blue/tests_blue/test_xai.py` = 19 passed;
  `scripts/check_source.py` 372 files OK; `git diff --check` clean.
- **Status:** #2 done (honest negative/descriptive). #3 driver + smoke done; real multi-generation
  cycle remains compute-bound. Await commit/push decision.


### Change 006 — combined cycle report + per-episode XAI in closed-loop; committed
- **Combine:** new `loop_eval/cycle_report.py` joins each closed-loop candidate's per-suite paired
  gate statistics (new / old / retention), promote/reject decision, actor SHA-256, rationale,
  frozen generation, gate thresholds and promoted result into one machine-readable
  `cycle_report.json`; schema `cyberally-cycle-report-v1`. Built purely by reorganising recorded
  facts; `missing_xai` is marked and nothing is invented.
- **XAI integration:** `architecture_compare eval` now emits factual per-episode XAI
  (`build_episode_summary`) plus per-decision SIEM NDJSON for the learned actor on every evaluated
  seed (new + old + retention, Discovery + Finite), stored under `xai` / `xai_siem`. Reuses
  `blue.xai`; per-episode XAI for the learned actor only; no new claims. `XaiEpisodeCapture`
  (`blue/xai_capture.py`) reproduces dashboard snapshot logic headlessly.
  `mappo_guide.run_team_episode` gains an optional additive `step_hooks` (`before_step` /
  `after_step`); no behaviour change when unset.
- **Cycle report wiring:** `loop_eval.closed_loop.run_cycle` preserves each candidate's eval
  report and writes `cycle_report.json`; `cycle_manifest.json` gains `cycle_report`.
- **Tests:** `loop_eval/tests/test_cycle_report.py` (fidelity, missing-XAI, no-fabrication,
  roundtrip). Full suite `pytest blue/tests_blue red/tests loop_eval/tests` = **465 passed, 9
  skipped**; `scripts/check_source.py` OK; `git diff --check` clean.
- **Real cycle:** run one real closed-loop cycle on branch `blue/xai-factual-slice`; push branch
  only, **not** main.

### Change 007 — real closed-loop cycle launched on audited fresh seeds (2026-12-16)
- **Freeze:** `docs/proposals/manifests/closed-loop-real-20261216.json` (status FROZEN-PRE-RUN) —
  fixed SetActor+attention challenger, strict Lancer coverage guard active, generation 1, Red
  Discovery+Finite alternating, seeds train 7606–7613 / new 7614–7618 / old 7619–7623 /
  retention 7624–7628; audited **FREE** immediately before freeze (`.venv-train`
  `blue.training.seed_audit --check 7606 7628`; 384 used seeds discovered); protected blocks
  7809–8200, 8301–8400, 8501+, 7801–7808 and confirm-only 8481–8500 untouched. Source commit
  `687019d`; runtime Python 3.12.16, torch 2.2.0+cpu, numpy 1.26.4, sklearn 1.7.2; scorer SHA-256
  `ec4026a3…402fcd`.
- **Superseded attempt:** the 2026-12-10 `real-fixed-gen1` run (seeds 8469–8494, which touch the
  confirm-only 8481–8500 block) is incomplete — manifest still `status: running`, only RNG 0
  trained, no `eval.json` / `cycle_report.json`. It is **not** a result and is not used.
- **Launched:** `loop_eval.closed_loop run --cycle-id real-fixed-gen1-20261216` detached
  (`Start-Process`, PID 22928), 6 iters × 4 eps × 400 steps, threads 2, training RNGs 0/1; output
  `blue/results/closed_loop/real-fixed-gen1-20261216/`; logs
  `blue/results/closed_loop/_logs/`. Predeclared gate: new-suite paired lower bound > 0 and
  old/retention regression ≤ 10 (10 000-rep paired bootstrap, seed 20261025). Training return
  alone never promotes.
- **Status:** **in progress**; no verdict yet. Promotion means the predeclared gate passed, not
  population-level superiority; rejection is recorded as an honest negative.
- **Next:** wait for both candidates → read `cycle_manifest.json` + `cycle_report.json` → record
  promote/reject verdict here; then clean held-out confirmation / lock Lancer+guard if no win.
