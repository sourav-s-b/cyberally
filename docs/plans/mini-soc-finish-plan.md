# Mini-SOC finish plan (solo, fast path)

Date: 2026-12-28 (working plan). Owner: Sourav (solo).  
Status: active. This replaces team-blocked coordination for the finish sprint.

## Goal (definition of done)

A credible **very small SOC demo**, not a production SOC:

- **Sim mode (CAGE4):** dashboard runs a learned defender against a Red variant; shows host evidence, actions, reward/logs, and exports audit NDJSON.
- **Lab mode (real container):** Juice Shop container + scripted D6 attacks + evidence/decision log + human-approved containment action + audit JSONL.
- **Model is a black box:** defender can be swapped by id/config (Athena/Hades/Apollo/Artemis/Zeus/hybrids/baselines/Liquid).

Non-goals (cut): beating Lancer on held-out, autonomous destructive response, multi-zone/eBPF/K8s/federated, LLM-red retraining, R11/R12/OP3 training campaigns.

## Decisions (solo, replaces blocked gates)

- **Default defender = Athena** (`bc_fact_attn1_20261002/0`, BC factorized+attention). Only learned model with a confirmed held-out win (+30.25 vs Lancer, +19.50 vs guard, Finite Red; CI excludes 0). Caveat: ties Discovery, loses to guard on Random (-5.89) — not universal.
- **RL option = Hades** (`harness:gpt_harness/main32_status/s0/pilot/both_s0`, Main32 residual PPO). Gate failed (CI crosses zero); demo/selectable but labeled unconfirmed.
- **Safety floor:** keep Lancer+guard/rule baselines selectable; real-lab containment requires `--approve`.
- **Contract/ledger:** use existing JSONL/audit schema as v1. Reserve 7809–8200 as historical/tainted per ledger notes; any new runs use fresh block `8501+` and are recorded.
- **LLM planner:** canonical 36 requests / 2 plans / 20-turn interval.

## Two paths

### Path A — Black-box defender (product/demo path)
- [x] `blue/policies/defender.py`: `load_defender(name, seed, env_info)` loads baseline or catalog model.
- [x] `blue/dashboard_server.py` uses defender loader (single swap point).
- [x] `frontend/src/App.jsx` defaults to Athena when available.
- [x] `blue/model_catalog.py` recognizes `rnn_factorized_liquid` checkpoints.
- [x] `blue/tests_blue/test_defender_blackbox.py` (passes).
- [ ] Add a small "defender status" note in ConfigView (learned / confirmed regime caveat).
- [x] Smoke-run dashboard path: Athena loads/runs via blackbox (`scripts/demo_learned_defender.py`, 50 steps, finite, seed 7629).

### Path B — Liquid (CfC) research path
- [x] `blue/policies/liquid.py`: `CfCCell` + `LiquidFactorizedAgent` (factorized heads, learned time-constant decay).
- [x] Wired: `bc.py --agent rnn_factorized_liquid`, eval_mappo/eval_rvs, catalog, defender.
- [x] Shape/grad smoke verified.
- [ ] Generate teacher demos (fresh seeds 8501+).
- [ ] Train BC Liquid: same data/flags as Athena, only agent changes.
- [ ] Evaluate vs GRU and GRU+age-features on Finite+Discovery fresh held-out; report CI (win = CI excludes 0).
- [ ] If tie/null, record null and keep Athena as default.

### Mini-SOC lab path
- [x] `red/attacks/` D6/S2 scaffold merged (SQLi, broken-auth, IDOR, XSS; loopback-only transport).
- [x] `blue/lab_demo.py`: runs attacks -> rule decision -> audit JSONL; `--approve` executes `docker restart`.
- [ ] Run against real Juice Shop container and capture audit JSONL.
- [ ] Add dashboard/log view or simple report reader for lab JSONL (optional).

## Commands

```bash
# Sim SOC (learned defender)
cd frontend && npm ci && npm run build && cd ..
./.venv-train/bin/python -m blue.dashboard_server
# open http://127.0.0.1:8765 (Athena default)

# Real lab
docker run --rm -p 3000:3000 bkimminich/juice-shop
./.venv-train/bin/python -m blue.lab_demo --base-url http://127.0.0.1:3000 --container juice-shop --log runs/lab_demo.jsonl
./.venv-train/bin/python -m blue.lab_demo --approve --base-url http://127.0.0.1:3000 --container juice-shop --log runs/lab_demo.jsonl

# Liquid BC (research)
./.venv-train/bin/python -m blue.training.bc --agent rnn_factorized_liquid --attn-layers 1 \
  --demos <demos.npz> --out blue/results/models/bc_liquid_cfc_s0

# Blackbox learned-defender smoke (sim)
./.venv-train/bin/python scripts/demo_learned_defender.py --defender bc_fact_attn1_20261002/0 --red finite --seed 7629 --steps 50

# Quick tests
./.venv-train/bin/python -m pytest blue/tests_blue/test_defender_blackbox.py blue/tests_blue/test_factorized_agent.py -q
```

## Honest evidence note

Learned CAGE4 checkpoints are trained on the CAGE4 observation/action space. They defend directly in CAGE4 sim mode (black-box swap). Juice Shop lab emits HTTP/attack events; a feature mapper is required before a CAGE4-trained model can drive lab actions. v1 lab mode uses rule decisions for real actuation and keeps learned defenders as the sim brain / shadow — this is the safe claim.
