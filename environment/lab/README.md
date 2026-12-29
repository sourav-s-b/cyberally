# OWASP Juice Shop lab (layers 2 & 3)

Branch: `environment/owasp-lab-completion` (based on `main` @ `288df55`).

This directory implements the documented layer-2 **simulated OWASP twin** and
the layer-3 **real isolated Docker lab** for D4–D9, S1, S2 CLI wiring,
S3a/S3b, S5, S11 and S12. It is deliberately separate from CAGE4: simulator
files under `cage-challenge-4/` are untouched.

## Honest status

- **Fixture-tested locally:** both twin and lab code paths run with scripted
  HTTP transports, fake Docker/proxy servers and in-memory payloads.
- **Live Docker not verified in this workspace on 2026-12-29:** `/var/run/docker.sock`
  did not exist and passwordless sudo is unavailable. Start the daemon before
  claiming any real-lab result.
- **eBPF is a documented blocker, not a claim:** this host lacks root, `clang`
  and `bpftool`; `environment.lab.ebpf` reports the blockers and falls back to
  the working `proxy_access` S3a telemetry producer. See `ebpf/README.md`.
- **Learned CAGE4 policy:** the black-box mapper loads Athena
  (`bc_fact_attn1_20261002/0`) against a CAGE4-shaped one-host env and maps its
  action indices to lab actions. This demonstrates integration and produces a
  concrete action; it is **not** evidence of validated transfer or better lab
  containment. Twin retraining is a small numpy softmax attempt over
  log-derived features; its weights stay out of Git.

## Run the real lab

Start Docker first (the daemon is currently down in this workspace):

```bash
# Debian/Ubuntu systemd:
sudo systemctl start docker
# if systemd is unavailable:
# sudo service docker start
# fallback foreground daemon:
# sudo dockerd >/tmp/dockerd.log 2>&1 &
docker info
```

Then from the repository root:

```bash
# 1. Start the isolated lab (pinned Juice Shop digest + internal proxy).
docker compose -f environment/lab/compose.yml -p cyberally-lab up -d --build

# 2. Wait for readiness and run structural isolation checks.
python -m environment.lab.docker_lab wait-ready --url http://127.0.0.1:3000/
python -m environment.lab.docker_lab egress-check
python -m environment.lab.docker_lab internal-check

# 3. Run D6 scripted attacks through the proxy. SQLi should be confirmed.
python -m red.attacks.runner \
  --base-url http://127.0.0.1:3000 \
  --discovered application_discovered api_discovered \
  --episode-id d6-live --seed 0 --log runs/d6_live.jsonl

# 4. Run a seeded D7 episode with the rule baseline and real-lab telemetry.
python -m environment.lab.runner \
  --base-url http://127.0.0.1:3000 \
  --discovered application_discovered api_discovered \
  --episode-id d7-rule --seed 0 \
  --attacker-ip 10.200.10.10 \
  --proxy-url http://127.0.0.1:3000 --control-token lab-control \
  --log runs/lab_episode.jsonl \
  --telemetry-log runs/lab_telemetry.jsonl

# 5. Teardown (single-use reset = recreate containers and drop volumes).
docker compose -f environment/lab/compose.yml -p cyberally-lab down -v --remove-orphans
```

`--approve` is required before any destructive action (`block_ip`,
`revoke_session`, `throttle`, `pause`, `restart`) executes. Without it the
decision and refusal are still audited to `runs/lab_episode.actions.jsonl`.

### Verify a proxy containment action live

```bash
# From the attacker zone, before blocking:
docker compose -f environment/lab/compose.yml -p cyberally-lab \
  exec -T attacker python -c "import urllib.request; print(urllib.request.urlopen('http://proxy:8080/').status)"

# Block the fixed attacker-zone IP through the allow-listed control API:
curl -s -X POST -H 'Content-Type: application/json' \
  -H 'X-Lab-Control-Token: lab-control' \
  -d '{"ip":"10.200.10.10"}' http://127.0.0.1:3000/__lab/block

# Same request from attacker now returns HTTP 403.
docker compose -f environment/lab/compose.yml -p cyberally-lab \
  exec -T attacker python -c "import urllib.request; urllib.request.urlopen('http://proxy:8080/')"
```

To exercise container restart through the policy path, run the D7 command with
`--approve` and `--defender rule`: confirmed SQLi triggers `restart` on
`cyberally-juice` and is recorded in the action audit log.

## Topology (S1 multi-zone, single-use reset)

- `attacker_net` `10.200.10.0/24` (internal): only `attacker` (`10.200.10.10`)
  and the dual-homed proxy (`10.200.10.2`).
- `app_net` `10.200.20.0/24` (internal): only the proxy (`10.200.20.2`) and
  Juice Shop (`10.200.20.10`). Juice Shop has no published host port.
- Juice Shop uses its embedded SQLite database inside the app container; there
  is intentionally no separate unused DB container/network. The DB data lives
  in the app zone and is destroyed by `down -v`/recreate.
- The only host-facing port is the proxy on `127.0.0.1:${LAB_PORT:-3000}`.
  Both Docker networks are `internal: true`, so containers have no external
  egress. `egress_check()` asserts an in-container fetch fails.
- `docker compose down -v && up --build` is the D5 reset/recreate operation.

## What each module covers

| Module | Plan item | What is implemented |
|---|---|---|
| `environment/owasp/` | D4 | Deterministic Juice Shop twin with role observations; Blue sees only log/HTTP-derived fields, no `compromised`, `attack_detected`, vulnerability/session truth. |
| `environment/lab/compose.yml`, `docker_lab.py` | D5/S1/S12 | Pinned image digest, internal-only networks, fixed zones, reset/recreate, egress/internal checks, compose smoke workflow. |
| `red/attacks/` (existing) + `red/attacks/planner.py` | D6/S2 | Four objective differential HTTP attacks; bounded LLM planner CLI (`python -m red.attacks.planner --model ...`) with validated parameters and trace. |
| `environment/lab/runner.py` | D7 | Seeded attack order, reset hook, JSONL episode timings, observation, decision, execution; deterministic order for same seed. |
| `environment/lab/telemetry.py`, `proxy.py` | D8/S3a | Versioned `real_lab`/`wall_clock` telemetry records; proxy access log JSONL -> D8 records; Juice Shop log / eBPF normalization. |
| `environment/lab/actuators.py`, `proxy.py`, `docker_lab.py` | D9 | Closed allow-list: `monitor`, `detect`, `block_ip`, `revoke_session`, `throttle`, `pause`, `unpause`, `restart`; `--approve` gate; failures recorded as failures; raw tokens redacted from logs. |
| `environment/lab/cage4_adapter.py` | S5/item 3 | CAGE4-shaped env facade, log-derived CAGE4 host vector mapper, action index decoding; Athena loads and acts through the same black-box boundary. |
| `environment/lab/policy.py` | S5 | `RuleLabDefender` baseline and `LearnedLabDefender` behind the same `decide()` API. |
| `environment/lab/twin_policy.py` | item 3 | Twin-retraining attempt: rule-teacher demos over log-derived features -> numpy softmax policy, saved outside Git. |
| `environment/lab/ebpf.py` | S3b | Availability blocker report + eBPF connect/exec/open normalization + `proxy_access` fallback. |
| `environment/lab/fidelity.py` | S11 | Twin-vs-lab per-attack agreement/divergence table. |
| `.github/workflows/lab-smoke.yml` | S12 | Compose up -> wait -> egress/internal checks -> D6 -> D7 -> assertions -> teardown in CI. |

## Learned CAGE4 defender and twin retraining

```bash
# Load Athena and map its action through the CAGE4->lab adapter.
python -m environment.lab.runner \
  --base-url http://127.0.0.1:3000 \
  --discovered application_discovered api_discovered \
  --defender bc_fact_attn1_20261002/0 \
  --attacker-ip 10.200.10.10 \
  --log runs/lab_episode_learned.jsonl
# Add --proxy-url ... --approve only after inspecting decisions.

# Retrain a tiny lab policy in the OWASP twin (weights go to ignored runs/).
python -m environment.lab.twin_policy \
  --train-seeds 8501 8502 --eval-seeds 8511 8512 \
  --include-unhealthy --epochs 400 \
  --out runs/twin_policy.npz

python -m environment.lab.runner \
  --base-url http://127.0.0.1:3000 \
  --discovered application_discovered api_discovered \
  --twin-model runs/twin_policy.npz \
  --log runs/lab_episode_twin_policy.jsonl
```

The mapper maps `Sleep`/`Monitor` -> `monitor`, `Analyse` -> `detect`,
`Remove` -> `block_ip`, `Restore` -> `restart` on the one lab host and builds
the 51-host/155-action geometry from the model catalog metadata so Athena's
checkpoint loads through the unmodified `blue.policies.defender` boundary.
The twin trainer uses `lab_host_vector` plus log-derived traffic counters and a
rule teacher; it does not replay old CAGE4 transitions and does not claim
transfer or a win over rules.

## eBPF (S3b)

```bash
python -m environment.lab.ebpf --probe
```

Current workspace result: `available=false`, blockers `not_root`,
`missing_clang`, `missing_bpftool` (BTF present), fallback `proxy_access`.
`normalize_events()` and `produce_from_lines()` are fixture-tested; see
`ebpf/README.md`. Do not describe proxy access logs as packet/eBPF telemetry.

## Fixture tests

```bash
./.venv-train/bin/python -m pytest environment/tests red/tests -q
python scripts/check_source.py
```

No live Docker, external network, or kernel eBPF execution is required for the
fixture suite.
