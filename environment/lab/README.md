# OWASP Juice Shop lab (layers 2 & 3)

Branch: `environment/owasp-lab-completion` (based on `main` @ `288df55`).

This directory implements the documented layer-2 **simulated OWASP twin** and
the layer-3 **real isolated Docker lab** for D4–D9, S1, S2 CLI wiring,
S3a/S3b, S5, S11 and S12. It is deliberately separate from CAGE4: simulator
files under `cage-challenge-4/` are untouched.

## Honest status

- **Fixture-tested locally:** both twin and lab code paths run with scripted
  HTTP transports, fake Docker/proxy servers and in-memory payloads.
- **Live Docker verified in this workspace on 2026-12-29** after starting the
  daemon: compose up / healthy Juice Shop / wait-ready / egress check /
  internal check / D6 / D7 with `--approve` / proxy block action.
  The GitHub Actions workflow itself is still unrun here.
- **Two live-only compose issues fixed and regression-tested locally:** the
  distroless Juice Shop image has no bare `node` on PATH (healthcheck and
  egress check must use `/nodejs/bin/node`), and Docker does not publish ports
  for containers attached only to `internal` networks, so the proxy also joins
  a non-masquerading `edge_net` for the loopback port. `attacker_net` and
  `app_net` remain internal-only; proxy egress also fails with
  `Network is unreachable`.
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

Start Docker first if the daemon is not already running:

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
- `app_net` `10.200.20.0/24` (internal): proxy (`10.200.20.2`), application
  defender (`10.200.20.3`) and Juice Shop (`10.200.20.10`). Juice Shop has no
  published host port.
- Request path: `attacker -> proxy (network tier) -> app-defender (application
  tier) -> juice-shop`.
- Juice Shop uses its embedded SQLite database inside the app container; there
  is intentionally no separate unused DB container/network. The DB data lives
  in the app zone and is destroyed by `down -v`/recreate.
- The only host-facing port is the proxy on `127.0.0.1:${LAB_PORT:-3000}`.
  `attacker_net` and `app_net` are `internal: true`. Because Docker refuses to
  publish ports for containers on internal-only networks, the proxy also joins
  `edge_net` (`enable_ip_masquerade=false`): host loopback forwarding works,
  while proxy egress fails (`Network is unreachable`). Live-checked via
  `egress-check` on Juice Shop and an explicit proxy fetch test.
- `docker compose down -v && up --build` is the D5 reset/recreate operation.

## Two-tier defense + SOC connection

- **Network tier (`environment/lab/proxy.py` + `network_defender.py`)**:
  sees source IP, method/path/status metadata and request rates. It can
  throttle/block IPs, detect burst/error/scan patterns, and accept app-tier
  threat signals over `POST /__lab/app-signal`.
- **Application tier (`environment/lab/app_defender.py`)**: inspects decoded
  path/query/body/header fields and blocks obvious SQLi/XSS/malformed-token/
  cross-user object access patterns before they reach Juice Shop. It emits
  structured defense events and sends `app_to_network` signals to the proxy.
- **Connection**: app detection -> proxy signal -> network block escalation;
  network block/throttle signal -> app defender records/restricts as configured.
  Both layers write `lab-defense-event-v1` JSONL logs.
- **SOC correlation (`environment.lab.soc`)**: merges network/app JSONL streams
  into incidents (`contained`/cross-layer/action timeline). Dashboard reads this
  via `/api/lab-defense`.

This is a small demo defense layer, not a production WAF/IDS. The app defender
uses explicit rules for the lab's D6 attack classes; it is not a claim of broad
web-application coverage.

## Live results recorded on 2026-12-29

- Compose reset/up: Juice Shop healthy (pinned digest
  `sha256:c8288fd89be5f223479806211603c3de10c62fc650bba101772f2aef5abeef0d`),
  proxy published at `127.0.0.1:3000`, attacker container on `10.200.10.10`.
- `wait-ready`: true; `egress-check`: `denied=true`, return code 42;
  `internal-check`: reachable 200.
- D6 live run: 4 modules, 3 executed, 1 skipped (IDOR missing token),
  1 success: SQLi (`control_rows=0 probe_rows=56`). Broken auth and XSS
  returned false on this digest.
- D7 live run (rule baseline): seed 0 order
  `idor-user-object, sqli-product-search, broken-auth-whoami, xss-product-review`;
  with `--approve`, restarts executed (container returned healthy afterwards).
- Proxy block control live: attacker request 200 before block, control POST
  `/__lab/block` for `10.200.10.10`, attacker request then 403 `blocked_ip`,
  unblock restores 200.
- Not claimed: live eBPF, live Ollama S2, GitHub Actions run.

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
fixture suite; the live checks above were run separately against the local
daemon.
