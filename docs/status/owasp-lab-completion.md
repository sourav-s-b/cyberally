# OWASP lab completion status (2026-12-29)

Branch: `environment/owasp-lab-completion` (based on `main` @ `288df55`).

## Delivered on this branch

- `environment/owasp/` — D4 deterministic OWASP Juice Shop twin port.
  Blue observations are a strict allow-list of log/HTTP-derived fields and
  reject `compromised`, `attack_detected`, vulnerability flags, Red sessions and
  raw events (tests recursively check forbidden keys). Twin actions cover
  Red discovery/attacks and Blue `monitor`, `detect`, `block_ip`,
  `revoke_session`, `throttle`, `pause`, `unpause`, `restart`.
- `environment/lab/` — D5–D9/S1/S3a/S3b/S5/S11:
  - `compose.yml` + `Dockerfile.proxy`: pinned Juice Shop digest, isolated
    `attacker_net` (`10.200.10.0/24`) and `app_net` (`10.200.20.0/24`) both
    `internal: true`, fixed zone IPs, no host port on Juice Shop, reset via
    down/up recreate.
  - `docker_lab.py`: compose control, egress/internal checks, wait-ready,
    smoke helper.
  - `proxy.py`: stdlib reverse proxy, JSONL access log, allow-listed
    block/revoke/throttle control endpoints with optional token.
  - `actuators.py`: closed allow-list executor, `--approve` gate, fixed-argv
    DockerBackend, failure logging, token digest redaction.
  - `telemetry.py`: versioned `real_lab`/`wall_clock` records, secret
    redaction, proxy/Juice Shop/eBPF normalizers, JSONL load/write.
  - `runner.py`: seeded D7 episode runner, wall-clock timings, JSONL
    observation/decision/execution records, optional telemetry log and D9
    executor, `--defender` and `--twin-model` CLI options.
  - `cage4_adapter.py` + `policy.py`: CAGE4-shaped env facade, log-derived
    host/vector mapper, action-index decode, rule baseline and learned
    defender behind one API; Athena checkpoint loads locally.
  - `twin_policy.py`: retraining-in-twin attempt (numpy softmax over
    log-derived features with rule teacher); not a claimed performance win.
  - `ebpf.py` + `ebpf/README.md`: blocker report, connect/exec/open event
    normalization, `proxy_access` fallback.
  - `fidelity.py`: twin-vs-lab outcome agreement/divergence comparison.
- `red/attacks/planner.py`: S2 planner CLI wired to the existing bounded
  planner (`python -m red.attacks.planner --model ...`).
- `.github/workflows/lab-smoke.yml`: S12 CI compose smoke workflow.
- `environment/tests/`: **37 fixture tests** covering the twin, telemetry,
  proxy (real local ephemeral HTTP servers), actuators, compose topology,
  runner, CAGE4 mapper/Athena geometry, twin retraining, eBPF fallback,
  fidelity and S2 CLI.

## Validation actually run

- `./.venv-train/bin/python -m pytest environment/tests red/tests -q`:
  **116 passed** (37 new environment tests + existing Red suite; one existing
  warning). No live network/Docker external target used.
- `python -m compileall -q environment red/attacks`: OK.
- `python scripts/check_source.py`: run after staging (see final report).
- Local Athena smoke through `LearnedLabDefender`
  (`bc_fact_attn1_20261002/0`): loaded with 51-host/17-wide/155-action
  geometry and selected CAGE4 `Remove` -> lab `block_ip` on a fixture lab
  observation. This is an integration smoke, not transfer evidence.
- Twin retraining CLI smoke with 2 train / 2 eval seeds (wrote only `/tmp`):
  28 samples, feature dim 21, actions monitor/detect/block_ip/restart; eval
  mean twin reward -2.0 with compromised episodes still 2. Honest finding: the
  tiny rule-teacher softmax learns the mapped controls but does not yet
  contain the initial compromise in the twin reward; no claim of improvement.
- eBPF probe: `available=false`, blockers `not_root`, `missing_clang`,
  `missing_bpftool`, BTF present; fallback `proxy_access`.

## Not verified / blockers

- **Live Docker D5/D6/D7/D9/S12** could not run: `/var/run/docker.sock` is
  absent (`docker info` fails: no such file or directory) and no passwordless
  sudo. Start the daemon (`sudo systemctl start docker` or equivalent), then
  follow `environment/lab/README.md`; CI workflow is unrun here.
- **eBPF S3b execution** is blocked by privileges/toolchain; only fixture
  normalization and fallback are tested.
- **S2 live Ollama run** not performed; CLI is fixture-tested with a fake
  client. Existing Red README caveat remains that Juice Shop attack paths are
  candidate/previous real-run evidence is in `runs/lab_demo_real*.jsonl`.
- No weights, run artifacts, logs or `/tmp` smoke outputs are tracked; `runs/`,
  `results/` and `blue/results/` stay ignored.

## Next concrete step

Start Docker, run the `environment/lab/README.md` live command sequence
(`up` -> `wait-ready` -> `egress-check` -> `internal-check` -> D6 -> D7 ->
teardown), record whether SQLi succeeds on the pinned digest and whether
`egress-check` returns `denied=true`, then update this status with measured
wall-clock timings and live results.
