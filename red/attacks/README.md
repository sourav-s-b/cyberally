# D6 attack modules (Red)

Scripted HTTP attack probes for the isolated OWASP lab (task **D6**). They are
the attacker-side counterpart to Rohit's D4/D5 lab and the input to S2's
LLM-over-HTTP planner.

Status: **scaffold** — deterministic checks and logging work against fixtures;
live wiring is blocked on the D5 Juice Shop container and D4/D2 sign-off.

## Modules

| Attack ID | D4 action | Requires | Deterministic success check |
|---|---|---|---|
| `sqli-product-search` | `sql_injection` | `api_discovered` | probe returns **more** product rows than a no-match control |
| `broken-auth-whoami` | `broken_authentication` | `application_discovered` | no-header control is 401/403 **and** forged-token probe returns 200 with a user email |
| `idor-user-object` | `idor` | `api_discovered` | other-user object is 200 with an email **different** from the authenticated user's |
| `xss-product-review` | `xss` | `application_discovered` | submitted `<script>MARKER</script>` is returned **unescaped** on the product reviews page |

Action/prerequisite strings mirror `environment/owasp/{actions,vulnerabilities}.py`
on `origin/environment/owasp-juice-shop`; reconcile when D4 lands.

## Safety

`UrllibTransport` refuses any target that is not loopback, RFC1918/private,
link-local, or explicitly listed in `--allow-host`. D6 is only for the project's
isolated lab; never run it against external systems.

## Run

```powershell
# list modules
.\.venv-train\Scripts\python.exe -m red.attacks.runner --list

# against the D5 lab once it exists (example)
.\.venv-train\Scripts\python.exe -m red.attacks.runner `
  --base-url http://127.0.0.1:3000 `
  --discovered application_discovered api_discovered `
  --param idor_token=<lab-token> --param idor_own_user_id=1 --param idor_target_user_id=2 `
  --episode-id d6-lab-1 --seed 7606 `
  --log runs/d6/d6-lab-1.jsonl

# tests (no network; scripted responses)
.\.venv-train\Scripts\python.exe -m pytest red/tests/test_attacks.py -q
```

Each JSONL row is timestamped (UTC ISO-8601) and records the attack, action,
success/skip, reason, request paths, body hashes and response status/length —
never secrets and never privileged simulator truth.

## S2 planner (module selection only)

`red.attacks.planner` wraps the D6 modules in a bounded LLM planner: the model
picks an available `attack_id` and at most the allow-listed identifier/token
parameters (`idor_token`, `idor_*_user_id`, `xss_product_id`). It cannot supply
raw payloads (`sqli_payload`, `xss_marker` are rejected). Every plan is
validated before execution; rejected proposals are recorded, never run.
`run_planned_episode` writes a per-turn trace with parameter **keys** only,
planner/attack latency and `executed_invalid_actions: 0`. No live Ollama/model
run is claimed here; tests use a fixture client and transport.

```powershell
.\.venv-train\Scripts\python.exe -m pytest red/tests/test_attack_planner.py -q

# S2 CLI (requires a local Ollama model; planner budgets/validation apply):
.\.venv-train\Scripts\python.exe -m red.attacks.planner `
  --model <installed-local-model> --base-url http://127.0.0.1:3000 `
  --episode-id s2-lab --seed 0 --max-attacks 4 `
  --attack-log runs/d6/s2-attacks.jsonl --trace-log runs/d6/s2-trace.jsonl
```

See `environment/lab/README.md` for the D4/D5/D7/D8/D9 lab runner, the
CAGE4-to-lab mapper/Athena adapter, the twin retraining attempt and the
`proxy_access`/eBPF telemetry notes. Live Docker D6/D7 was verified on
2026-12-29 (SQLi confirmed on the pinned digest; broken-auth/XSS false; IDOR
still skipped without a token). Live eBPF and live Ollama S2 remain unverified.

## Not done yet

- Live Juice Shop paths/payloads are **candidate** until D5 freezes the image;
  validate and version them against the real container.
- IDOR needs a real lab token; without it the runner records `skipped`.
- No live end-to-end S2 run (real Ollama + D5 container); the planner is
  tested with fixture clients and transports. D7 episode-runner integration is
  still pending.
