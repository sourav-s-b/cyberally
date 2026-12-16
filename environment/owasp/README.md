# OWASP Juice Shop + CAGE4 Environment (`environment/owasp`)

## 1. Project Architecture

This module integrates a simulated OWASP Juice Shop web-application defense scenario with the CAGE4/CybORG framework (`cage-challenge-4/`, kept unmodified).

- **Native CAGE4 Scenario Layer ([`cage4_scenario.py`](cage4_scenario.py)):** Defines a single-host `juice-shop` (`10.0.0.10`, subnet `10.0.0.0/24`) running an Apache2/Juice Shop web process on TCP port `3000`, with registered `red_agent` (`RED_ABSTRACT_SESSION`) and `blue_agent` (`BLUE_DRONE_SESSION`) sessions.
- **OWASP Simulation Layer ([`env.py`](env.py), [`state.py`](state.py), [`actions.py`](actions.py), [`observations.py`](observations.py), [`rewards.py`](rewards.py)):** Models application-layer OWASP incidents (`SQL_INJECTION`, `BROKEN_AUTHENTICATION`, `IDOR`, `XSS`), privilege escalation, and Blue defensive transitions (`MONITOR`, `DETECT`, `BLOCK`, `RESTORE`).
- **Adapters (`adapters/`, [`blue_policy_adapter.py`](blue_policy_adapter.py), [`red_observation.py`](red_observation.py)):** Bridges CAGE4 Red actions (`DiscoverRemoteSystems`, `AggressiveServiceDiscovery`, `ExploitRemoteService`, `PrivilegeEscalate`) and CAGE4's evidence-gated `HybridBluePolicy` + `BlueZoneTracker` into `OWASPEnvironment`.
- **Self-Evolving Mechanism ([`experience_store.py`](experience_store.py), [`policy_adaptation.py`](policy_adaptation.py), [`policy_manager.py`](policy_manager.py), [`reward_evaluator.py`](reward_evaluator.py), [`performance_tracker.py`](performance_tracker.py)):** Records episode outcomes, updates action preferences, manages monotonic policy versions (`v1.0.0`, `v2.0.0`, ...), and supports history-preserving rollback.
- **Optional HTTP Integration ([`juice_shop_integration.py`](juice_shop_integration.py)):** Connects to a local Docker Juice Shop container at `http://127.0.0.1:3000` for safe HTTP discovery and vulnerability probes.

## 2. Red and Blue Agent Responsibilities

- **Red Agent:** Discovers the application (`DISCOVER_APPLICATION`) and API (`DISCOVER_API`), triggers simulated application incidents (`SQL_INJECTION`, `BROKEN_AUTHENTICATION`, `IDOR`, `XSS`), and escalates to `admin_access` (`PRIVILEGE_ESCALATION`). In `test_integrated_episode.py`, `LLMRedAgent` (`OllamaClient`, `llama3.1:8b`) selects CAGE4 actions dynamically.
- **Blue Agent:** Uses role-scoped observations (never receiving hidden vulnerability flags or Red's internal credential flags) and `HybridBluePolicy` + `BlueZoneTracker`:
  1. `Analyse` → `BlueAction.DETECT`
  2. `Remove` → `BlueAction.BLOCK`
  3. `Analyse` (post-remediation verification) → re-confirms active threat (`already_detected`)
  4. `Restore` → `BlueAction.RESTORE`

## 3. Incident Lifecycle & Rewards

1. **Clean State:** `incident_active=False`, `compromised=False`, `attack_detected=False`, `attacker_blocked=False`. Premature `DETECT`/`BLOCK`/`RESTORE` actions are rejected with `0.0` reward.
2. **Simulated Incident:** Requires prior discovery and vulnerability exposure. Sets `incident_active=True`, `incident_type`, `compromised=True`, and relevant access flags. Red receives `+5.0`; Blue incurs `-10.0` per step while `compromised or incident_active` is `True`.
3. **Detection (`DETECT`):** Transitions `attack_detected=True` (`+3.0` once; repeated `DETECT` returns `"already_detected"` with no duplicate reward).
4. **Blocking (`BLOCK`):** Requires `attack_detected=True`. Sets `attacker_blocked=True` (`+5.0` once). Subsequent Red actions return `"attacker_blocked"` with `0.0` reward.
5. **Restoration (`RESTORE`):** Clears `incident_active`, `incident_type`, `compromised`, `user_access`, `authenticated`, and `admin_access` (`+5.0` once), stopping the `-10.0` per-step penalty. `attacker_blocked` remains `True`.

## 4. Persistence and Rollback

- `PolicyManager` generates monotonically increasing versions (`v1.0.0`, `v2.0.0`, ...) tracked via `next_version_num`.
- `rollback_to_version(target)` sets `current` to the target version while preserving full `versions` history; subsequent saves advance to `v4.0.0+` without reusing or overwriting rolled-back versions.
- `PolicyAdaptationEngine` loads `current` (falling back to `versions[-1]`) on startup when `policy_store_path` is provided.

## 5. Simulated vs. Real HTTP Integration

- Controlled by `USE_JUICE_SHOP_INTEGRATION` (`true`/`false`) and `detect_integration_mode()` probing `http://127.0.0.1:3000/`.
- **Simulated Mode:** Red actions execute directly in `OWASPEnvironment.execute_red_action()`, driving the full Red-to-Blue state machine.
- **Real HTTP Mode:** `execute_safe_red_action()` sends controlled HTTP probes to `127.0.0.1:3000` and reports `request_sent`, `http_response_received`, `vulnerability_confirmed`, and `defensive_action_verified` (`False`) separately.

## 6. Known Limitations

- **Blue defense is simulation-only:** `OWASPBluePolicyAdapter` and `OWASPEnvironment` update Python simulation state only; **no HTTP-level or container-level blocking/restoration is performed on the real Docker Juice Shop container**.
- **CAGE4 Port 3000:** Native CAGE4 `ExploitRemoteService` has no built-in exploit class for port `3000` and returns `success=False` at the host OS level; incidents are modeled at the OWASP application layer.
- **Unscripted LLM Ordering:** In `test_integrated_episode.py`, `LLMRedAgent` (`llama3.1:8b`) may choose `ExploitRemoteService` before `DiscoverRemoteSystems`, causing `OWASPEnvironment` to reject the exploit on preconditions.
- **Synthetic Demo Data:** `demonstrate_evolution.py` uses synthetic RNG episode records to illustrate adaptation mechanics, not measured results from live OWASP episodes.
