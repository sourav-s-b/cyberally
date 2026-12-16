import time

from red.llm_agent import LLMConfig, OllamaClient, LLMRedAgent

from environment.owasp.env import OWASPEnvironment
from environment.owasp.action_space import build_action_space
from environment.owasp.red_observation import build_red_observation
from environment.owasp import juice_shop_integration
from environment.owasp.juice_shop_integration import (
    execute_safe_red_action,
    detect_integration_mode,
    discover_application,
    SAFE_RED_ACTIONS,
)
from environment.owasp.blue_policy_adapter import OWASPBluePolicyAdapter


SAFE_ACTION_MAP = {
    "DiscoverRemoteSystems": "discover_application",
    "AggressiveServiceDiscovery": "discover_application",
    "StealthServiceDiscovery": "test_xss",
    "ExploitRemoteService": "test_sql_injection",
    "PrivilegeEscalate": "test_login",
}


def print_state(state):
    print("\nOWASP STATE")
    print("-" * 50)

    print(f"application_discovered = {state.application_discovered}")
    print(f"api_discovered         = {state.api_discovered}")
    print(f"user_access            = {state.user_access}")
    print(f"admin_access           = {state.admin_access}")
    print(f"compromised            = {state.compromised}")
    print(f"attack_detected        = {state.attack_detected}")
    print(f"attacker_blocked       = {state.attacker_blocked}")
    print(f"incident_active        = {state.incident_active}")


def main():
    print("=" * 70)
    print("INTEGRATED OWASP RED + BLUE EPISODE")
    print("=" * 70)

    # ---------------------------------------------------------
    # DETECT INTEGRATION MODE AND SETUP
    # ---------------------------------------------------------
    use_real_app = bool(detect_integration_mode())

    if use_real_app:
        print(f"\n[INFO] Real HTTP integration mode: {juice_shop_integration.integration_mode}")
        discovered = discover_application()
        print(f"[INFO] Real Juice Shop discovery: {discovered}")
        print("[INFO] Note: Blue defensive actions update simulated state only (no HTTP-level block/restore).")
    else:
        print(f"\n[INFO] Simulated OWASP environment mode (integration_mode={juice_shop_integration.integration_mode})")

    # ---------------------------------------------------------
    # OWASP ENVIRONMENT & AGENTS
    # ---------------------------------------------------------
    environment = OWASPEnvironment(max_steps=30)
    environment.reset()
    state = environment.state

    config = LLMConfig(
        model="llama3.1:8b",
        timeout_seconds=60,
    )
    client = OllamaClient(config)
    red = LLMRedAgent(
        name="red_agent",
        config=config,
        client=client,
    )

    action_space = build_action_space("red_agent")
    blue = OWASPBluePolicyAdapter(agent="blue_agent_0")

    red_observation = build_red_observation(state)
    print("\nINITIAL RED OBSERVATION")
    print(red_observation)

    restoration_success = False

    # ---------------------------------------------------------
    # EPISODE
    # ---------------------------------------------------------
    for step in range(1, 21):
        print("\n")
        print("=" * 70)
        print(f"STEP {step}")
        print("=" * 70)

        # =====================================================
        # RED TURN (LLM-DRIVEN)
        # =====================================================
        if not state.attacker_blocked:
            print("\n[RED] Asking LLM-driven Red agent...")
            red_action = red.get_action(red_observation, action_space)
            action_name = red_action.__class__.__name__
            red_last = red.last_decision
            client_used = red_last["client_used"] if red_last else "unknown"
            fallback_reason = red_last.get("fallback_reason") if red_last else None
            print(f"[RED] Selected: {action_name} (client={client_used}, fallback={fallback_reason})")

            if use_real_app:
                # Real HTTP mode: map CAGE4 action to safe OWASP HTTP action; unmapped -> noop
                safe_action = SAFE_ACTION_MAP.get(action_name, "noop")
                if safe_action in SAFE_RED_ACTIONS:
                    print(f"[RED][REAL HTTP] Executing safe action: {safe_action}")
                    real_result = execute_safe_red_action(safe_action)
                    print(
                        f"[RED][REAL HTTP] request_sent={real_result['request_sent']}, "
                        f"http_response={real_result['http_response_received']}, "
                        f"vuln_confirmed={real_result['vulnerability_confirmed']}, "
                        f"success={real_result['success']}"
                    )
                    print(f"[RED][REAL HTTP] Evidence: {real_result['evidence'][:200]}")

                    # Only reflect confirmed actions in simulated state if applicable
                    if safe_action == "discover_application" and real_result["success"]:
                        state.application_discovered = True
                    if real_result["vulnerability_confirmed"]:
                        environment.execute_red_action(red_action)

                    red_observation = build_red_observation(
                        state,
                        success=real_result["success"],
                        action=red_action,
                        evidence=real_result.get("evidence", ""),
                        test_action=safe_action,
                        endpoint=real_result.get("action_name", safe_action),
                        http_status=None,
                        attack_evidence=real_result.get("evidence", "")[:200],
                        timestamp=time.time(),
                    )
                else:
                    print(f"[RED][REAL HTTP] Unmapped action '{action_name}' -> noop (no HTTP request sent)")
                    red_observation = build_red_observation(
                        state,
                        success=False,
                        action=red_action,
                        evidence="Unmapped CAGE4 action mapped to noop",
                        test_action="noop",
                        endpoint=None,
                        http_status=None,
                        attack_evidence=None,
                        timestamp=time.time(),
                    )
            else:
                # Simulated mode: execute through OWASPEnvironment state machine
                print(f"[RED][SIMULATED] Executing {action_name} in OWASPEnvironment")
                red_result = environment.execute_red_action(red_action)
                print(f"[RED][SIMULATED] Result: {red_result}")

                red_observation = build_red_observation(
                    state,
                    success=red_result,
                    action=red_action,
                    evidence=f"Simulated OWASP execution result: {red_result}",
                    test_action=action_name,
                    endpoint=None,
                    http_status=None,
                    attack_evidence=None,
                    timestamp=time.time(),
                )
        else:
            print("\n[RED] Attacker is blocked. Red turn skipped.")

        print_state(state)

        # =====================================================
        # BLUE TURN
        # =====================================================
        print("\n[BLUE] Asking existing HybridBluePolicy...")
        blue_index, blue_cage4_action, blue_owasp_action = blue.select_action(state)

        print(f"[BLUE] Action index: {blue_index}")
        print(f"[BLUE] CAGE4 action: {blue_cage4_action}")
        print(f"[BLUE] OWASP action: {blue_owasp_action}")

        blue_result = blue.execute_action(
            environment,
            blue_cage4_action,
            blue_owasp_action,
        )
        print(f"[BLUE] Result: {blue_result}")
        print_state(state)

        # =====================================================
        # RESTORATION CHECK
        # =====================================================
        restoration_success = (
            state.attacker_blocked
            and not state.incident_active
            and not state.compromised
            and not state.admin_access
        )

        if restoration_success:
            print("\n" + "=" * 70)
            print("INCIDENT RESTORED SUCCESSFULLY (SIMULATED OWASP STATE)")
            if use_real_app:
                print("Note: Real HTTP container blocking/restoration is NOT implemented.")
            print("=" * 70)
            break

        if state.attacker_blocked:
            print("\n[INFO] Attacker is blocked, but restoration is not complete. Continuing.")

        if state.admin_access and not state.attacker_blocked:
            print("\n[WARNING] Red has achieved admin access. Continuing so Blue can respond.")

    # ---------------------------------------------------------
    # FINAL RESULT
    # ---------------------------------------------------------
    print("\n")
    print("=" * 70)
    print("FINAL EPISODE RESULT")
    print("=" * 70)
    print(f"Integration mode    = {'real_http' if use_real_app else 'simulated'}")
    print_state(state)
    print(f"\nrestoration_success = {restoration_success}")

    if not restoration_success:
        print("\n[WARNING] Restoration was not confirmed within the episode limit.")

    print("\nEVENT LOG")
    print("-" * 50)
    for index, event in enumerate(state.events, start=1):
        print(f"{index}. {event}")

    print("\n")
    print("=" * 70)
    print("INTEGRATED EPISODE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
