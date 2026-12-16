
from environment.owasp.cage4_scenario import OWASPScenarioGenerator
from CybORG import CybORG


def main():
    generator = OWASPScenarioGenerator()
    cyborg = CybORG(
        scenario_generator=generator,
        seed=42,
    )

    print("\n=== CAGE4 OWASP Scenario Test ===")

    for agent_name in ["red_agent", "blue_agent"]:
        print(f"\n--- Agent: {agent_name} ---")

        observation = cyborg.get_observation(agent_name)
        print("Observation retrieved successfully.")
        print("Observation:", observation)
        assert "juice-shop" in observation, f"{agent_name} observation missing juice-shop"

        action_space = cyborg.get_action_space(agent_name)
        print("Action space retrieved successfully.")
        print("Action space:", action_space)
        assert action_space["session"].get(0) is True, f"{agent_name} session 0 not active in action_space"
        assert 3000 in action_space["port"], f"{agent_name} port 3000 missing from action_space"


if __name__ == "__main__":
    main()
