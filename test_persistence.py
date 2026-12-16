#!/usr/bin/env python
import sys, os, json
sys.path.insert(0, r'C:\cyberally\cage-challenge-4')
sys.path.insert(0, r'C:\cyberally')

from environment.owasp.policy_adaptation import PolicyAdaptationEngine, adapt_policy_from_episode
from environment.owasp.experience_store import ExperienceStore, ExperienceRecord
from environment.owasp.policy_manager import PolicyManager, create_initial_policy

store_path = 'persist_test1.json'
store2_path = 'persist_test1_new.json'
policy_path = 'policy_state1.json'

try:
    # Cleanup any stale files before starting
    for f in [store_path, store2_path, policy_path]:
        if os.path.exists(f):
            os.remove(f)

    # First run: create initial baseline policy, adapt from episode, and save
    store = ExperienceStore(storage_path=store_path, max_episodes=20)
    engine = PolicyAdaptationEngine(
        store,
        adaptation_rate=0.1,
        minimum_attempts=3,
        epsilon=0.1,
        policy_store_path=policy_path,
    )
    mgr = PolicyManager(policy_store_path=policy_path, max_versions=5)

    initial_ver = create_initial_policy(engine, mgr)
    print('=== FIRST RUN ===')
    print('Initial baseline version:', initial_ver)
    print('Initial engine current_policy_version:', engine.current_policy_version)
    print('Initial preferences:', dict(engine.action_preferences))

    assert initial_ver == 'v1.0.0', f"Expected initial version v1.0.0, got {initial_ver}"

    # Simulate an episode and adapt with manager so a new policy version is created
    record = ExperienceRecord(episode_number=1, use_real_app=False, scenario_name='test')
    record.steps = 5
    record.total_red_reward = 4.0
    record.total_blue_reward = 2.0
    record.final_state = {'compromised': False, 'admin_access': False, 'attacker_blocked': True}
    record.restoration_success = True
    record.red_actions = [{'safe_action': 'test_xss', 'success': True, 'evidence': 'test'} for _ in range(5)]
    record.red_fallback_reasons = [None] * 5
    record.client_types = ['OllamaClient'] * 5
    record.decision_history = [
        {
            'decision': d + 1,
            'selected_action': 'test_xss',
            'fallback_reason': None,
            'client_used': 'OllamaClient',
            'red_reward': 1.0,
            'blue_reward': 0.5,
        }
        for d in range(5)
    ]

    adapted_ver = adapt_policy_from_episode(engine, record, manager=mgr)
    print('After adaptation + save:')
    print('  adapted_ver:', adapted_ver)
    print('  engine.current_policy_version:', engine.current_policy_version)
    print('  mgr.current_policy version:', mgr.current_policy['version'])
    print('  mgr.policy_history versions:', [h['version'] for h in mgr.policy_history])

    assert adapted_ver == 'v2.0.0', f"Expected adapted version v2.0.0, got {adapted_ver}"
    assert engine.current_policy_version == 'v2.0.0', (
        f"Engine version not synchronized: {engine.current_policy_version}"
    )
    assert mgr.current_policy['version'] == 'v2.0.0', (
        f"Manager current_policy version mismatch: {mgr.current_policy['version']}"
    )

    # Verify saved JSON on disk contains the advanced version and preferences
    with open(policy_path, 'r') as f:
        saved_data = json.load(f)
    assert saved_data['current']['version'] == 'v2.0.0', "Saved current version mismatch"
    saved_prefs = saved_data['current']['data'].get('action_preferences', {})
    assert saved_prefs.get('test_xss') == {'successes': 5, 'total': 5}, (
        f"Saved test_xss preferences mismatch: {saved_prefs}"
    )

    # Now simulate a RESTART: create a NEW engine with a NEW store pointing to the same policy file
    print('\n=== SECOND RUN (simulating restart) ===')
    store2 = ExperienceStore(storage_path=store2_path, max_episodes=20)
    engine2 = PolicyAdaptationEngine(
        store2,
        adaptation_rate=0.1,
        minimum_attempts=3,
        epsilon=0.1,
        policy_store_path=policy_path,
    )
    print('After new init:')
    print('  engine2.current_policy_version:', engine2.current_policy_version)
    print('  engine2 preferences loaded:', dict(engine2.action_preferences))

    assert engine2.current_policy_version == 'v2.0.0', (
        f"Expected persisted version v2.0.0 after restart, got {engine2.current_policy_version}"
    )
    assert 'test_xss' in engine2.action_preferences, "test_xss preferences NOT loaded after restart"
    assert engine2.action_preferences['test_xss'] == {'successes': 5, 'total': 5}, (
        f"Unexpected test_xss preferences after restart: {engine2.action_preferences['test_xss']}"
    )
    print('  SUCCESS: Policy version (v2.0.0) and preferences persisted across restart!')
finally:
    # Cleanup
    for f in [store_path, store2_path, policy_path]:
        if os.path.exists(f):
            os.remove(f)
    print('\nCleanup done')
