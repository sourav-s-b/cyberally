#!/usr/bin/env python
"""Rollback verification test."""
import sys, os, json
sys.path.insert(0, r'C:\cyberally\cage-challenge-4')
sys.path.insert(0, r'C:\cyberally')

from environment.owasp.policy_manager import PolicyManager
from environment.owasp.policy_adaptation import PolicyAdaptationEngine
from environment.owasp.experience_store import ExperienceStore
import numpy as np

print('=' * 60)
print('ROLLBACK VERIFICATION TEST')
print('=' * 60)
print()

policy_file = 'rollback_demo.json'
engine_store_file = 'rollback_test_engine.json'

try:
    for f in [policy_file, engine_store_file]:
        if os.path.exists(f):
            os.remove(f)

    # Create 3 versions with different action preferences (v1.0.0, v2.0.0, v3.0.0)
    mgr = PolicyManager(policy_store_path=policy_file, max_versions=10)

    print('Step 1: Create 3 policy versions with different preferences')
    created_versions = []
    for i in range(3):
        prefs = {'action' + str(i): {'successes': 5 + i, 'total': 5 + i}}
        ver = mgr.save_policy(prefs, description='Version ' + str(i + 1))
        created_versions.append(ver)
        print('  Created version: ' + ver + ' with preferences: ' + str(prefs))

    assert created_versions == ['v1.0.0', 'v2.0.0', 'v3.0.0'], (
        f"Unexpected created versions: {created_versions}"
    )

    print()
    print('Step 2: Current version and history')
    print('  Current:', mgr.current_policy['version'])
    print('  History:', [h['version'] for h in mgr.policy_history])
    assert mgr.current_policy['version'] == 'v3.0.0'

    # Roll back to an existing version (v1.0.0)
    target_version = 'v1.0.0'
    print()
    print(f'Step 3: Rollback to {target_version}')
    result = mgr.rollback_to_version(target_version)
    print('  Rollback result:', result)
    if not result:
        print(f'  FAIL: Expected rollback to {target_version} to succeed')
        sys.exit(1)

    print('  Current after rollback:', mgr.current_policy['version'])
    print('  History after rollback:', [h['version'] for h in mgr.policy_history])
    assert mgr.current_policy['version'] == target_version, (
        f"Expected current version {target_version}, got {mgr.current_policy['version']}"
    )
    assert [h['version'] for h in mgr.policy_history] == ['v1.0.0', 'v2.0.0', 'v3.0.0'], (
        f"Expected preserved history ['v1.0.0', 'v2.0.0', 'v3.0.0'], got {[h['version'] for h in mgr.policy_history]}"
    )

    # Check the policy data on disk for the rolled-back version
    print()
    print('Step 4: Verify rolled-back version preferences on disk')
    with open(policy_file, 'r') as f:
        data = json.load(f)
    print('  File current:', data['current']['version'])
    assert data['current']['version'] == target_version
    assert [v['version'] for v in data['versions']] == ['v1.0.0', 'v2.0.0', 'v3.0.0']
    print(f'  {target_version} data:', data['current']['data'])

    # Test loading rolled-back policy into PolicyAdaptationEngine
    print()
    print('Step 5: Test loading rolled-back preferences into PolicyAdaptationEngine')
    store = ExperienceStore(storage_path=engine_store_file, max_episodes=20)
    engine = PolicyAdaptationEngine(
        store,
        adaptation_rate=0.1,
        minimum_attempts=3,
        epsilon=0.1,
        policy_store_path=policy_file,
    )

    print('  Engine current_policy_version:', engine.current_policy_version)
    print('  Engine action_preferences:', dict(engine.action_preferences))

    assert engine.current_policy_version == target_version, (
        f"Expected engine version {target_version}, got {engine.current_policy_version}"
    )
    assert 'action0' in engine.action_preferences, "action0 missing after rollback"
    assert engine.action_preferences['action0'] == {'successes': 5, 'total': 5}, (
        f"Unexpected action0 preferences: {engine.action_preferences['action0']}"
    )
    assert 'action1' not in engine.action_preferences, "action1 should not be present after rollback to v1.0.0"
    assert 'action2' not in engine.action_preferences, "action2 should not be present after rollback to v1.0.0"
    print(f'  PASS: {target_version} preferences restored correctly (5/5)')

    # Step 6: Save a new policy after rollback and verify no version reuse/overwrite
    print()
    print('Step 6: Save new policy after rollback (must not reuse v2.0.0 or v3.0.0)')
    next_prefs = {'action3': {'successes': 8, 'total': 8}}
    next_ver = mgr.save_policy(next_prefs, description='Post-rollback version')
    print('  Next saved version:', next_ver)
    print('  History after next save:', [h['version'] for h in mgr.policy_history])
    assert next_ver == 'v4.0.0', f"Expected v4.0.0 (no reuse), got {next_ver}"
    assert [h['version'] for h in mgr.policy_history] == ['v1.0.0', 'v2.0.0', 'v3.0.0', 'v4.0.0']
    assert mgr.current_policy['version'] == 'v4.0.0'

    # Check action selection
    rng = np.random.RandomState(42)
    available_actions = ['action0', 'action1', 'action2', 'Sleep']
    selected = engine.select_action_with_epsilon(available_actions, rng)
    print('  Selected action with epsilon:', selected)
finally:
    for f in [policy_file, engine_store_file]:
        if os.path.exists(f):
            os.remove(f)

print()
print('=' * 60)
print('ROLLBACK TEST COMPLETE')
print('=' * 60)
