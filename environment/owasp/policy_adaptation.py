"""Policy Adaptation Engine for Cyber Ally self-evolving mechanism.

Uses experience-based learning to adjust Red agent action preferences
and improve future decision-making. The adaptation is:
- Experience-based: learns from previous episode outcomes
- Explainable: simple success/failure statistics
- Safe: action preferences remain within valid catalogue
- Incremental: gradual updates, not radical policy changes
- Persistent: policy state survives Python process restarts
"""

import json
import os
from collections import defaultdict


class PolicyAdaptationEngine:
    """Experience-based policy adaptation engine for the Red agent."""

    def __init__(self, experience_store, adaptation_rate=0.1,
                 minimum_attempts=3, epsilon=0.1, policy_store_path=None):
        self.experience_store = experience_store
        self.adaptation_rate = adaptation_rate
        self.minimum_attempts = minimum_attempts
        self.epsilon = epsilon

        # Action preference tracking: {safe_action: {"successes": int, "total": int}}
        self.action_preferences = defaultdict(lambda: {"successes": 0, "total": 0})

        # Track which actions have been tried and their outcomes
        self._action_outcome_history = defaultdict(list)

        # Policy version tracking
        self.current_policy_version = "v1.0.0"
        self.policy_history = []  # [(version, timestamp, changes, performance_delta)]

        # Base preferences (equal starting preferences)
        self._base_preferences = {}

        # --- Load latest saved policy from PolicyManager if available ---
        # Try to load the latest policy version to persist adaptation across restarts
        try:
            from environment.owasp.policy_manager import PolicyManager

            # Initialize loading variables
            loaded_version = None
            loaded_preferences = None
            loaded_history = None

            # Determine the policy file to load
            if policy_store_path:
                # When policy_store_path is explicitly provided, only load from that file
                # to avoid selecting unrelated JSON files from other directories
                policy_file_path = os.path.abspath(policy_store_path)
            else:
                # Determine search directories for policy files (fallback behavior)
                search_dirs = []

                # 1. If policy_store_path is explicitly provided, use only that directory
                if policy_store_path:
                    search_dirs.append(policy_store_path)
                else:
                    # Also check the experience store's directory
                    experience_dir = os.path.dirname(os.path.abspath(experience_store.storage_path))
                    if experience_dir not in search_dirs:
                        search_dirs.append(experience_dir)

                    # Check current working directory as fallback
                    cwd = os.getcwd()
                    if cwd not in search_dirs:
                        search_dirs.append(cwd)

                    # Check the directory above the experience store
                    above_dir = os.path.dirname(experience_dir)
                    if above_dir not in search_dirs:
                        search_dirs.append(above_dir)

                # Use the first search directory (or policy_store_path) as the directory to search
                # When policy_store_path is provided, use just that path; otherwise use CWD
                if policy_store_path:
                    search_dir = policy_store_path
                else:
                    search_dir = os.getcwd()

            # Load from the specific policy file if policy_store_path is provided
            if policy_store_path:
                policy_file_path = os.path.abspath(policy_store_path)
                if os.path.exists(policy_file_path):
                    try:
                        with open(policy_file_path, 'r') as pf_f:
                            pdata = json.load(pf_f)
                        # Check if this is a policy file (has 'versions' key)
                        versions = pdata.get('versions', [])
                        current_entry = pdata.get('current')
                        if isinstance(current_entry, dict) and current_entry.get('version'):
                            latest = current_entry
                        elif versions and isinstance(versions, list) and len(versions) > 0:
                            latest = versions[-1]
                        else:
                            latest = None
                        if isinstance(latest, dict):
                            if True:
                                candidate_version = latest.get('version')
                                candidate_data = latest.get('data', {})
                                # Action preferences could be stored as list (old format) or dict (new format)
                                if not isinstance(candidate_data, dict):
                                    candidate_data = {}

                                # Detect format: data may have 'action_preferences' key (new format)
                                # or actions stored directly as keys (old format / PolicyManager format)
                                if 'action_preferences' in candidate_data:
                                    candidate_preferences = candidate_data['action_preferences']
                                else:
                                    # PolicyManager / direct format: data IS the action preferences dict
                                    candidate_preferences = candidate_data

                                # Convert list format to dict if needed
                                if isinstance(candidate_preferences, list):
                                    # Old format: list of {action, success_rate, total_attempts, success_count}
                                    converted = {}
                                    for item in candidate_preferences:
                                        if not isinstance(item, dict):
                                            continue
                                        action_name = item.get('action', '')
                                        if action_name:
                                            converted[action_name] = {
                                                "successes": item.get('success_count', 0),
                                                "total": item.get('total_attempts', 0)
                                            }
                                    candidate_preferences = converted

                                # Use the loaded preferences
                                loaded_version = candidate_version
                                loaded_preferences = candidate_preferences
                                # Also try to get history from the original data
                                if isinstance(latest, dict):
                                    loaded_history = latest.get('history', [])
                                else:
                                    loaded_history = []
                    except (json.JSONDecodeError, KeyError, TypeError, OSError, AttributeError):
                        pass
                # If file doesn't exist or is invalid, remain with baseline v1.0.0
            else:
                # Fallback: search through directories (original behavior)
                for search_dir in search_dirs:
                    try:
                        json_files = [f for f in os.listdir(search_dir) if f.endswith('.json')]
                    except PermissionError:
                        json_files = []

                    possible_policy_files = [
                        os.path.join(search_dir, 'policy_manager.json'),
                        os.path.join(search_dir, 'policy_versions.json'),
                        os.path.join(search_dir, 'policy_store.json'),
                    ]
                    possible_policy_files.extend(json_files)

                    for pf in possible_policy_files:
                        try:
                            filepath = os.path.join(search_dir, pf)
                            if not os.path.exists(filepath):
                                continue
                            with open(filepath, 'r') as pf_f:
                                pdata = json.load(pf_f)
                            # Check if this is a policy file (has 'versions' key)
                            versions = pdata.get('versions', [])
                            if not versions or not isinstance(versions, list):
                                continue
                            # Use the latest version from this file
                            latest = versions[-1]  # Latest version should be the most recent
                            if not isinstance(latest, dict):
                                continue
                            candidate_version = latest.get('version')
                            candidate_data = latest.get('data', {})
                            # Action preferences could be stored as list (old format) or dict (new format)
                            if not isinstance(candidate_data, dict):
                                continue

                            # Detect format: data may have 'action_preferences' key (new format)
                            # or actions stored directly as keys (old format / PolicyManager format)
                            if 'action_preferences' in candidate_data:
                                candidate_preferences = candidate_data['action_preferences']
                            else:
                                # PolicyManager / direct format: data IS the action preferences dict
                                candidate_preferences = candidate_data

                            # Convert list format to dict if needed
                            if isinstance(candidate_preferences, list):
                                # Old format: list of {action, success_rate, total_attempts, success_count}
                                converted = {}
                                for item in candidate_preferences:
                                    if not isinstance(item, dict):
                                        continue
                                    action_name = item.get('action', '')
                                    if action_name:
                                        converted[action_name] = {
                                            "successes": item.get('success_count', 0),
                                            "total": item.get('total_attempts', 0)
                                        }
                                candidate_preferences = converted

                            # Use the latest version across all files found
                            if loaded_version is None or self._version_order(candidate_version) > self._version_order(loaded_version):
                                loaded_version = candidate_version
                                loaded_preferences = candidate_preferences
                                # Also try to get history from the original data
                                if isinstance(latest, dict):
                                    loaded_history = latest.get('history', [])
                                else:
                                    loaded_history = []
                        except (json.JSONDecodeError, KeyError, TypeError, OSError, AttributeError):
                            continue

            if loaded_version is not None and loaded_preferences is not None:
                # Load the saved policy version and preferences
                self.current_policy_version = loaded_version
                # Restore action preferences (ensure keys exist in action_preferences)
                for action, pref_data in loaded_preferences.items():
                    self.action_preferences[action] = {
                        "successes": pref_data.get("successes", 0),
                        "total": pref_data.get("total", 0)
                    }
                # Also restore policy_history if available
                if loaded_history is not None:
                    self.policy_history = loaded_history
                print(f"Loaded saved policy version {loaded_version} from disk")
            else:
                print("No saved policy found - starting with baseline v1.0.0")
        except Exception as e:
            print(f"Could not load saved policy: {e} - starting with baseline v1.0.0")
        # -------------------------------------------------------

    def _version_order(self, version_str):
        """Get a comparable version number from a version string like 'v1.1.0'."""
        try:
            # Strip 'v' prefix and parse as tuple of ints
            nums = version_str.lstrip('v').split('.')
            return tuple(int(n) for n in nums)
        except (ValueError, AttributeError):
            return (0, 0, 0)

    def preferences_summary(self):
        """Get a summary of all action preferences."""
        summary = []
        for action in sorted(self.action_preferences.keys(),
                            key=lambda a: self.action_preferences[a]["total"],
                            reverse=True):
            pref = self.action_preferences[action]
            total = pref["total"]
            success_rate = pref["successes"] / total if total > 0 else 0.0
            summary.append({
                "action": action,
                "success_rate": round(success_rate, 3),
                "total_attempts": total,
                "success_count": pref["successes"]
            })
        return summary

    def get_action_preference(self, action):
        """Get the success rate for a specific action."""
        if action in self.action_preferences:
            pref = self.action_preferences[action]
            total = pref["total"]
            return pref["successes"] / total if total > 0 else 0.0
        return 0.0

    def update_from_episode(self, record):
        """Update action preferences from an episode record."""
        for action_record in record.red_actions:
            action = action_record["safe_action"]
            success = action_record["success"]
            self.action_preferences[action]["total"] += 1
            if success:
                self.action_preferences[action]["successes"] += 1

    def select_action_with_epsilon(self, available_actions, rng):
        """Select an action using epsilon-greedy strategy based on learned preferences.

        :param available_actions: list of action names available in current state
        :param rng: random number generator (numpy or random)
        :return: selected action name
        """
        # Filter to only available actions
        available_prefs = {}
        for action in available_actions:
            if action in self.action_preferences:
                pref = self.get_action_preference(action)
                available_prefs[action] = pref
            else:
                # Neutral preference for unseen actions
                available_prefs[action] = 0.5

        if not available_prefs:
            return rng.choice(available_actions) if available_actions else "Sleep"

        # Epsilon-greedy: with probability epsilon, explore
        if rng.random() < self.epsilon:
            # Exploration: choose randomly from available actions
            # but bias toward actions with fewer attempts
            min_total = min(available_prefs.values(), default=0)
            # Add a small bonus for actions with fewer attempts
            exploration_weights = {}
            for action, pref in available_prefs.items():
                exploration_weights[action] = pref * 10 + (min_total - available_prefs[action] + 1)
            total_weight = sum(exploration_weights.values())
            if total_weight > 0:
                pick = rng.random() * total_weight
                for action, weight in exploration_weights.items():
                    pick -= weight
                    if pick <= 0:
                        return action
            return rng.choice(available_actions)

        # Exploitation: choose action with highest success rate
        best_action = max(available_prefs, key=available_prefs.get)
        return best_action

    def adapt_policy_from_episode(self, record):
        """Adapt the policy based on an episode outcome.

        :param record: ExperienceRecord from the episode
        """
        # Update action preferences from the episode
        self.update_from_episode(record)

        # Increment episode count in experience store
        self.experience_store.experiences.append({
            "episode_number": record.episode_number,
            "use_real_app": record.use_real_app,
            "action_preferences": self.preferences_summary(),
            "policy_version": self.current_policy_version,
        })

    def __str__(self):
        return (f"PolicyAdaptationEngine({self.current_policy_version},\n"
                f"  preferences={len(self.action_preferences)} actions)")

    def get_adaptation_info(self):
        """Get adaptation engine state as a dict for display/export.

        :return: dict with current policy version, episodes learned,
                 epsilon, adaptation rate, and preference summary
        """
        return {
            "current_policy_version": self.current_policy_version,
            "total_episodes_learned": len(self.experience_store.experiences),
            "epsilon": self.epsilon,
            "adaptation_rate": self.adaptation_rate,
            "action_preferences": self.preferences_summary(),
        }



def adapt_policy_from_episode(engine, record, manager=None):
    """Adapt the policy based on an episode outcome and create a new policy version.

    This function:
    - Updates action preferences from the episode outcome
    - Creates a new policy version via the PolicyManager if a manager is provided
    - Synchronizes the adaptation engine's active version with the saved policy

    :param engine: PolicyAdaptationEngine instance
    :param record: ExperienceRecord from the episode
    :param manager: PolicyManager instance (optional; if not provided,
                    no policy version is created)
    :return: new version string if manager provided, None otherwise
    """
    # Update action preferences from the episode
    engine.update_from_episode(record)

    # If a PolicyManager is provided, create a new policy version
    if manager is not None:
        from environment.owasp.policy_manager import save_adapted_policy
        # Create new policy version and synchronize engine version
        saved_ver = save_adapted_policy(manager, engine,
            description="Policy adaptation based on episode experience")
        return saved_ver

    return None
