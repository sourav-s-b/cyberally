"""
Policy Manager for Cyber Ally self-evolving mechanism.

Manages policy versions, enables rollback, and tracks policy changes
over time. Provides a clear audit trail of what was changed and why.
"""

import json
import os
from datetime import datetime


class PolicyManager:
    """Manages policy versions for Cyber Ally's adaptive components.

    Supports:
    - Policy versioning (v1.0.0, v1.1.0, etc.)
    - Save/load policy states
    - Rollback to previous versions
    - Change audit trail
    - Performance-based version promotion/demotion
    """

    def __init__(self, policy_store_path="policy_versions.json", max_versions=10):
        """Initialize the PolicyManager.

        :param policy_store_path: Path to JSON file storing policy versions
        :param max_versions: Maximum number of versions to keep
        """
        self.policy_store_path = policy_store_path
        self.max_versions = max_versions
        self.policy_history = []
        self.current_policy = None  # {"version": str, "data": dict, "timestamp"}
        self.next_version_num = 1
        self._ensure_storage()
        self._load_existing()

    def _parse_major_version(self, version_str):
        """Extract integer major version from strings like 'v1.0.0'."""
        try:
            return int(str(version_str).lstrip("v").split(".")[0])
        except (ValueError, IndexError, AttributeError):
            return 0

    def _ensure_storage(self):
        """Ensure storage directory and file exist."""
        storage_dir = os.path.dirname(self.policy_store_path)
        if storage_dir and not os.path.exists(storage_dir):
            os.makedirs(storage_dir, exist_ok=True)
        if not os.path.exists(self.policy_store_path):
            with open(self.policy_store_path, 'w') as f:
                json.dump({"versions": [], "current": None, "next_version_num": 1}, f)

    def _load_existing(self):
        """Load existing policy versions from storage."""
        try:
            with open(self.policy_store_path, 'r') as f:
                data = json.load(f)
            self.policy_history = data.get("versions", [])
            self.current_policy = data.get("current")
            max_hist = max((self._parse_major_version(v.get("version")) for v in self.policy_history if isinstance(v, dict)), default=0)
            stored_next = data.get("next_version_num", 1)
            self.next_version_num = max(int(stored_next), max_hist + 1)
            if self.current_policy is None:
                self.current_policy = {"version": "v1.0.0", "data": {}, "timestamp": ""}
        except (FileNotFoundError, json.JSONDecodeError):
            self.policy_history = []
            self.current_policy = None
            self.next_version_num = 1

    def save_policy(self, policy_data, description="", promoted_by=""):
        """Save a policy version to the store.

        :param policy_data: Dict containing policy preferences and metadata
        :param description: Human-readable description
        :param promoted_by: What caused this policy to be saved
        :return: new version string
        """
        # Generate monotonically increasing version string (never reused after rollback)
        max_hist = max((self._parse_major_version(v.get("version")) for v in self.policy_history if isinstance(v, dict)), default=0)
        version_num = max(self.next_version_num, max_hist + 1)
        self.next_version_num = version_num + 1
        new_version = f"v{version_num}.0.0"

        # Add to policy history
        self.policy_history.append({
            "version": new_version,
            "timestamp": datetime.now().isoformat(),
            "description": description,
            "promoted_by": promoted_by,
            "data": policy_data,
        })

        # Trim history if exceeding max_versions
        if len(self.policy_history) > self.max_versions:
            self.policy_history = self.policy_history[-self.max_versions:]

        # Update current policy
        self.current_policy = self.policy_history[-1]

        # Save to disk
        storage_dir = os.path.dirname(self.policy_store_path)
        if storage_dir and not os.path.exists(storage_dir):
            os.makedirs(storage_dir, exist_ok=True)
        with open(self.policy_store_path, 'w') as f:
            json.dump({
                "versions": self.policy_history,
                "current": self.current_policy,
                "next_version_num": self.next_version_num,
            }, f, indent=2)

        return new_version

    def rollback_to_version(self, target_version):
        """Rollback to a previous policy version without discarding history or reusing versions.

        :param target_version: Version string to rollback to (e.g., "v1.0.0")
        :return: True if rollback successful, False otherwise
        """
        # Find the target version in history
        target_idx = None
        for i, v in enumerate(self.policy_history):
            if v["version"] == target_version:
                target_idx = i
                break

        if target_idx is None:
            return False

        # Set current policy to the target version while preserving full history
        self.current_policy = self.policy_history[target_idx]

        # Save updated state to disk
        storage_dir = os.path.dirname(self.policy_store_path)
        if storage_dir and not os.path.exists(storage_dir):
            os.makedirs(storage_dir, exist_ok=True)
        with open(self.policy_store_path, 'w') as f:
            json.dump({
                "versions": self.policy_history,
                "current": self.current_policy,
                "next_version_num": self.next_version_num,
            }, f, indent=2)

        return True

    def get_current_policy(self):
        """Get the current active policy."""
        return self.current_policy

    def get_policy_history(self):
        """Get the full policy version history."""
        return self.policy_history


def save_adapted_policy(manager, adaptation_engine, description="", promoted_by="policy_adaptation"):
    """Save an adapted policy version based on the adaptation engine's state.

    This function ensures version consistency across Python process restarts by:
    1. Setting the PolicyManager's current_policy version to match the engine,
       ensuring version generation is consistent across runs
    2. Capturing the adaptation engine's current state as policy data
    3. Saving the policy via the manager
    4. Synchronizing the adaptation engine's active version with the saved policy

    :param manager: PolicyManager instance
    :param adaptation_engine: PolicyAdaptationEngine instance
    :param description: Human-readable description of adaptations
    :param promoted_by: What caused this adaptation
    :return: new version string
    """
    # Set the PolicyManager's current_policy version to match the engine,
    # ensuring version generation is consistent across runs
    if adaptation_engine.current_policy_version is not None:
        manager.current_policy = {
            "version": adaptation_engine.current_policy_version,
            "timestamp": datetime.now().isoformat(),
            "description": "Synced from adaptation engine",
            "promoted_by": "policy_adaptation",
            "data": {},
        }

    # Capture current adaptation state as policy data
    # preferences_summary() returns a list; convert to dict keyed by action name
    # so the data can be loaded back into action_preferences dict later
    prefs_list = adaptation_engine.preferences_summary()
    policy_data = {
        "action_preferences": {p["action"]: {"successes": p["success_count"], "total": p["total_attempts"]} for p in prefs_list},
        "epsilon": adaptation_engine.epsilon,
        "adaptation_rate": adaptation_engine.adaptation_rate,
        "current_policy_version": adaptation_engine.current_policy_version,
        "episodes_learned": len(adaptation_engine.experience_store.experiences),
    }

    version = manager.save_policy(
        policy_data,
        description=description or "Policy adaptation based on episode experiences",
        promoted_by=promoted_by
    )

    # Synchronize the adaptation engine's active version with the saved policy
    adaptation_engine.current_policy_version = version

    return version


def create_initial_policy(adaptation_engine=None, manager=None):
    """Create and save the initial baseline policy (v1.0.0).

    :param adaptation_engine: PolicyAdaptationEngine instance (optional)
    :param manager: PolicyManager instance (optional, will create one if not provided)
    :return: version string created
    """
    if manager is None:
        manager = PolicyManager()

    # Build initial policy data
    initial_data = {
        "action_preferences": {},
        "epsilon": 0.1,
        "adaptation_rate": 0.1,
    }

    # Include current preferences from adaptation engine if available
    if adaptation_engine is not None:
        initial_data = {
            "action_preferences": adaptation_engine.preferences_summary(),
            "epsilon": adaptation_engine.epsilon,
            "adaptation_rate": adaptation_engine.adaptation_rate,
        }

    version = manager.save_policy(
        initial_data,
        description="Initial baseline policy for Cyber Ally self-evolving mechanism",
        promoted_by="system_initialization"
    )

    return version
