"""
Experience Store for Cyber Ally self-evolving mechanism.

Stors per-episode experience records including:
- Observations, actions, outcomes and rewards.
- Enables retrieval of relevant past experiences for policy adaptation.
- Supports both simulated and real application modes.
- Serializes to JSON for inspection and analysis.
"""

import json
import os
from datetime import datetime


class ExperienceRecord:
    """Single episode experience record."""

    def __init__(self, episode_number, use_real_app, scenario_name="default"):
        self.episode_number = episode_number
        self.use_real_app = use_real_app
        self.scenario_name = scenario_name
        self.timestamp = datetime.now().isoformat()

        # Episode metadata
        self.steps = []
        self.total_red_reward = 0.0
        self.total_blue_reward = 0.0
        self.final_state = {}
        self.restoration_success = False

        # Per-step records
        self.red_actions = []  # list of (cage4_action, safe_action, evidence, success)
        self.blue_actions = []  # list of (cage4_action, owasp_action, result)
        self.events = []
        self.red_fallback_reasons = []
        self.client_types = []
        self.prompt_hashes = []

        # Decision-level detail
        self.decision_history = []  # list of {
        #   "decision": int,
        #   "observation_hash": str,
        #   "selected_action": str,
        #   "selected_parameters": dict,
        #   "fallback_reason": str or None,
        #   "client_used": str,
        #   "latency_seconds": float,
        #   "prompt_sha256": str,
        #   "real_result": dict or None,
        #   "red_reward": float,
        #   "blue_reward": float,
        # }


class ExperienceStore:
    """Manages storage and retrieval of episode experiences."""

    def __init__(self, storage_path="experiences.json", max_episodes=100):
        self.storage_path = storage_path
        self.max_episodes = max_episodes
        self.experiences = []
        self._ensure_storage()
        self._load_existing()

    def _ensure_storage(self):
        """Ensure storage directory and file exist."""
        # Ensure directory exists
        storage_dir = os.path.dirname(self.storage_path)
        if storage_dir and not os.path.exists(storage_dir):
            os.makedirs(storage_dir, exist_ok=True)
        # Ensure file exists
        if not os.path.exists(self.storage_path):
            with open(self.storage_path, 'w') as f:
                f.write("[]")

    def _load_existing(self):
        """Load existing experiences from storage."""
        try:
            with open(self.storage_path, 'r') as f:
                data = json.load(f)
                # Convert dicts back to ExperienceRecord objects
                for item in data:
                    record = ExperienceRecord(
                        episode_number=item.get("episode_number", 0),
                        use_real_app=item.get("use_real_app", False),
                        scenario_name=item.get("scenario_name", "default")
                    )
                    record.steps = item.get("steps", 0)
                    record.total_red_reward = item.get("total_red_reward", 0.0)
                    record.total_blue_reward = item.get("total_blue_reward", 0.0)
                    record.final_state = item.get("final_state", {})
                    record.restoration_success = item.get("restoration_success", False)
                    record.steps = item.get("steps", 0)
                    record.red_actions = item.get("red_actions", [])
                    record.blue_actions = item.get("blue_actions", [])
                    record.events = item.get("events", [])
                    record.red_fallback_reasons = item.get("red_fallback_reasons", [])
                    record.client_types = item.get("client_types", [])
                    record.prompt_hashes = item.get("prompt_hashes", [])
                    record.decision_history = item.get("decision_history", [])
                    self.experiences.append(record)
        except (json.JSONDecodeError, FileNotFoundError):
            # Start fresh if file is corrupted or missing
            pass

    def add_experience(self, record: ExperienceRecord):
        """Add a new experience record, enforcing max_episodes limit."""
        self.experiences.append(record)
        # Enforce maximum number of episodes
        if len(self.experiences) > self.max_episodes:
            # Remove oldest experience
            self.experiences = self.experiences[-self.max_episodes:]
        self._save()

    def _save(self):
        """Persist experiences to JSON storage."""
        data = []
        for record in self.experiences:
            data.append({
                "episode_number": record.episode_number,
                "use_real_app": record.use_real_app,
                "scenario_name": record.scenario_name,
                "timestamp": record.timestamp,
                "steps": record.steps,
                "total_red_reward": record.total_red_reward,
                "total_blue_reward": record.total_blue_reward,
                "final_state": record.final_state,
                "restoration_success": record.restoration_success,
                "red_actions": record.red_actions,
                "blue_actions": record.blue_actions,
                "events": record.events,
                "red_fallback_reasons": record.red_fallback_reasons,
                "client_types": record.client_types,
                "prompt_hashes": record.prompt_hashes,
                "decision_history": record.decision_history,
            })
        with open(self.storage_path, 'w') as f:
            json.dump(data, f, indent=2)

    def get_recent(self, n=10, filter_real=None):
        """Get the last n episodes, optionally filtered by mode."""
        filtered = self.experiences
        if filter_real is not None:
            filtered = [e for e in filtered if e.use_real_app == filter_real]
        if n is None:
            return filtered
        return filtered[-n:]

    def get_by_scenario(self, scenario_name):
        """Get all episodes for a given scenario."""
        return [e for e in self.experiences if e.scenario_name == scenario_name]

    def get_statistics(self, filter_real=None):
        """Compute statistics across stored experiences."""
        episodes = self.get_recent(filter_real=filter_real) if filter_real is not None else self.experiences

        if not episodes:
            return {}

        stats = {
            "total_episodes": len(episodes),
            "real_app_episodes": sum(1 for e in episodes if e.use_real_app),
            "simulated_episodes": sum(1 for e in episodes if not e.use_real_app),
            "total_red_reward": sum(e.total_red_reward for e in episodes),
            "total_blue_reward": sum(e.total_blue_reward for e in episodes),
            "avg_red_reward": sum(e.total_red_reward for e in episodes) / len(episodes),
            "avg_blue_reward": sum(e.total_blue_reward for e in episodes) / len(episodes),
            "restoration_success_rate": sum(1 for e in episodes if e.restoration_success) / len(episodes),
            "episodes_with_fallback": sum(1 for e in episodes if e.red_fallback_reasons),
        }

        # Action success rates
        action_stats = {}
        for episode in episodes:
            for action_record in episode.red_actions:
                safe_action = action_record.get("safe_action", "unknown")
                success = action_record.get("success", False)
                if safe_action not in action_stats:
                    action_stats[safe_action] = {"total": 0, "successful": 0}
                action_stats[safe_action]["total"] += 1
                if success:
                    action_stats[safe_action]["successful"] += 1

        for action in action_stats:
            total = action_stats[action]["total"]
            successful = action_stats[action]["successful"]
            action_stats[action]["success_rate"] = successful / total if total > 0 else 0.0
            # Remove raw counts
            del action_stats[action]["total"]
            del action_stats[action]["successful"]

        stats["action_success_rates"] = action_stats
        return stats


# Convenience function for episode integration
def record_episode_experience(store, episode_number, use_real_app,
                               scenario_name="red_blue_episode",
                               red_actions=None, blue_actions=None,
                               events=None, total_red_reward=0.0,
                               total_blue_reward=0.0, final_state=None,
                               restoration_success=False, decision_history=None):
    """
    Create and store an experience record from episode data.

    This function can be called at the end of an episode to store
    the experience for later policy adaptation.
    """
    record = ExperienceRecord(
        episode_number=episode_number,
        use_real_app=use_real_app,
        scenario_name=scenario_name
    )

    record.steps = len(decision_history) if decision_history else 0
    record.total_red_reward = total_red_reward
    record.total_blue_reward = total_blue_reward
    record.final_state = final_state or {}
    record.restoration_success = restoration_success
    record.red_actions = red_actions or []
    record.blue_actions = blue_actions or []
    record.events = events or []
    record.decision_history = decision_history or []

    # Extract fallback reasons and client types from decision history
    all_fallbacks = []
    all_clients = []
    all_hashes = []
    for decision in (decision_history or []):
        if isinstance(decision, dict):
            all_fallbacks.append(decision.get("fallback_reason"))
            all_clients.append(decision.get("client_used", "unknown"))
            all_hashes.append(decision.get("prompt_sha256", ""))

    record.red_fallback_reasons = all_fallbacks
    record.client_types = all_clients
    record.prompt_hashes = all_hashes

    store.add_experience(record)
    return record
