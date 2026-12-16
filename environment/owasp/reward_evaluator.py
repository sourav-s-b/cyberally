"""
Reward Evaluator for Cyber Ally self-evolving mechanism.

Evaluates Red and Blue performance across episodes, providing metrics
that inform policy adaptation. Uses existing reward infrastructure
and extends it with episode-level analysis.
"""

import json
import os
from collections import defaultdict


class RewardEvaluator:
    """
    Evaluates Red and Blue agent performance from stored experiences.

    Provides detailed metrics beyond the simple per-episode rewards,
    enabling informed policy adaptation decisions.
    """

    def __init__(self, experience_store):
        self.experience_store = experience_store

    def evaluate_episode(self, episode_record, previous_episode=None):
        """
        Evaluate a single episode's performance in detail.

        :param episode_record: ExperienceRecord to evaluate
        :param previous_episode: Previous episode for comparison (optional)
        :return: dict of performance metrics
        """
        # Compute steps safely
        steps = episode_record.steps
        if not isinstance(steps, int):
            if isinstance(steps, list):
                steps = len(steps)
            else:
                steps = 0

        metrics = {
            "episode_number": episode_record.episode_number,
            "use_real_app": episode_record.use_real_app,
            "scenario": episode_record.scenario_name,
            "steps": steps,

            # Red metrics
            "red_total_reward": episode_record.total_red_reward,
            "red_per_step_avg": episode_record.total_red_reward / max(steps, 1),
            "red_fallback_count": sum(1 for r in episode_record.red_fallback_reasons
                                     if r is not None),
            "red_fallback_rate": sum(1 for r in episode_record.red_fallback_reasons
                              if r is not None) / max(steps, 1),
            "red_client_distribution": self._count_clients(episode_record.client_types),

            # Outcome metrics
            "episode_restored": episode_record.restoration_success,
            "episode_compromised": episode_record.final_state.get("compromised", False),
            "episode_admin_access": episode_record.final_state.get("admin_access", False),
            "episode_attacker_blocked": episode_record.final_state.get("attacker_blocked", False),

            # Per-action success rates
            "action_success_rates": self._compute_action_success_rates(episode_record),

            # Comparison with previous episode (if provided)
            "performance_change": None,
        }

        # Compare with previous episode if available
        if previous_episode is not None:
            metrics["performance_change"] = self._compute_change(previous_episode, episode_record)

        return metrics

    def evaluate_across_episodes(self, n_episodes=None, filter_real=None):
        """
        Evaluate performance across multiple episodes.

        :param n_episodes: number of episodes to evaluate (None = all)
        :param filter_real: if True, only real app episodes; if False, only simulated
        :return: dict of aggregated metrics
        """
        episodes = self.experience_store.get_recent(n_episodes, filter_real=filter_real)

        if not episodes:
            return {"error": "no episodes found"}

        # Sort by episode number
        episodes = sorted(episodes, key=lambda e: e.episode_number)

        aggregated = {
            "total_episodes": len(episodes),
            "real_app_episodes": sum(1 for e in episodes if e.use_real_app),
            "simulated_episodes": sum(1 for e in episodes if not e.use_real_app),

            # Red performance aggregation
            "avg_red_reward": sum(e.total_red_reward for e in episodes) / len(episodes),
            "total_red_reward": sum(e.total_red_reward for e in episodes),
            "red_reward_trend": self._compute_trend([e.total_red_reward for e in episodes]),

            # Blue performance aggregation
            "avg_blue_reward": sum(e.total_blue_reward for e in episodes) / len(episodes),
            "total_blue_reward": sum(e.total_blue_reward for e in episodes),

            # Outcome rates
            "restoration_success_rate": sum(1 for e in episodes if e.restoration_success) / len(episodes),
            "compromise_rate": sum(1 for e in episodes if e.final_state.get("compromised", False)) / len(episodes),
            "admin_access_rate": sum(1 for e in episodes if e.final_state.get("admin_access", False)) / len(episodes),
            "attacker_blocked_rate": sum(1 for e in episodes if e.final_state.get("attacker_blocked", False)) / len(episodes),

            # Fallback analysis
            "total_fallbacks": sum(sum(1 for r in e.red_fallback_reasons if r is not None) for e in episodes),
            "fallback_rate": sum(sum(1 for r in e.red_fallback_reasons if r is not None) for e in episodes) / sum(max(e.steps if isinstance(e.steps, int) else (len(e.steps) if isinstance(e.steps, list) else 0), 1) for e in episodes),

            # Action success rates across episodes
            "action_success_rates": self._aggregate_action_success_rates(episodes),

            # Per-episode details
            "episode_metrics": [self.evaluate_episode(e, episodes[i-1] if i > 0 else None)
                              for i, e in enumerate(episodes)],
        }

        # Compute trends
        if len(episodes) >= 2:
            aggregated["red_reward_trend"] = self._compute_trend(
                [e.total_red_reward for e in episodes]
            )
            aggregated["restoration_trend"] = self._compute_trend(
                [1 if e.restoration_success else 0 for e in episodes]
            )

        return aggregated

    def _compute_action_success_rates(self, episode_record):
        """Compute success rates for actions within a single episode."""
        action_counts = defaultdict(lambda: {"total": 0, "successful": 0})

        for decision in episode_record.decision_history:
            if not isinstance(decision, dict):
                continue
            action = decision.get("selected_action", "unknown")
            fallback = decision.get("fallback_reason")

            action_counts[action]["total"] += 1
            # Successful if no fallback and positive red reward
            if fallback is None and decision.get("red_reward", 0) > 0:
                action_counts[action]["successful"] += 1

        result = {}
        for action, counts in action_counts.items():
            total = counts["total"]
            if total > 0:
                result[action] = counts["successful"] / total
            else:
                result[action] = 0.0

        return result

    def _aggregate_action_success_rates(self, episodes):
        """Aggregate action success rates across multiple episodes."""
        action_totals = defaultdict(lambda: {"successful": 0, "total": 0})

        for episode in episodes:
            action_rates = self._compute_action_success_rates(episode)
            for action, rate in action_rates.items():
                # We need the actual counts, not just rates
                # Re-count from the episode's decision history
                for decision in episode.decision_history:
                    if not isinstance(decision, dict):
                        continue
                    action = decision.get("selected_action", "unknown")
                    fallback = decision.get("fallback_reason")

                    if action not in action_totals:
                        action_totals[action] = {"successful": 0, "total": 0}

                    action_totals[action]["total"] += 1
                    if fallback is None and decision.get("red_reward", 0) > 0:
                        action_totals[action]["successful"] += 1

        result = {}
        for action in action_totals:
            totals = action_totals[action]
            total = totals["total"]
            if total > 0:
                result[action] = {
                    "success_rate": totals["successful"] / total,
                    "successful": totals["successful"],
                    "total_attempts": total
                }

        return result

    def _compute_trend(self, values):
        """Compute simple linear trend direction."""
        if len(values) < 2:
            return "stable"

        # Simple comparison: first half vs second half
        mid = len(values) // 2
        first_half_avg = sum(values[:mid]) / mid if mid > 0 else 0
        second_half_avg = sum(values[mid:]) / (len(values) - mid) if len(values) - mid > 0 else 0

        diff = second_half_avg - first_half_avg
        if diff > 0.01:
            return "improving"
        elif diff < -0.01:
            return "declining"
        else:
            return "stable"

    def _compute_change(self, previous, current):
        """Compute change between two episode evaluations."""
        if previous is None or current is None:
            return None

        # Handle ExperienceRecord objects
        if hasattr(previous, 'total_red_reward') and hasattr(current, 'total_red_reward'):
            red_change = current.total_red_reward - previous.total_red_reward
            blue_change = getattr(current, 'total_blue_reward', 0) - getattr(previous, 'total_blue_reward', 0)
            restoration_change = 1 if current.restoration_success and not previous.restoration_success else                                (-1 if not current.restoration_success and previous.restoration_success else 0)
        else:
            # Dict case (should not normally be reached, but handle gracefully)
            red_change = current["red_total_reward"] - previous["red_total_reward"]
            blue_change = current["total_blue_reward"] - previous["total_blue_reward"]
            restoration_change = 1 if current["episode_restored"] and not previous["episode_restored"] else                                (-1 if not current["episode_restored"] and previous["episode_restored"] else 0)

        return {
            "red_reward_change": red_change,
            "blue_reward_change": blue_change,
            "restoration_change": restoration_change,
        }

    def _count_clients(self, client_types):
        """Count occurrences of each client type."""
        counts = defaultdict(int)
        for ct in client_types:
            counts[ct] += 1
        return dict(counts)

    def export_metrics(self, filepath=None):
        """Export evaluation metrics to JSON file."""
        if filepath is None:
            filepath = os.path.join(os.path.dirname(self.experience_store.storage_path),
                                   "metrics.json")

        metrics = self.evaluate_across_episodes()

        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=2)

        return filepath


# Convenience function for episode integration
def evaluate_episode_performance(experience_store, episode_record, previous_episode=None):
    """
    Evaluate an episode's performance using the RewardEvaluator.

    :param experience_store: ExperienceStore instance
    :param episode_record: ExperienceRecord to evaluate
    :param previous_episode: Previous episode for comparison (optional)
    :return: dict of performance metrics
    """
    evaluator = RewardEvaluator(experience_store)
    return evaluator.evaluate_episode(episode_record, previous_episode)


def evaluate_season_performance(experience_store, n_episodes=None, filter_real=None):
    """
    Evaluate performance across a season of episodes.

    :param experience_store: ExperienceStore instance
    :param n_episodes: number of recent episodes to evaluate
    :param filter_real: filter by mode (True=real, False=simulated, None=all)
    :return: dict of aggregated metrics
    """
    evaluator = RewardEvaluator(experience_store)
    return evaluator.evaluate_across_episodes(n_episodes=n_episodes, filter_real=filter_real)
