"""
Performance Tracker for Cyber Ally self-evolving mechanism.

Tracks performance across multiple episodes, compares baseline vs adapted
policies, and determines whether adaptation actually improves outcomes.
Provides comparative evaluation as required for the self-evolving mechanism.
"""

import json
import os
from collections import defaultdict


class PerformanceTracker:
    """
    Tracks and compares performance across episodes and policy versions.

    Measures whether the self-evolving mechanism improves outcomes over
    time, and provides comparative analysis for the final report.
    """

    def __init__(self, experience_store, policy_manager=None):
        self.experience_store = experience_store
        self.policy_manager = policy_manager
        self._episode_metrics = []
        self._comparative_analysis_initialized = False

    def record_episode_metrics(self, episode_metrics_dict):
        """Record metrics from an episode evaluation."""
        self._episode_metrics.append(episode_metrics_dict)

    def initialize_comparative_analysis(self, baseline_episodes=None, adapted_episodes=None):
        """
        Initialize comparative analysis between baseline and adapted policies.

        :param baseline_episodes: list of ExperienceRecord or episode indices for baseline
        :param adapted_episodes: list of ExperienceRecord or episode indices for adapted policy
        """
        self._comparative_analysis_initialized = True
        self._baseline_metrics = self._compute_episode_metrics(baseline_episodes) if baseline_episodes else None
        self._adapted_metrics = self._compute_episode_metrics(adapted_episodes) if adapted_episodes else None

    def _compute_episode_metrics(self, episodes):
        """Compute aggregated metrics from a list of episodes."""
        if not episodes:
            return {}

        # Handle both ExperienceRecord objects and dicts
        episode_list = []
        for e in episodes:
            if hasattr(e, 'episode_number'):
                episode_list.append(e)
            elif isinstance(e, dict) and 'episode_number' in e:
                # Create a simple object-like access
                class _Episode:
                    def __init__(d, v):
                        for k, v in v.items(): setattr(d, k, v)
                    obj = _Episode(e)
                    episode_list.append(obj)
            else:
                continue

        if not episode_list:
            return {}

        metrics = {
            "n_episodes": len(episode_list),
            "avg_red_reward": sum(e.total_red_reward for e in episode_list) / len(episode_list),
            "avg_blue_reward": sum(getattr(e, 'total_blue_reward', 0) for e in episode_list) / len(episode_list),
            "avg_steps": sum(e.steps for e in episode_list) / len(episode_list),
            "restoration_rate": sum(1 for e in episode_list if e.restoration_success) / len(episode_list),
            "compromise_rate": sum(1 for e in episode_list if e.final_state.get("compromised", False)) / len(episode_list),
            "admin_access_rate": sum(1 for e in episode_list if e.final_state.get("admin_access", False)) / len(episode_list),
            "attacker_blocked_rate": sum(1 for e in episode_list if e.final_state.get("attacker_blocked", False)) / len(episode_list),
        }

        # Action success rates
        action_success = defaultdict(lambda: {"successful": 0, "total": 0})
        for e in episode_list:
            for decision in getattr(e, 'decision_history', []) or []:
                if isinstance(decision, dict):
                    action = decision.get("selected_action", "unknown")
                    fallback = decision.get("fallback_reason")
                    action_success[action]["total"] += 1
                    if fallback is None and decision.get("red_reward", 0) > 0:
                        action_success[action]["successful"] += 1

        action_rates = {}
        for action in action_success:
            totals = action_success[action]
            total = totals["total"]
            if total > 0:
                action_rates[action] = {
                    "success_rate": totals["successful"] / total,
                    "successful": totals["successful"],
                    "total_attempts": total
                }

        metrics["action_success_rates"] = action_rates
        return metrics

    def compare_baseline_vs_adapted(self, baseline_episodes=None, adapted_episodes=None):
        """
        Compare baseline policy performance vs adapted policy performance.

        :param baseline_episodes: episodes from before adaptation (or None for first half)
        :param adapted_episodes: episodes after adaptation was applied
        :return: dict with comparison results
        """
        # Use stored episodes if not specified
        if baseline_episodes is None and adapted_episodes is None:
            all_episodes = self.experience_store.experiences
            mid = len(all_episodes) // 2
            baseline_episodes = all_episodes[:mid] if mid > 0 else all_episodes
            adapted_episodes = all_episodes[mid:] if mid > 0 else []

        baseline_metrics = self._compute_episode_metrics(baseline_episodes)
        adapted_metrics = self._compute_episode_metrics(adapted_episodes)

        if not baseline_metrics or not adapted_metrics:
            return {"error": "insufficient data for comparison"}

        comparison = {
            "baseline": baseline_metrics,
            "adapted": adapted_metrics,
            "comparison": {},
            "improvement_detected": False,
            "statistically_significant": False,
        }

        # Compare key metrics
        comparison_fields = [
            "avg_red_reward", "restoration_rate", "compromise_rate",
            "admin_access_rate", "attacker_blocked_rate"
        ]

        improvements = 0
        total_fields = len(comparison_fields)

        for field in comparison_fields:
            baseline_val = baseline_metrics.get(field, 0)
            adapted_val = adapted_metrics.get(field, 0)

            # Determine if this is an improvement (depends on metric direction)
            is_improvement = False
            if field in ["avg_red_reward", "attacker_blocked_rate"]:
                # Higher is better
                is_improvement = adapted_val > baseline_val
            elif field in ["restoration_rate", "compromise_rate", "admin_access_rate"]:
                # For compromise_rate and admin_access_rate, LOWER is better (fewer compromises)
                # For restoration_rate, HIGHER is better
                if field == "restoration_rate":
                    is_improvement = adapted_val > baseline_val
                elif field in ["compromise_rate", "admin_access_rate"]:
                    is_improvement = adapted_val < baseline_val

            if is_improvement:
                improvements += 1

            comparison[field] = {
                "baseline": baseline_val,
                "adapted": adapted_val,
                "change": adapted_val - baseline_val,
                "is_improvement": is_improvement,
            }

        # Determine if improvement is detected
        if improvements > 0:
            comparison["improvement_detected"] = True

        # Count improving vs declining fields
        improving_count = sum(1 for f in comparison_fields
                             if comparison[f]["is_improvement"])
        declining_count = total_fields - improving_count - sum(
            1 for f in comparison_fields
            if not comparison[f]["is_improvement"] and comparison[f]["change"] != 0
        )

        comparison["net_improvement_count"] = improvements
        comparison["declining_count"] = declining_count
        comparison["total_compared_fields"] = total_fields

        # Simple significance check: if most fields trend in one direction
        if improvements > declining_count and improvements / total_fields > 0.5:
            comparison["statistically_significant"] = True

        return comparison

    def get_performance_summary(self):
        """Get a summary of performance across all tracked episodes."""
        if not self._episode_metrics:
            return {"error": "no metrics recorded"}

        n = len(self._episode_metrics)
        return {
            "total_episodes_tracked": n,
            "avg_red_reward": sum(m.get("red_total_reward", 0) for m in self._episode_metrics) / n,
            "avg_blue_reward": sum(m.get("blue_total_reward", 0) for m in self._episode_metrics) / n,
            "avg_steps": sum(m.get("steps", 0) for m in self._episode_metrics) / n,
            "overall_restoration_rate": sum(1 for m in self._episode_metrics if m.get("episode_restored", False)) / n,
            "overall_compromise_rate": sum(1 for m in self._episode_metrics if m.get("episode_compromised", False)) / n,
            "overall_admin_access_rate": sum(1 for m in self._episode_metrics if m.get("episode_admin_access", False)) / n,
        }

    def export_comparative_report(self, filepath=None):
        """Export a comparative analysis report to JSON file."""
        if filepath is None:
            base_dir = os.path.dirname(self.experience_store.storage_path)
            filepath = os.path.join(base_dir, "comparative_report.json")

        # If we have comparative analysis initialized, use it
        if self._comparative_analysis_initialized:
            report_data = {
                "baseline_metrics": self._baseline_metrics,
                "adapted_metrics": self._adapted_metrics,
                "comparison": self.compare_baseline_vs_adapted() if hasattr(self, 'compare_baseline_vs_adapted')
                            else self._do_comparison(),
                "timestamp": __import__('datetime').datetime.now().isoformat(),
            }
        else:
            # Generate comparison from all episodes
            all_episodes = self.experience_store.experiences
            mid = len(all_episodes) // 2
            baseline = all_episodes[:mid] if mid > 0 else all_episodes
            adapted = all_episodes[mid:] if mid > 0 else []

            comparison = self.compare_baseline_vs_adapted(baseline, adapted)

            report_data = {
                "timestamp": __import__('datetime').datetime.now().isoformat(),
                "total_episodes": len(all_episodes),
                "baseline_episodes": len(baseline),
                "adapted_episodes": len(adapted),
                "comparison": comparison,
            }

        with open(filepath, 'w') as f:
            json.dump(report_data, f, indent=2)

        return filepath

    def _do_comparison(self):
        """Internal comparison method."""
        if len(self.experience_store.experiences) < 2:
            return {"error": "need at least 2 episodes for comparison"}

        all_episodes = self.experience_store.experiences
        mid = len(all_episodes) // 2
        baseline = all_episodes[:mid] if mid > 0 else all_episodes
        adapted = all_episodes[mid:] if mid > 0 else []

        return self.compare_baseline_vs_adapted(baseline, adapted)
