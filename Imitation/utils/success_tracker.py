"""
Success rate tracking utility for evaluation.

This module provides SuccessTracker class to collect and compute success rates
across multiple evaluation episodes, adaptively handling different success metrics
from different environments.
"""

from collections import OrderedDict
from typing import Dict, List, Optional, Any


class SuccessTracker:
    """Track and compute success rates across evaluation episodes.

    This tracker adaptively handles different success metric structures from
    different environments. For example, a multi-phase task might have multiple
    success indicators (phase1, phase2, phase3), while a simple task might have
    just one.

    Attributes:
        success_counter: Dict mapping success metric names to count of successes
        episode_records: List of success dictionaries from each episode
        num_episodes: Total number of episodes tracked
    """

    def __init__(self):
        """Initialize an empty success tracker."""
        self.success_counter: Dict[str, int] = OrderedDict()
        self.episode_records: List[Dict[str, bool]] = []
        self.num_episodes: int = 0
        self._initialized: bool = False

    def update(self, info: Dict[str, Any]) -> None:
        """Update tracker with success information from one episode.

        Args:
            info: Info dictionary returned by env.step(), expected to contain
                  a 'success' key with a dict of success metrics.
        """
        # Check if info contains success metrics
        if 'success' not in info or not isinstance(info['success'], dict):
            return

        success_dict = info['success']

        # Initialize counter on first valid success dict encountered
        if not self._initialized:
            for key in success_dict.keys():
                self.success_counter[key] = 0
            self._initialized = True

        # Record current episode's success
        current_episode_success = OrderedDict()
        for key, value in success_dict.items():
            # Increment counter if this metric succeeded
            if value:
                self.success_counter[key] += 1
            current_episode_success[key] = value

        self.episode_records.append(current_episode_success)
        self.num_episodes += 1

    def get_success_rates(self) -> Dict[str, float]:
        """Compute success rate for each metric.

        Returns:
            Dictionary mapping metric names to success rates (0.0-1.0)
        """
        if self.num_episodes == 0:
            return {}

        success_rates = OrderedDict()
        for key, count in self.success_counter.items():
            success_rates[key] = count / self.num_episodes

        return success_rates

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of all tracked statistics.

        Returns:
            Dictionary containing:
                - num_episodes: Total number of episodes
                - success_counts: Raw success counts per metric
                - success_rates: Success rates (0.0-1.0) per metric
                - success_rates_percent: Success rates as percentages
        """
        success_rates = self.get_success_rates()
        success_rates_percent = {k: v * 100 for k, v in success_rates.items()}

        return {
            'num_episodes': self.num_episodes,
            'success_counts': dict(self.success_counter),
            'success_rates': dict(success_rates),
            'success_rates_percent': success_rates_percent,
        }

    def print_summary(self) -> None:
        """Print a formatted summary of success statistics."""
        if self.num_episodes == 0:
            print("No episodes tracked.")
            return

        print("\n" + "=" * 80)
        print("Evaluation Results:")
        print("=" * 80)
        print(f"Total Episodes: {self.num_episodes}")
        print("\nSuccess Rates:")

        for key in sorted(self.success_counter.keys()):
            count = self.success_counter[key]
            rate = count / self.num_episodes * 100
            print(f"  {key}: {count}/{self.num_episodes} ({rate:.2f}%)")

        print("=" * 80)

    def has_data(self) -> bool:
        """Check if tracker has collected any data.

        Returns:
            True if at least one episode has been tracked, False otherwise.
        """
        return self.num_episodes > 0
