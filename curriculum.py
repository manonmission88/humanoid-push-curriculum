"""Project-owned curriculum utilities for HumanoidBench pushing.

This file is NOT a copied HumanoidBench source file. It is designed to
select goals within the upstream push.py target workspace.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

X_RANGE = (0.7, 1.0)
Y_RANGE = (-0.5, 0.5)
GOAL_Z = 1.0
SUCCESS_RADIUS = 0.05
LEVELS = ((0.051, 0.20), (0.051, 0.38), (0.051, 0.60))


def goal_distance(box_pos, goal_pos):
    """Euclidean 3-D distance, matching upstream Push.goal_dist()."""
    return float(
        np.linalg.norm(
            np.asarray(box_pos, dtype=float) - np.asarray(goal_pos, dtype=float)
        )
    )


class DistanceTargetSampler:
    """Samples original or distance-restricted goals via rejection sampling.

    Goal distribution for mode='original' intentionally reproduces the
    upstream source *without* rejecting immediate-success targets.
    For curricula, the reachable annulus is intersected with that workspace.
    """

    def __init__(self, mode="adaptive", seed=0, bands=LEVELS):
        if mode not in ("original", "fixed", "adaptive"):
            raise ValueError("mode must be original, fixed, or adaptive")
        self.mode = mode
        self.bands = tuple((float(a), float(b)) for a, b in bands)
        if not self.bands or any(a <= SUCCESS_RADIUS or b <= a for a, b in self.bands):
            raise ValueError("Each band must have min > success radius and max > min")
        self.rng = np.random.default_rng(seed)

    def sample(self, box_pos, level=0):
        box_pos = np.asarray(box_pos, dtype=float)
        if box_pos.shape != (3,):
            raise ValueError(f"box_pos must be 3-D, received {box_pos.shape}")
        if self.mode == "original":
            return np.array(
                [self.rng.uniform(*X_RANGE), self.rng.uniform(*Y_RANGE), GOAL_Z]
            )
        if not (0 <= level < len(self.bands)):
            raise ValueError("Unknown curriculum level")
        low, high = self.bands[level]
        for _ in range(50000):
            g = np.array(
                [self.rng.uniform(*X_RANGE), self.rng.uniform(*Y_RANGE), GOAL_Z]
            )
            d = goal_distance(box_pos, g)
            if low <= d <= high:
                return g
        raise ValueError("Cannot find valid target: check box position and bands")


@dataclass
class AdvanceEvent:
    previous_level: int
    new_level: int
    reason: str
    episodes_at_level: int
    recent_success_rate: float


class AdaptiveScheduler:
    """Advance once success >= threshold over *a complete* rolling window.

    If no threshold reached, advance on level's episode budget. Episodes
    counted only once from completed training episodes, never evaluation.
    """

    def __init__(
        self, n_levels=3, window=100, threshold=0.80, max_episodes_per_level=400
    ):
        if n_levels < 1 or window < 1 or not (0 < threshold <= 1):
            raise ValueError("Invalid scheduler configuration")
        if max_episodes_per_level < 1:
            raise ValueError("max_episodes_per_level must be positive")
        self.n_levels = n_levels
        self.window = window
        self.threshold = threshold
        self.max_episodes_per_level = max_episodes_per_level
        self.level = 0
        self.episodes_at_level = 0
        self.history = deque(maxlen=window)
        self.events = []

    @property
    def recent_success_rate(self):
        return sum(self.history) / len(self.history) if self.history else 0.0

    def record_training_episode(self, success):
        self.episodes_at_level += 1
        self.history.append(int(bool(success)))
        if self.level == self.n_levels - 1:
            return None
        threshold_met = (
            len(self.history) == self.window
            and self.recent_success_rate >= self.threshold
        )
        budget_reached = self.episodes_at_level >= self.max_episodes_per_level
        if not (threshold_met or budget_reached):
            return None
        event = AdvanceEvent(
            self.level,
            self.level + 1,
            "success" if threshold_met else "budget",
            self.episodes_at_level,
            self.recent_success_rate,
        )
        self.level += 1
        self.episodes_at_level = 0
        self.history.clear()  # fresh evidence on the new level
        self.events.append(event)
        return event


class FixedScheduler:
    """Advance by preset completed training episode milestones."""

    def __init__(self, milestones=(100, 200)):
        self.milestones = tuple(milestones)
        if sorted(self.milestones) != list(self.milestones):
            raise ValueError("milestones must be sorted")
        self.completed = 0
        self.level = 0

    def record_training_episode(self, success):
        del success
        self.completed += 1
        while (
            self.level < len(self.milestones)
            and self.completed >= self.milestones[self.level]
        ):
            self.level += 1
        return None
