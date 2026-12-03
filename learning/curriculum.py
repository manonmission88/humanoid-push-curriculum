"""Valid target distributions and success-adaptive distance schedule."""

from collections import deque

import numpy as np

"""Distance bands in meters for the 1.44 m square tabletop workspace."""
DEFAULT_BANDS = ((0.12, 0.22), (0.18, 0.42), (0.35, 0.95))


class TargetSelector:
    def __init__(
        self,
        mode="original",
        bands=DEFAULT_BANDS,
        seed=0,
        workspace=0.72,
        retain_easier=False,
        easier_proportion=0.15,
        success_radius=0.09,
    ):
        if mode not in ("original", "adaptive"):
            raise ValueError("mode must be original or adaptive")
        self.mode = mode
        self.bands = tuple(tuple(map(float, b)) for b in bands)
        self.rng = np.random.default_rng(seed)
        self.workspace = workspace
        self.level = 0
        self.retain_easier = retain_easier
        self.easier_proportion = float(easier_proportion)
        self.success_radius = float(success_radius)
        if not self.bands or any(
            a < self.success_radius or b <= a or b > 2 * workspace
            for a, b in self.bands
        ):
            raise ValueError("invalid distance bands")

    def sample(self, box):
        box = np.asarray(box, dtype=float)
        lo = -self.workspace + 0.12
        hi = self.workspace - 0.12
        band = self.bands[self.level]
        if (
            self.mode == "adaptive"
            and self.retain_easier
            and self.level > 0
            and self.rng.random() < self.easier_proportion
        ):
            band = self.bands[self.rng.integers(self.level)]
        for _ in range(5000):
            target = self.rng.uniform(lo, hi, size=2)
            d = float(np.linalg.norm(target - box))
            if d <= self.success_radius or d > self.bands[-1][1]:
                continue
            if self.mode == "original" or band[0] <= d <= band[1]:
                return target
        raise ValueError(
            "No valid target in configured distance band for this box position"
        )

    def advance(self):
        self.level = min(self.level + 1, len(self.bands) - 1)


class AdaptiveScheduler:
    def __init__(
        self, n_levels=3, window=100, threshold=0.8, max_episodes_per_level=400
    ):
        if min(n_levels, window, max_episodes_per_level) < 1 or not 0 < threshold <= 1:
            raise ValueError("invalid scheduler settings")
        self.n_levels = n_levels
        self.window = window
        self.threshold = threshold
        self.max_episodes = max_episodes_per_level
        self.level = 0
        self.at_level = 0
        self.history = deque(maxlen=window)

    def record(self, success):
        self.at_level += 1
        self.history.append(bool(success))
        if self.level >= self.n_levels - 1:
            return None
        met = (
            len(self.history) == self.window
            and sum(self.history) / self.window >= self.threshold
        )
        budget = self.at_level >= self.max_episodes
        if not (met or budget):
            return None
        reason = "success" if met else "budget"
        self.level += 1
        self.at_level = 0
        self.history.clear()
        return reason
