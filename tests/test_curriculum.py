import unittest

import numpy as np

from curriculum import (
    SUCCESS_RADIUS,
    X_RANGE,
    Y_RANGE,
    AdaptiveScheduler,
    DistanceTargetSampler,
    FixedScheduler,
    goal_distance,
)

BOX = np.array([0.7, 0.0, 1.0])


class Tests(unittest.TestCase):
    def test_original_distribution_workspace(self):
        s = DistanceTargetSampler("original", seed=42)
        for _ in range(100):
            x, y, z = s.sample(BOX)
            self.assertTrue(X_RANGE[0] <= x <= X_RANGE[1])
            self.assertTrue(Y_RANGE[0] <= y <= Y_RANGE[1])
            self.assertEqual(z, 1.0)

    def test_nested_curriculum_bands(self):
        s = DistanceTargetSampler("adaptive", seed=1)
        for level, (_, hi) in enumerate(s.bands):
            for _ in range(70):
                g = s.sample(BOX, level)
                d = goal_distance(BOX, g)
                self.assertGreater(d, SUCCESS_RADIUS)
                self.assertLessEqual(d, hi)
                self.assertTrue(X_RANGE[0] <= g[0] <= X_RANGE[1])
                self.assertTrue(Y_RANGE[0] <= g[1] <= Y_RANGE[1])

    def test_determinism(self):
        a = DistanceTargetSampler("original", seed=25)
        b = DistanceTargetSampler("original", seed=25)
        for _ in range(15):
            np.testing.assert_allclose(a.sample(BOX), b.sample(BOX))

    def test_success_progression(self):
        c = AdaptiveScheduler(window=5, threshold=0.8, max_episodes_per_level=20)
        self.assertEqual(c.level, 0)
        for success in [1, 1, 1, 0]:
            self.assertIsNone(c.record_training_episode(success))
        e = c.record_training_episode(True)
        self.assertEqual((e.reason, e.new_level), ("success", 1))
        self.assertEqual(len(c.history), 0)

    def test_budget_advance(self):
        c = AdaptiveScheduler(window=100, max_episodes_per_level=3)
        for _ in range(2):
            self.assertIsNone(c.record_training_episode(False))
        event = c.record_training_episode(False)
        self.assertEqual(event.reason, "budget")
        self.assertEqual(c.level, 1)

    def test_do_not_advance_without_complete_window(self):
        c = AdaptiveScheduler(window=100, max_episodes_per_level=300)
        for _ in range(99):
            self.assertIsNone(c.record_training_episode(True))
        self.assertEqual(c.level, 0)

    def test_never_exceed_max_level(self):
        c = AdaptiveScheduler(n_levels=2, window=1, max_episodes_per_level=1)
        for _ in range(20):
            c.record_training_episode(True)
        self.assertEqual(c.level, 1)
        self.assertEqual(len(c.events), 1)

    def test_fixed_schedule(self):
        c = FixedScheduler(milestones=(2, 4))
        for i in range(5):
            c.record_training_episode(False)
        self.assertEqual(c.level, 2)


if __name__ == "__main__":
    unittest.main()
