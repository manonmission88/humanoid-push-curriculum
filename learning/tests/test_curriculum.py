import unittest

from learning.curriculum import AdaptiveScheduler, TargetSelector


class CurriculumTests(unittest.TestCase):
    def test_full_window_success_and_budget_reason(self):
        s = AdaptiveScheduler(
            n_levels=2, window=3, threshold=0.8, max_episodes_per_level=8
        )
        self.assertIsNone(s.record(True))
        self.assertIsNone(s.record(True))
        self.assertEqual(s.record(True), "success")
        s = AdaptiveScheduler(
            n_levels=2, window=4, threshold=0.8, max_episodes_per_level=2
        )
        s.record(False)
        self.assertEqual(s.record(False), "budget")

    def test_sample(self):
        s = TargetSelector("adaptive", seed=3)
        p = s.sample([0, 0])
        d = (p[0] ** 2 + p[1] ** 2) ** 0.5
        self.assertGreaterEqual(d, s.bands[0][0])
        self.assertLessEqual(d, s.bands[0][1])
