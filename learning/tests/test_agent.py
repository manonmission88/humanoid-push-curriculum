import tempfile
import unittest

from learning.agent import QLearningAgent


class AgentTests(unittest.TestCase):
    def test_bellman_and_terminal(self):
        a = QLearningAgent(alpha=0.5, gamma=0.9, epsilon=0)
        a.q[(1, 0, 0, 1)] = [0, 0, 0, 0]
        a.q[(0, 0, 1, 0)] = [4, 0, 0, 0]
        self.assertEqual(a.update((1, 0, 0, 1), 1, 2, (0, 0, 1, 0)), 2.8)
        self.assertEqual(a.update((1, 0, 0, 1), 1, 2, (0, 0, 1, 0), True), 2.4)

    def test_epsilon_and_save(self):
        a = QLearningAgent(seed=2)
        s = (0, 0, 1, 0)
        self.assertIn(a.act(s), range(4))
        a.update(s, 0, 1, s, True)
        self.assertNotEqual(a.values(s)[0], 0)

    def test_random_ties_and_evaluation_policy_is_greedy_without_updates(self):
        from learning.evaluate import evaluate

        a = QLearningAgent(epsilon=0.7, seed=22)
        s = (0, 0, 0, 0, 0, 0)
        picks = {a.act(s, explore=False) for _ in range(30)}
        self.assertGreater(len(picks), 1)
        evaluate(a, targets=[(0.2, 0)], episodes=1, max_steps=2)
        self.assertEqual(a.epsilon, 0.7)
        self.assertEqual(a.q, {})

    def test_save_and_load(self):
        a = QLearningAgent(seed=9)
        a.update((1, 2, 3, 4, 0, 0), 2, 1, (0, 0, 0, 0, 0, 0), terminal=True)
        with tempfile.TemporaryDirectory() as d:
            path = d + "/qtable.npz"
            a.save(path)
            b = QLearningAgent.load(path)
        self.assertEqual(
            a.q[(1, 2, 3, 4, 0, 0)].tolist(), b.q[(1, 2, 3, 4, 0, 0)].tolist()
        )
