import unittest

import mujoco
import numpy as np

from learning.environment import PushingEnvironment


class EnvironmentTests(unittest.TestCase):
    def test_model_and_deterministic_reset(self):
        a, b = PushingEnvironment(), PushingEnvironment()
        self.assertIsInstance(a.model, mujoco.MjModel)
        self.assertEqual(a.reset(seed=4), b.reset(seed=4))
        self.assertEqual(a.box.tolist(), b.box.tolist())

    def test_stationary_without_contact(self):
        e = PushingEnvironment()
        e.reset(box=(0, 0), target=(0.4, 0), hand=(-0.5, -0.4))
        initial = e.box.copy()
        for _ in range(10):
            e.step(2)
        np.testing.assert_allclose(e.box, initial, atol=0.015)

    def test_physical_contact_push_and_target(self):
        e = PushingEnvironment(max_steps=80)
        e.reset(box=(0, 0), target=(0.30, 0), hand=(-0.22, 0))
        initial_distance = e.distance()
        contacts = 0
        for _ in range(80):
            _, _, term, trunc, info = e.step(1)
            contacts += info["contact"]
            if term or trunc:
                break
        self.assertGreater(contacts, 0)
        self.assertGreater(e.box[0], 0.12)
        self.assertLess(e.distance(), e.success_radius)
        self.assertTrue(info["success"])
        print(
            f"scripted push: initial box-target={initial_distance:.3f} m, final={e.distance():.3f} m, interactions={e.steps}, contacts={contacts}"
        )

    def test_random_actions_can_make_contact(self):
        e = PushingEnvironment(max_steps=35, seed=99)
        rng = np.random.default_rng(99)
        contact_interactions = 0
        for _ in range(12):
            e.reset()
            for _ in range(35):
                _, _, term, trunc, info = e.step(int(rng.integers(4)))
                contact_interactions += int(info["contact"])
                if term or trunc:
                    break
        self.assertGreater(contact_interactions, 0)

    def test_target_reset_validation_and_reward(self):
        e = PushingEnvironment(max_steps=1, success_radius=0.1)
        e.reset(box=(0, 0), target=(0.4, 0), hand=(-0.5, -0.4))
        old = e.distance()
        _, reward, term, trunc, info = e.step(2)
        expected = e.progress_weight * (old - info["distance"]) - e.step_penalty
        self.assertAlmostEqual(reward, expected, places=6)
        self.assertTrue(trunc)
        self.assertFalse(term)
        with self.assertRaises(ValueError):
            e.reset(box=(0, 0), target=(0.02, 0), hand=(-0.3, 0))

    def test_success_reward(self):
        e = PushingEnvironment(max_steps=80)
        e.reset(box=(0, 0), target=(0.3, 0), hand=(-0.22, 0))
        rewards = []
        for _ in range(80):
            _, reward, term, trunc, _ = e.step(1)
            rewards.append(reward)
            if term or trunc:
                break
        self.assertTrue(term)
        self.assertGreater(rewards[-1], e.success_bonus)
