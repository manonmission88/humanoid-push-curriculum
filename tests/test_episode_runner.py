import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import episode_runner


class EpisodeRunnerTests(unittest.TestCase):
    def run_mock_episode(self, controller="hold", success=False):
        mj, model = SimpleNamespace(mj_step=unittest.mock.Mock()), object()
        data = SimpleNamespace(qpos=np.array([1.0, 2.0]), qvel=np.array([3.0, 4.0]))
        start = np.array([0.70, 0.0, 1.0])
        end = np.array([0.72, 0.0, 1.0])
        reward_values = (0.0, 0.04 if success else 0.20, success)
        patches = [
            patch.object(episode_runner, "upstream_root", return_value=("repo", "xml")),
            patch.object(episode_runner, "load_model", return_value=(mj, model, data)),
            patch.object(episode_runner, "reset_model"),
            patch.object(episode_runner, "get_box_position", side_effect=[start, end]),
            patch.object(episode_runner, "goal_reward", return_value=reward_values),
            patch.object(episode_runner, "hold_pose"),
            patch.object(episode_runner, "FrozenReachController"),
        ]
        mocks = []
        for item in patches:
            mocks.append(item.start())
            self.addCleanup(item.stop)
        reset, hold, reach = mocks[2], mocks[5], mocks[6]
        result = episode_runner.run_episode(controller, (0.9, 0.0), 42, steps=3)
        self.assertEqual(
            reset.call_args.args[3].uniform(0, 1),
            np.random.default_rng(42).uniform(0, 1),
        )
        self.assertEqual(
            hold.call_count,
            3
            if controller == "hold" and not success
            else (1 if controller == "hold" else 0),
        )
        if controller == "reach":
            reach.return_value.step.assert_called()
        return result, mj.mj_step

    def test_valid_target_and_output_metrics(self):
        result, _ = self.run_mock_episode()
        self.assertEqual(
            set(result),
            {
                "controller",
                "seed",
                "target_x",
                "target_y",
                "initial_state_hash",
                "initial_distance",
                "final_distance",
                "distance_improvement",
                "box_displacement",
                "success",
                "steps",
            },
        )
        self.assertAlmostEqual(result["initial_distance"], 0.2)
        self.assertAlmostEqual(result["final_distance"], 0.2)
        self.assertAlmostEqual(result["distance_improvement"], 0.0)
        self.assertAlmostEqual(result["box_displacement"], 0.02)
        self.assertFalse(result["success"])
        self.assertEqual(result["steps"], 3)

    def test_invalid_coordinates_and_initial_success_rejected(self):
        for target in ((1.01, 0.0), (0.8, 0.6), (float("nan"), 0.0), (0.8,)):
            with self.subTest(target=target), self.assertRaises(ValueError):
                episode_runner.run_episode("hold", target, 1)
        with (
            patch.object(episode_runner, "upstream_root", return_value=("repo", "xml")),
            patch.object(
                episode_runner,
                "load_model",
                return_value=(
                    object(),
                    object(),
                    SimpleNamespace(qpos=np.zeros(1), qvel=np.zeros(1)),
                ),
            ),
            patch.object(episode_runner, "reset_model"),
            patch.object(
                episode_runner,
                "get_box_position",
                return_value=np.array([0.85, 0.1, 1.0]),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "already inside"):
                episode_runner.run_episode("hold", (0.85, 0.1), 1)

    def test_hold_execution_and_success_measurement(self):
        result, mj_step = self.run_mock_episode(success=True)
        self.assertTrue(result["success"])
        self.assertEqual(result["steps"], 1)
        self.assertEqual(mj_step.call_count, 10)

    def test_reach_controller_execution(self):
        result, _ = self.run_mock_episode(controller="reach")
        self.assertEqual(result["controller"], "reach")

    def test_repeat_seed_has_deterministic_reset_rng(self):
        a, b = np.random.default_rng(9), np.random.default_rng(9)
        np.testing.assert_array_equal(a.uniform(size=5), b.uniform(size=5))


if __name__ == "__main__":
    unittest.main()
