import csv
import json
import tempfile
import unittest
from pathlib import Path

from learning.agent import QLearningAgent
from learning.evaluate import evaluate
from learning.train import train


class ExperimentTests(unittest.TestCase):
    def test_evaluation_no_update_and_reproducible(self):
        a = QLearningAgent(seed=2)
        rng_before = a.rng.bit_generator.state
        first = evaluate(a, episodes=2)
        self.assertEqual(first, evaluate(a, episodes=2))
        self.assertEqual(a.rng.bit_generator.state, rng_before)
        self.assertEqual(a.q, {})

    def test_equal_budget(self):
        _, b, _ = train("original", seed=4, budget=50, max_steps=7, eval_every=100)
        _, c, _ = train("adaptive", seed=4, budget=50, max_steps=7, eval_every=100)
        self.assertEqual(b[-1]["interactions"], 50)
        self.assertEqual(c[-1]["interactions"], 50)

    def test_experiment_output_schema(self):
        from learning.experiment import COMMON, evaluate_saved, run

        cfg = {**COMMON, "seeds": [7], "budget": 12, "max_steps": 4, "eval_every": 6}
        with tempfile.TemporaryDirectory() as d:
            _, original_evaluations, original_summary = run(cfg, d)
            saved_evaluations, saved_summary = evaluate_saved(output=d)
            self.assertEqual(len(original_evaluations), len(saved_evaluations))
            self.assertEqual(original_summary, saved_summary)
            self.assertIn("environment", json.loads(Path(d, "config.json").read_text()))
            with Path(d, "training_metrics.csv").open() as f:
                train_rows = list(csv.DictReader(f))
            with Path(d, "evaluation_metrics.csv").open() as f:
                eval_rows = list(csv.DictReader(f))
            with Path(d, "summary.csv").open() as f:
                summary_rows = list(csv.DictReader(f))
        self.assertTrue(train_rows and eval_rows and summary_rows)
        self.assertEqual({r["method"] for r in eval_rows}, {"original", "adaptive"})
        self.assertTrue(
            {
                "success",
                "final_target_distance",
                "steps_to_success",
                "box_displacement",
            }.issubset(eval_rows[0])
        )
