"""Fixed-easy-target learning gate; full curriculum runs only after improvement."""

import json
from pathlib import Path

import numpy as np

from .agent import QLearningAgent
from .evaluate import evaluate
from .train import train


def run(output="learning/results/pilot_metrics.json"):
    seed = 501
    target = (0.16, 0.0)
    common = dict(targets=[target], episodes=40, max_steps=55, seed=510)
    baseline = evaluate(QLearningAgent(seed=seed), **common)
    agent, training, _ = train(
        mode="original",
        seed=seed,
        budget=15000,
        max_steps=55,
        eval_every=3000,
        alpha=0.35,
        gamma=0.97,
        epsilon_decay=0.97,
        epsilon_min=0.03,
        evaluation_targets=[target],
        fixed_target=target,
    )
    trained = evaluate(agent, **common)
    base_success = float(np.mean([r["success"] for r in baseline]))
    train_success = float(np.mean([r["success"] for r in trained]))
    base_distance = float(np.mean([r["final_target_distance"] for r in baseline]))
    train_distance = float(np.mean([r["final_target_distance"] for r in trained]))
    result = {
        "task": "fixed easy target at (0.16, 0.0) m from box at (0, 0) m",
        "seed": seed,
        "training_interactions": 15000,
        "evaluation_episodes": 40,
        "baseline_success_rate": base_success,
        "trained_success_rate": train_success,
        "baseline_mean_final_distance_m": base_distance,
        "trained_mean_final_distance_m": train_distance,
        "q_table_states": len(agent.q),
        "q_value_l1": float(sum(np.abs(v).sum() for v in agent.q.values())),
        "visited_state_actions": int(training[-1]["visited_state_actions"]),
        "action_counts": [training[-1][f"action_{i}_count"] for i in range(4)],
        "gate_passed": bool(
            train_success > base_success and train_distance < base_distance - 0.01
        ),
        "interpretation": "Full curriculum comparison is permitted only if the trained agent improves both fixed-task success and final distance.",
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    import sys

    sys.exit(0 if run()["gate_passed"] else 1)
