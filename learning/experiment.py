"""Run paired baseline/adaptive runs at equal interaction budgets."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .agent import QLearningAgent
from .curriculum import DEFAULT_BANDS
from .evaluate import evaluate
from .train import train

COMMON = {
    "environment": {
        "name": "MuJoCo tabletop pushing",
        "workspace_m": [-0.72, 0.72],
        "success_radius_m": 0.09,
        "action_delta_m": 0.04,
        "control_interval_s": 0.12,
        "mujoco_timestep_s": 0.01,
        "simulation_steps_per_action": 12,
        "reward": {
            "progress_weight": 20.0,
            "step_penalty": 0.02,
            "hand_box_distance_penalty": 0.0,
            "success_bonus": 5.0,
        },
        "state_bins": {
            "pusher_box_xy_m": 0.04,
            "box_target_xy_m": 0.06,
            "box_velocity_xy_m_per_s": 0.04,
        },
    },
    "alpha": 0.2,
    "gamma": 0.95,
    "epsilon": 1.0,
    "epsilon_decay": 0.995,
    "epsilon_min": 0.05,
    "success_radius": 0.09,
    "bands": [list(b) for b in DEFAULT_BANDS],
    "scheduler_window": 100,
    "success_threshold": 0.8,
    "max_episodes_per_level": 400,
    "easier_proportion": 0.15,
    "evaluation_targets": [
        [0.36, 0.2],
        [-0.16, 0.2],
        [0.2, 0.6],
        [0.2, -0.45],
        [0.6, 0.2],
        [0.6, 0.6],
        [-0.45, -0.45],
        [-0.45, 0.2],
    ],
    "evaluation_box": [0.2, 0.2],
}
SMOKE = {
    **COMMON,
    "seeds": [11, 22, 33],
    "budget": 1200,
    "max_steps": 35,
    "eval_every": 300,
}
FULL = {
    **COMMON,
    "seeds": [11, 22, 33, 44, 55],
    "budget": 20000,
    "max_steps": 100,
    "eval_every": 2000,
}


def run(config=FULL, output="learning/results"):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    train_all = []
    eval_all = []
    for seed in config["seeds"]:
        for mode in ("original", "adaptive"):
            agent, tr, ev = train(
                mode=mode,
                seed=seed,
                budget=config["budget"],
                max_steps=config["max_steps"],
                eval_every=config.get("eval_every", 2000),
                output=None,
                alpha=config["alpha"],
                gamma=config["gamma"],
                epsilon=config["epsilon"],
                epsilon_decay=config["epsilon_decay"],
                epsilon_min=config["epsilon_min"],
                bands=config["bands"],
                window=config["scheduler_window"],
                threshold=config["success_threshold"],
                max_episodes_per_level=config["max_episodes_per_level"],
                easier_proportion=config["easier_proportion"],
                success_radius=config["success_radius"],
                evaluation_targets=config["evaluation_targets"],
                evaluation_box=config["evaluation_box"],
            )
            train_all.extend(tr)
            eval_all.extend(ev)
            agent.save(out / f"{mode}_{seed}.npz")
    _write(out / "training_metrics.csv", train_all)
    _write(out / "evaluation_metrics.csv", eval_all)
    # Aggregate final checkpoint evaluations by independent training seed.
    final = []
    for seed in config["seeds"]:
        for mode in ("original", "adaptive"):
            # Extract latest evaluation already performed for this run.
            rs = [r for r in eval_all if r["seed"] == seed and r["method"] == mode]
            final.extend(rs[-8:])
    summary = []
    for mode in ("original", "adaptive"):
        byseed = []
        for seed in config["seeds"]:
            rs = [r for r in final if r["seed"] == seed and r["method"] == mode]
            byseed.append(
                (
                    np.mean([r["success"] for r in rs]),
                    np.mean([r["final_target_distance"] for r in rs]),
                )
            )
        for metric, i in (("success_rate", 0), ("mean_final_target_distance", 1)):
            vals = np.array([x[i] for x in byseed])
            summary.append(
                {
                    "method": mode,
                    "metric": metric,
                    "mean": float(vals.mean()),
                    "std_across_seeds": float(vals.std(ddof=1))
                    if len(vals) > 1
                    else 0.0,
                    "standard_error": float(vals.std(ddof=1) / np.sqrt(len(vals)))
                    if len(vals) > 1
                    else 0.0,
                    "n_seeds": len(vals),
                }
            )
    _write(out / "summary.csv", summary)
    return train_all, eval_all, summary


def evaluate_saved(
    config_path="learning/results/config.json", output="learning/results"
):
    out = Path(output)
    config = json.loads(Path(config_path).read_text())
    rows = []
    existing = out / "evaluation_metrics.csv"
    if existing.exists():
        rows.extend(csv.DictReader(existing.open()))
    for seed in config["seeds"]:
        for mode in ("original", "adaptive"):
            agent = QLearningAgent.load(out / f"{mode}_{seed}.npz")
            # Replace any previous final checkpoint rows for this run, preserving
            # the intermediate learning curve evaluations.
            rows = [
                r
                for r in rows
                if not (
                    r["method"] == mode
                    and int(r["seed"]) == seed
                    and int(r["interactions"]) == config["budget"]
                )
            ]
            for r in evaluate(
                agent,
                targets=config["evaluation_targets"],
                episodes=8,
                seed=seed + 3000,
                max_steps=config["max_steps"],
                success_radius=config["success_radius"],
                box=config["evaluation_box"],
            ):
                rows.append(
                    {
                        "method": mode,
                        "seed": seed,
                        "interactions": config["budget"],
                        **r,
                    }
                )
    _write(out / "evaluation_metrics.csv", rows)
    summary = []
    for mode in ("original", "adaptive"):
        seedmeans = []
        for seed in config["seeds"]:
            rs = [r for r in rows if r["method"] == mode and r["seed"] == seed]
            seedmeans.append(
                (
                    sum(r["success"] for r in rs) / len(rs),
                    sum(r["final_target_distance"] for r in rs) / len(rs),
                )
            )
        import numpy as np

        for metric, i in (("success_rate", 0), ("mean_final_target_distance", 1)):
            values = np.array([x[i] for x in seedmeans])
            summary.append(
                {
                    "method": mode,
                    "metric": metric,
                    "mean": float(values.mean()),
                    "std_across_seeds": float(values.std(ddof=1)),
                    "standard_error": float(values.std(ddof=1) / len(values) ** 0.5),
                    "n_seeds": len(values),
                }
            )
    _write(out / "summary.csv", summary)
    return rows, summary


def _write(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--evaluate-only", action="store_true")
    p.add_argument("--output", default="learning/results")
    a = p.parse_args()
    if a.evaluate_only:
        evaluate_saved(output=a.output)
    else:
        cfg = dict(SMOKE if a.smoke else FULL)
        run(cfg, a.output)


if __name__ == "__main__":
    main()
