"""Compare the existing hold and frozen reach controllers on matched episodes."""

import argparse
import csv
from pathlib import Path

from episode_runner import run_episode


def compare(
    controller="both",
    seed=42,
    x=0.85,
    y=0.10,
    steps=170,
    repo="../humanoid-bench",
    output="outputs/controller_comparison.csv",
):
    controllers = ("hold", "reach") if controller == "both" else (controller,)
    rows = [
        run_episode(name, (x, y), seed, steps=steps, repo=repo) for name in controllers
    ]
    if len(rows) == 2:
        keys = (
            "seed",
            "target_x",
            "target_y",
            "initial_distance",
            "initial_state_hash",
        )
        baseline = rows[0]
        for row in rows[1:]:
            if any(row[key] != baseline[key] for key in keys):
                raise RuntimeError(
                    "Controllers did not receive matched initial conditions"
                )

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"{'controller':<12} {'start (m)':>10} {'final (m)':>10} "
        f"{'improvement (m)':>16} {'box moved (m)':>14} {'success':>8} {'steps':>7}"
    )
    for row in rows:
        print(
            f"{row['controller']:<12} {row['initial_distance']:>10.3f} "
            f"{row['final_distance']:>10.3f} {row['distance_improvement']:>16.3f} "
            f"{row['box_displacement']:>14.3f} {str(row['success']):>8} {row['steps']:>7}"
        )
    print(f"CSV saved to {destination}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--controller", choices=("hold", "reach", "both"), default="both"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--x", type=float, default=0.85)
    parser.add_argument("--y", type=float, default=0.10)
    parser.add_argument("--steps", type=int, default=170)
    parser.add_argument("--repo", default="../humanoid-bench")
    parser.add_argument("--output", default="outputs/controller_comparison.csv")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    compare(
        args.controller, args.seed, args.x, args.y, args.steps, args.repo, args.output
    )


if __name__ == "__main__":
    main()
