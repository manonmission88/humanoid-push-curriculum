"""Fast, reproducible target-sampler study; requires only NumPy, not MuJoCo.

It analyzes *target difficulty*, not robot pushing performance or RL.
"""

import csv
from pathlib import Path

import numpy as np

from curriculum import LEVELS, DistanceTargetSampler, goal_distance


def main():
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    box = np.array([0.7, 0.0, 1.0])
    rows = []
    for seed in (42, 43, 44, 45, 46):
        for method in ("original", "adaptive"):
            sampler = DistanceTargetSampler(method, seed=seed)
            for level in [0] if method == "original" else range(len(LEVELS)):
                ds = []
                for _ in range(500):
                    g = sampler.sample(box, level=level)
                    ds.append(goal_distance(box, g))
                rows.append(
                    dict(
                        seed=seed,
                        method=method,
                        level=level,
                        mean_distance_m=round(float(np.mean(ds)), 5),
                        pct_near_20cm=round(float(np.mean(np.asarray(ds) <= 0.2)), 4),
                        min_distance_m=round(float(np.min(ds)), 5),
                        max_distance_m=round(float(np.max(ds)), 5),
                    )
                )
    with (out / "sampler_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for method in ("original", "adaptive"):
        for level in [0] if method == "original" else range(len(LEVELS)):
            values = np.array(
                [
                    r["mean_distance_m"]
                    for r in rows
                    if r["method"] == method and r["level"] == level
                ]
            )
            se = values.std(ddof=1) / np.sqrt(len(values))
            print(
                f"{method:8s} level {level}: "
                f"{values.mean():.3f} +/- {se:.3f} m (mean +/- SE, n=5 seeds)"
            )
    print("Saved outputs/sampler_results.csv")


if __name__ == "__main__":
    main()
