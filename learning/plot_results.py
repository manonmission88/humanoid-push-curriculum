"""Create publication-readable figures from executed evaluation CSV rows."""

import argparse
import csv
import json
import os
from pathlib import Path

Path("learning/results/.mplconfig").mkdir(parents=True, exist_ok=True)
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path("learning/results/.mplconfig").resolve())
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(directory="learning/results"):
    d = Path(directory)
    with (d / "evaluation_metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (d / "summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    config = json.loads((d / "config.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for mode, label in (
        ("original", "Original distribution"),
        ("adaptive", "Adaptive curriculum"),
    ):
        subset = [r for r in rows if r["method"] == mode]
        xs = sorted({int(r["interactions"]) for r in subset})
        means, errors, distmeans, disterrs = [], [], [], []
        for x in xs:
            at = [r for r in subset if int(r["interactions"]) == x]
            byseed = [
                [r for r in at if int(r["seed"]) == seed] for seed in config["seeds"]
            ]
            succ = [
                np.mean([float(r["success"]) for r in group])
                for group in byseed
                if group
            ]
            dist = [
                np.mean([float(r["final_target_distance"]) for r in group])
                for group in byseed
                if group
            ]
            means.append(np.mean(succ))
            errors.append(
                np.std(succ, ddof=1) / np.sqrt(len(succ)) if len(succ) > 1 else 0
            )
            distmeans.append(np.mean(dist))
            disterrs.append(
                np.std(dist, ddof=1) / np.sqrt(len(dist)) if len(dist) > 1 else 0
            )
        axes[0].errorbar(xs, means, yerr=errors, marker="o", label=label, capsize=3)
        axes[1].errorbar(
            xs, distmeans, yerr=disterrs, marker="o", label=label, capsize=3
        )
    axes[0].set(
        title="MuJoCo tabletop pushing: success",
        xlabel="Environment interactions",
        ylabel="Success rate",
    )
    axes[0].set_ylim(-0.03, 1.03)
    axes[1].set(
        title="MuJoCo tabletop pushing: final distance",
        xlabel="Environment interactions",
        ylabel="Box-to-target distance (m)",
    )
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(f"Mean ± standard error across {len(config['seeds'])} training seeds")
    fig.tight_layout()
    fig.savefig(d / "learning_curves.png", dpi=160)
    plt.close(fig)
    finalx = max(int(r["interactions"]) for r in rows)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    metrics = (
        ("success_rate", "Evaluation success rate", (0, 1.05)),
        ("mean_final_target_distance", "Final distance (m)", None),
    )
    for ax, (metric, label, ylim) in zip(axes, metrics):
        data = [
            next(r for r in summary if r["method"] == mode and r["metric"] == metric)
            for mode in ("original", "adaptive")
        ]
        ax.bar(
            [0, 1],
            [float(r["mean"]) for r in data],
            yerr=[float(r["standard_error"]) for r in data],
            capsize=5,
            color=["#306eb4", "#dc6e2d"],
        )
        ax.set_xticks([0, 1], ["Original", "Adaptive"])
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(
        f"Final evaluation at {finalx} interactions | {len(config['seeds'])} seeds\nError bars: standard error across training seeds"
    )
    fig.tight_layout()
    fig.savefig(d / "final_comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="learning/results")
    plot(parser.parse_args().output)
