"""Interaction-budgeted Q-learning trainer and CLI."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .agent import QLearningAgent
from .curriculum import DEFAULT_BANDS, AdaptiveScheduler, TargetSelector
from .environment import PushingEnvironment
from .evaluate import evaluate


def train(
    mode="adaptive",
    seed=0,
    budget=20000,
    max_steps=60,
    alpha=0.2,
    gamma=0.95,
    epsilon=1.0,
    epsilon_decay=0.995,
    epsilon_min=0.05,
    eval_every=2000,
    output=None,
    bands=DEFAULT_BANDS,
    window=100,
    threshold=0.8,
    max_episodes_per_level=400,
    success_radius=0.09,
    evaluation_targets=None,
    fixed_target=None,
    easier_proportion=0.15,
    evaluation_box=(0.0, 0.0),
):
    env = PushingEnvironment(
        max_steps=max_steps, success_radius=success_radius, seed=seed
    )
    selector = TargetSelector(
        mode,
        bands=bands,
        seed=seed + 1,
        workspace=env.workspace,
        retain_easier=(mode == "adaptive"),
        easier_proportion=easier_proportion,
        success_radius=success_radius,
    )
    agent = QLearningAgent(alpha, gamma, epsilon, epsilon_decay, epsilon_min, seed)
    scheduler = (
        AdaptiveScheduler(
            n_levels=len(selector.bands),
            window=window,
            threshold=threshold,
            max_episodes_per_level=max_episodes_per_level,
        )
        if mode == "adaptive"
        else None
    )
    rows = []
    evrows = []
    action_counts = np.zeros(4, dtype=int)
    q_updates = 0
    state_action_visits = {}
    interactions = episodes = 0
    state = None
    ep_steps = 0
    ep_return = 0.0
    for r in evaluate(
        agent,
        targets=evaluation_targets,
        episodes=8,
        seed=seed + 3000,
        max_steps=max_steps,
        success_radius=success_radius,
        box=evaluation_box,
    ):
        evrows.append({"method": mode, "seed": seed, "interactions": 0, **r})
    while interactions < budget:
        if state is None:
            # Sample box, then a valid target from selected distribution.
            box = (
                np.zeros(2)
                if fixed_target is not None
                else env.rng.uniform(-0.25, 0.25, size=2)
            )
            target = (
                np.asarray(fixed_target, dtype=float)
                if fixed_target is not None
                else selector.sample(box)
            )
            direction = target - box
            direction /= np.linalg.norm(direction)
            hand = box - 0.22 * direction
            state = env.reset(box=box, target=target, hand=hand)
            ep_steps = 0
            ep_return = 0.0
        action = agent.act(state)
        action_counts[action] += 1
        state_action_visits[(tuple(state), action)] = (
            state_action_visits.get((tuple(state), action), 0) + 1
        )
        nxt, reward, term, trunc, info = env.step(action)
        agent.update(state, action, reward, nxt, terminal=term)
        q_updates += 1
        interactions += 1
        ep_steps += 1
        ep_return += reward
        # Checkpoints are measured at exact interaction counts, even mid-episode.
        if interactions % eval_every == 0 or interactions == budget:
            for r in evaluate(
                agent,
                targets=evaluation_targets,
                episodes=8,
                seed=seed + 3000,
                max_steps=max_steps,
                success_radius=success_radius,
                box=evaluation_box,
            ):
                evrows.append(
                    {"method": mode, "seed": seed, "interactions": interactions, **r}
                )
        state = nxt
        done = term or trunc
        if done:
            episodes += 1
            completed_level = selector.level
            reason = scheduler.record(info["success"]) if scheduler else ""
            if scheduler:
                selector.level = scheduler.level
            rows.append(
                {
                    "method": mode,
                    "seed": seed,
                    "interactions": interactions,
                    "episode": episodes,
                    "episode_return": ep_return,
                    "episode_length": ep_steps,
                    "success": int(info["success"]),
                    "curriculum_level": completed_level,
                    "advancement_reason": reason or "",
                    "q_value_l1": float(sum(np.abs(v).sum() for v in agent.q.values())),
                    "q_updates": q_updates,
                    "visited_state_actions": len(state_action_visits),
                    "action_0_count": int(action_counts[0]),
                    "action_1_count": int(action_counts[1]),
                    "action_2_count": int(action_counts[2]),
                    "action_3_count": int(action_counts[3]),
                    "episode_complete": 1,
                }
            )
            agent.decay_epsilon()
            state = None
    if state is not None:
        rows.append(
            {
                "method": mode,
                "seed": seed,
                "interactions": interactions,
                "episode": episodes + 1,
                "episode_return": ep_return,
                "episode_length": ep_steps,
                "success": 0,
                "curriculum_level": selector.level,
                "advancement_reason": "",
                "q_value_l1": float(sum(np.abs(v).sum() for v in agent.q.values())),
                "q_updates": q_updates,
                "visited_state_actions": len(state_action_visits),
                "action_0_count": int(action_counts[0]),
                "action_1_count": int(action_counts[1]),
                "action_2_count": int(action_counts[2]),
                "action_3_count": int(action_counts[3]),
                "episode_complete": 0,
            }
        )
    if output:
        out = Path(output)
        out.mkdir(parents=True, exist_ok=True)
        _write(out / "training_metrics.csv", rows)
        _write(out / "evaluation_metrics.csv", evrows)
        agent.save(out / f"{mode}_{seed}.npz")
    return agent, rows, evrows


def _write(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["original", "adaptive"], default="adaptive")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=int, default=20000)
    p.add_argument("--max-steps", type=int, default=60)
    p.add_argument("--output", default="learning/results")
    a = p.parse_args()
    train(a.mode, a.seed, a.budget, a.max_steps, output=a.output)


if __name__ == "__main__":
    main()
