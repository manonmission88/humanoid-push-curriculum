"""Deterministic greedy policy evaluation on a fixed held-out target set."""

import numpy as np

from .environment import PushingEnvironment


def evaluate(
    agent,
    targets=None,
    episodes=20,
    seed=9000,
    max_steps=100,
    success_radius=0.09,
    box=(0.0, 0.0),
):
    env = PushingEnvironment(
        max_steps=max_steps, success_radius=success_radius, seed=seed
    )
    targets = targets or [
        (0.36, 0.0),
        (-0.36, 0.0),
        (0.0, 0.36),
        (0.0, -0.36),
        (0.25, 0.25),
        (-0.25, 0.25),
        (0.25, -0.25),
        (-0.25, -0.25),
    ]
    rows = []
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0
    for i in range(episodes):
        target = targets[i % len(targets)]
        episode_box = np.asarray(box, dtype=float)
        direction = np.asarray(target, dtype=float) - episode_box
        direction /= np.linalg.norm(direction)
        hand = episode_box - 0.22 * direction
        state = env.reset(seed=seed + i, target=target, box=episode_box, hand=hand)
        done = False
        steps = 0
        total = 0
        while not done:
            action = agent.act(state, explore=False)
            state, reward, term, trunc, info = env.step(action)
            total += reward
            steps += 1
            done = term or trunc
        rows.append(
            {
                "success": int(info["success"]),
                "final_target_distance": info["final_target_error"],
                "episode_length": steps,
                "steps_to_success": steps if info["success"] else "",
                "return": total,
                "box_displacement": info["box_displacement"],
            }
        )
    agent.epsilon = old_epsilon
    return rows
