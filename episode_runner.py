"""Reusable, untrained-heuristic H1Hand episode runner for paired controller tests.

Requires a sibling checkout of HumanoidBench and the existing
h1_push_simulation.py module from humanoid-push-curriculum.
"""

import hashlib

import numpy as np

from h1_push_simulation import (
    FrozenReachController,
    get_box_position,
    goal_reward,
    hold_pose,
    load_model,
    reset_model,
    scripted_reach_target,
    upstream_root,
)


def run_episode(
    controller: str,
    target_xy: tuple[float, float],
    seed: int,
    steps: int = 170,
    repo: str = "../humanoid-bench",
) -> dict:
    """Run original H1Hand physics with a hold or scripted-reaching controller.

    The same seed and target_xy give matched initial conditions across controllers.
    This is *not* high-level RL training or curriculum-learning evaluation.
    """
    if controller not in ("hold", "reach"):
        raise ValueError("controller must be 'hold' or 'reach'")
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be >= 1")
    try:
        xy = np.asarray(target_xy, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("target_xy must contain two finite numbers") from exc
    if xy.shape != (2,) or not np.all(np.isfinite(xy)):
        raise ValueError("target_xy must contain two finite numbers")
    if not (0.7 <= xy[0] <= 1.0 and -0.5 <= xy[1] <= 0.5):
        raise ValueError("target_xy is outside the original pushing workspace")

    repo_root, xml_path = upstream_root(repo)
    mj, model, data = load_model(xml_path)
    reset_model(mj, model, data, np.random.default_rng(seed))
    box_start = get_box_position(data)
    initial_state_hash = hashlib.sha256(
        np.asarray(data.qpos).tobytes() + np.asarray(data.qvel).tobytes()
    ).hexdigest()
    goal = np.array([xy[0], xy[1], 1.0], dtype=float)
    initial_distance = float(np.linalg.norm(box_start - goal))
    if initial_distance < 0.05:
        raise ValueError("Target is already inside the 5 cm success radius")

    policy = (
        FrozenReachController(mj, model, repo_root) if controller == "reach" else None
    )
    if policy is not None:
        policy.last_target[:] = 0.0

    success = False
    executed = 0
    for step in range(steps):
        if policy is None:
            hold_pose(model, data)
        else:
            hand_target = scripted_reach_target(step, box_start.copy(), goal.copy())
            policy.step(data, hand_target)
        for _ in range(10):
            mj.mj_step(model, data)
        _, final_distance, success = goal_reward(data, goal)
        executed = step + 1
        if success:
            break

    box_end = get_box_position(data)
    return {
        "controller": controller,
        "seed": int(seed),
        "target_x": float(xy[0]),
        "target_y": float(xy[1]),
        "initial_state_hash": initial_state_hash,
        "initial_distance": initial_distance,
        "final_distance": float(final_distance),
        "distance_improvement": float(initial_distance - final_distance),
        "box_displacement": float(np.linalg.norm(box_end - box_start)),
        "success": bool(success),
        "steps": executed,
    }
