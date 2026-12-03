"""Run ORIGINAL HumanoidBench H1Hand MuJoCo model without TD-MPC2/Gym imports.

The robot, table, object, textures, and collision meshes are loaded directly
from the official repository's humanoid_bench/assets/envs/h1hand_pos_push.xml.
The single-reach policy adapter below follows the logic documented in the
upstream wrappers.py and flax_to_torch.py (see ATTRIBUTION.md).

This is a demonstration / evaluation harness, NOT a trained high-level agent.
"""

import argparse
import csv
import inspect
import json
import sys
from pathlib import Path

import numpy as np

from curriculum import (
    AdaptiveScheduler,
    DistanceTargetSampler,
    FixedScheduler,
    goal_distance,
)


def upstream_root(args_root):
    root = Path(args_root).expanduser().resolve()
    path = root / "humanoid_bench/assets/envs/h1hand_pos_push.xml"
    if not path.is_file():
        raise FileNotFoundError(
            f"Cannot locate original HumanoidBench XML:\n{path}\n"
            "Clone https://github.com/carlosferrazza/humanoid-bench and pass "
            "--repo /path/to/humanoid-bench. Do not install the full benchmark."
        )
    return root, path


def load_model(xml_path):
    import mujoco

    try:
        model = mujoco.MjModel.from_xml_path(str(xml_path))
    except Exception as exc:
        raise RuntimeError(
            "MuJoCo could not load the original XML or its included assets. "
            "Check that the upstream repository was cloned completely. "
            f"Original error: {exc}"
        ) from exc
    data = mujoco.MjData(model)
    return mujoco, model, data


def reset_model(mj, model, data, rng=None, randomness=0.01):
    keyid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, "qpos0")
    if keyid >= 0:
        mj.mj_resetDataKeyframe(model, data, keyid)
    else:
        mj.mj_resetData(model, data)
    # Original HumanoidEnv.reset_model() adds uniform qpos noise [-.01,.01].
    # Retaining this avoids silently changing the task's initial-state distribution.
    if rng is not None and randomness:
        data.qpos[:] += rng.uniform(-randomness, randomness, size=model.nq)
    mj.mj_forward(model, data)
    data.ctrl[:] = np.clip(
        data.ctrl, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    )


def get_box_position(data):
    return np.asarray(data.joint("free_object").qpos[:3]).copy()


def get_left_hand_position(data):
    return np.asarray(data.site("left_hand").xpos).copy()


def goal_reward(data, goal):
    """Matches the reward terms and success radius in upstream envs/push.py."""
    box = get_box_position(data)
    hand = get_left_hand_position(data)
    d = goal_distance(box, goal)
    hand_distance = goal_distance(hand, box)
    success = d < 0.05
    return (-0.1 * hand_distance - d + (1000 if success else 0)), d, success


def _load_checkpoint(torch, checkpoint):
    load_kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = True
    # Older Torch lacks restricted loading; this fallback is for the bundled checkpoint.
    return torch.load(checkpoint, **load_kwargs)


def indices_for_reaching(mj, model):
    """Implement original SingleReachWrapper's named-joint body filtering."""
    pos_idxs, vel_idxs = [], []
    qi = vi = 0
    for i in range(model.njnt):
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, i) or ""
        typ = model.jnt_type[i]
        if name.startswith("free_"):
            if name == "free_base":
                pos_idxs.extend(range(qi, qi + 7))
                vel_idxs.extend(range(vi, vi + 6))
            qi += 7
            vi += 6
        elif not name.startswith(("lh_", "rh_")) and "wrist" not in name:
            pos_idxs.append(qi)
            vel_idxs.append(vi)
            qi += 1
            vi += 1
        else:
            qi += 1
            vi += 1
    return pos_idxs, vel_idxs


class FrozenReachController:
    """Frozen pretrained reaching policy; output controls original H1 actuators."""

    def __init__(self, mj, model, repo):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "Install the optional pretrained controller dependency: "
                "python -m pip install -r requirements-controller.txt"
            ) from exc
        self.torch = torch
        root = repo / "data" / "reach_one_hand"
        checkpoints = [root / "torch_model.pt", root / "mean.npy", root / "var.npy"]
        missing = [str(p) for p in checkpoints if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing original reaching-controller files: {missing}"
            )
        # Architecture mirrors upstream TorchModel(55,19): Linear, tanh,
        # Linear, tanh, Linear. Output is the low-level normalized action.
        self.network = torch.nn.Sequential(
            torch.nn.Linear(55, 256),
            torch.nn.Tanh(),
            torch.nn.Linear(256, 256),
            torch.nn.Tanh(),
            torch.nn.Linear(256, 19),
        )
        raw = _load_checkpoint(torch, checkpoints[0])
        # Upstream state_dict uses dense1/dense2/dense3 naming; remap into
        # the equivalent Sequential architecture created above.
        aliases = {"dense1.": "0.", "dense2.": "2.", "dense3.": "4."}
        weights = {}
        for name, value in raw.items():
            for prefix, replacement in aliases.items():
                if name.startswith(prefix):
                    name = replacement + name[len(prefix) :]
                    break
            weights[name] = value
        self.network.load_state_dict(weights, strict=True)
        self.network.eval()
        self.mean = np.load(checkpoints[1])[0]
        self.var = np.load(checkpoints[2])[0]
        self.body_idxs, self.body_vel_idxs = indices_for_reaching(mj, model)
        self.act_idxs = list(range(15)) + list(range(16, 20))
        if model.nu <= 20:
            raise ValueError(f"Expected H1Hand with >20 actuators; found {model.nu}")
        self.low, self.high = (
            model.actuator_ctrlrange[:, 0],
            model.actuator_ctrlrange[:, 1],
        )
        self.last_target = np.zeros(3, dtype=float)

    def step(self, data, desired_target):
        # Mirrors SingleReachWrapper: one high-level action moves target by
        # at most 0.1 m along each axis, then reach policy executes one step.
        delta = np.clip((desired_target - self.last_target) / 0.1, -1.0, 1.0)
        self.last_target = np.clip(
            self.last_target + 0.1 * delta, [0, -1, 0.8], [2, 1, 1.2]
        )
        qpos = data.qpos.copy()[self.body_idxs]
        qvel = data.qvel.copy()[self.body_vel_idxs]
        hand = get_left_hand_position(data)
        target = self.last_target.copy()
        offset = [qpos[0], qpos[1], 0]
        qpos[:3] -= offset
        hand -= offset
        target -= offset
        obs = np.concatenate((qpos[2:], qvel, hand, target))
        if obs.shape != (55,):
            raise RuntimeError(f"Expected 55 reaching inputs; got {obs.shape}")
        obs = (obs - self.mean) / np.sqrt(self.var + 1e-8)
        with self.torch.no_grad():
            act = self.network(self.torch.tensor(obs, dtype=self.torch.float32)).numpy()
        act = np.clip(act, -1, 1)
        ctrl = data.ctrl.copy()
        ctrl[self.act_idxs] = ((act + 1.0) / 2.0) * (
            self.high[self.act_idxs] - self.low[self.act_idxs]
        ) + self.low[self.act_idxs]
        ctrl[15] = 1.57
        ctrl[20] = 1.57
        data.ctrl[:] = np.clip(ctrl, self.low, self.high)


def scripted_reach_target(step, initial_box, goal):
    """A simple HAND-TARGET heuristic, not a learned pushing controller."""
    motion = goal - initial_box
    motion[2] = 0
    n = np.linalg.norm(motion)
    direction = motion / n if n > 1e-8 else np.array([1.0, 0.0, 0.0])
    behind = initial_box - 0.16 * direction
    behind[2] += 0.025
    hover = behind + [0.0, 0.0, 0.16]
    if step < 45:
        return hover
    if step < 90:
        return behind
    # Gradually move hand in direction of the goal.
    travel = min(0.65, (step - 90) * 0.0075)
    return behind + travel * direction


def hold_pose(model, data):
    """Keep the initial actuator commands; does not claim to push."""
    data.ctrl[:] = np.clip(
        data.ctrl, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    )


def mark_goal_in_scene(mj, renderer, goal):
    """Add a small RED marker to MuJoCo's render scene (not the physics)."""
    try:
        scene = renderer.scene
        if scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            geom,
            mj.mjtGeom.mjGEOM_SPHERE,
            np.array([0.045, 0.045, 0.045]),
            np.asarray(goal),
            np.eye(3).ravel(),
            np.array([1.0, 0.15, 0.15, 1.0]),
        )
        scene.ngeom += 1
    except (AttributeError, ValueError, TypeError):
        # If the installed renderer exposes a different scene interface,
        # simulation still runs; CSV contains the goal coordinates.
        pass


def simulate(args):
    repo, xml = upstream_root(args.repo)
    mj, model, data = load_model(xml)
    print(
        f"Loaded actual H1Hand MuJoCo model: nq={model.nq}, nv={model.nv}, nu={model.nu}"
    )
    print(f"Model XML: {xml}")
    rng = np.random.default_rng(args.seed)
    reset_model(mj, model, data, rng)
    print("Box initial position:", get_box_position(data))
    print("Left-hand position:", get_left_hand_position(data))
    if args.command == "check":
        for _ in range(10):
            hold_pose(model, data)
            mj.mj_step(model, data)
        print("PASS: model initialized and 10 physics steps completed.")
        return

    outdir = Path(args.output).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)
    sampler = DistanceTargetSampler(mode=args.mode, seed=args.seed)
    scheduler = (
        AdaptiveScheduler(
            window=args.window,
            threshold=args.threshold,
            max_episodes_per_level=args.max_episodes_per_level,
        )
        if args.mode == "adaptive"
        else FixedScheduler((args.fixed_at_1, args.fixed_at_2))
        if args.mode == "fixed"
        else None
    )
    policy = (
        FrozenReachController(mj, model, repo) if args.controller == "reach" else None
    )
    writer = None
    renderer = None
    if args.video:
        import imageio.v2 as imageio

        # Most Macs can render offscreen; this is optional and may fail if
        # OpenGL context is not available on this machine.
        renderer = mj.Renderer(model, height=args.height, width=args.width)
        writer = imageio.get_writer(
            str(outdir / f"{args.mode}_{args.controller}_h1.mp4"),
            fps=args.fps,
            macro_block_size=1,
        )

    stats = []
    try:
        for episode in range(args.episodes):
            reset_model(mj, model, data, rng)
            if policy is not None:
                policy.last_target[:] = 0
            box_start = get_box_position(data)
            level = scheduler.level if scheduler else 0
            goal = sampler.sample(box_start, level=level)
            start_dist = goal_distance(box_start, goal)
            reward = 0.0
            success = False
            dist = start_dist
            executed = 0
            for step in range(args.steps):
                if policy is None:
                    hold_pose(model, data)
                else:
                    target = scripted_reach_target(step, box_start.copy(), goal)
                    policy.step(data, target)
                for _ in range(10):  # upstream task uses frame_skip=10
                    mj.mj_step(model, data)
                reward, dist, success = goal_reward(data, goal)
                executed = step + 1
                if writer is not None and (step % args.render_every == 0):
                    renderer.update_scene(data, camera="cam_tabletop")
                    mark_goal_in_scene(mj, renderer, goal)
                    writer.append_data(renderer.render())
                if success:
                    break
            if scheduler is not None:
                event = scheduler.record_training_episode(success)
                if event:
                    print(
                        f"  curriculum advanced: {event.reason}: {event.previous_level} -> {event.new_level}"
                    )
            stats.append(
                dict(
                    episode=episode,
                    mode=args.mode,
                    controller=args.controller,
                    level=level,
                    seed=args.seed,
                    initial_distance=round(start_dist, 5),
                    final_distance=round(dist, 5),
                    success=int(success),
                    steps=executed,
                    reward=round(reward, 5),
                    target_x=round(goal[0], 5),
                    target_y=round(goal[1], 5),
                )
            )
            print(
                f"Episode {episode + 1:02d}: level={level}, "
                f"initial_dist={start_dist:.3f} m, final_dist={dist:.3f} m, "
                f"success={bool(success)}"
            )
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()

    with (outdir / f"{args.mode}_{args.controller}_episodes.csv").open(
        "w", newline=""
    ) as f:
        csvw = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
        csvw.writeheader()
        csvw.writerows(stats)
    if scheduler is not None and hasattr(scheduler, "events"):
        from dataclasses import asdict

        (outdir / "curriculum_events.json").write_text(
            json.dumps([asdict(e) for e in scheduler.events], indent=2)
        )
    print(
        f"Mean success rate (demonstration heuristic, NOT policy training): "
        f"{np.mean([r['success'] for r in stats]):.2%}"
    )
    print(f"Outputs saved in: {outdir.resolve()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("check", "demo"))
    ap.add_argument(
        "--repo",
        default="../humanoid-bench",
        help="Path to unmodified official upstream clone",
    )
    ap.add_argument(
        "--mode", choices=("original", "fixed", "adaptive"), default="adaptive"
    )
    ap.add_argument(
        "--controller",
        choices=("hold", "reach"),
        default="reach",
        help="hold = original pose/no pushing, reach = pretrained fixed reaching skill",
    )
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--steps", type=int, default=170)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default="outputs")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--render-every", type=int, default=4)
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--max-episodes-per-level", type=int, default=400)
    ap.add_argument("--fixed-at-1", type=int, default=100)
    ap.add_argument("--fixed-at-2", type=int, default=200)
    args = ap.parse_args()
    if args.episodes < 1 or args.steps < 1 or args.render_every < 1:
        ap.error("episodes, steps, and render-every must be positive")
    try:
        simulate(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
