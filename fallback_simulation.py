"""OPTIONAL fallback: real 3D MuJoCo box contact with a kinematic hand sphere.

NOT the HumanoidBench humanoid. Table and box dimensions reflect upstream
humanoid_bench/assets/tasks/push.xml and reward uses envs/push.py terms.
This runs without cloning upstream assets or installing Torch.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from curriculum import DistanceTargetSampler, goal_distance

MODEL = r"""<mujoco model="curriculum_tabletop_fallback">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <default><geom friction="1.2 0.005 0.0001" condim="3"/></default>
  <visual><global offwidth="640" offheight="480"/></visual>
  <worldbody>
    <light pos="1 0 3" diffuse="1 1 1"/>
    <camera name="table" pos="1.5 -1.7 1.7" xyaxes="1 0 0 0 0.55 0.83"/>
    <geom name="floor" type="plane" size="3 3 .1" rgba=".92 .94 .97 1"/>
    <!-- Upstream table: top center (0.9,0,0.85), halfsize (.5,1,.05) -->
    <body name="table" pos="0.9 0 0.45">
      <geom name="table_top" type="box" pos="0 0 .4" size=".5 1 .05"
            rgba=".53 .36 .22 1" friction=".8 .005 .001"/>
    </body>
    <body name="object" pos=".7 0 1">
      <freejoint name="free_object"/>
      <geom name="object_geom" type="box" size=".1 .1 .1" mass=".3"
            rgba=".53 .65 .77 1" friction="1 .005 .001"/>
    </body>
    <body name="fingertip" mocap="true" pos=".4 0 1.0">
      <geom name="finger" type="sphere" size=".065" rgba=".18 .42 .77 1"/>
    </body>
  </worldbody>
</mujoco>"""


def run(args):
    import mujoco as mj

    model = mj.MjModel.from_xml_string(MODEL)
    data = mj.MjData(model)
    output = Path(args.output)
    output.mkdir(exist_ok=True)
    sampler = DistanceTargetSampler(args.mode, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    video = writer = renderer = None
    if args.video:
        import imageio.v2 as imageio

        renderer = mj.Renderer(model, width=480, height=360)
        writer = imageio.get_writer(
            str(output / f"fallback_{args.mode}.mp4"), fps=20, macro_block_size=1
        )
    results = []
    try:
        for episode in range(args.episodes):
            mj.mj_resetData(model, data)
            # The fallback adds small initial box jitter, as a simple model
            # of upstream reset randomization (not the full upstream reset).
            data.joint("free_object").qpos[:3] += rng.uniform(-0.01, 0.01, 3)
            mj.mj_forward(model, data)
            start = np.asarray(data.joint("free_object").qpos[:3]).copy()
            goal = sampler.sample(start, 0)
            direction = goal - start
            direction[2] = 0
            length = np.linalg.norm(direction)
            direction = direction / max(length, 1e-10)
            behind = start - direction * 0.24
            behind[2] = 1.03
            reward = 0
            success = False
            dist = goal_distance(start, goal)
            for step in range(args.steps):
                # Artificial kinematic hand: move from behind box toward goal.
                f = (step + 1) / args.steps
                data.mocap_pos[0] = behind + direction * f * (length + 0.43)
                for _ in range(8):
                    mj.mj_step(model, data)
                box = np.asarray(data.joint("free_object").qpos[:3]).copy()
                d = goal_distance(box, goal)
                hand_dist = goal_distance(np.asarray(data.mocap_pos[0]), box)
                success = bool(d < 0.05)
                reward = -0.1 * hand_dist - d + (1000 if success else 0)
                dist = d
                if writer is not None and step % 4 == 0:
                    renderer.update_scene(data, camera="table")
                    from h1_push_simulation import mark_goal_in_scene

                    mark_goal_in_scene(mj, renderer, goal)
                    writer.append_data(renderer.render())
                if success:
                    break
            results.append(
                dict(
                    episode=episode,
                    mode=args.mode,
                    initial_distance=round(length, 5),
                    final_distance=round(dist, 5),
                    success=int(success),
                    reward=round(reward, 5),
                )
            )
            print(
                f"Episode {episode}: start={length:.3f} m final={dist:.3f} m success={success}"
            )
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()
    with (output / f"fallback_{args.mode}.csv").open("w", newline="") as f:
        cw = csv.DictWriter(f, fieldnames=results[0].keys())
        cw.writeheader()
        cw.writerows(results)
    print("Fallback uses a kinematic hand proxy, NOT the upstream humanoid.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mode", choices=("original", "adaptive", "fixed"), default="adaptive"
    )
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--output", default="outputs")
    args = ap.parse_args()
    if args.episodes < 1 or args.steps < 1:
        ap.error("episodes and steps must be positive")
    run(args)
