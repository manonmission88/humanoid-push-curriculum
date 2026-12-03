"""Render real MuJoCo Q-learning episodes to a narrated-video-ready MP4."""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .agent import QLearningAgent
from .environment import PushingEnvironment

ACTION_NAMES = {0: "LEFT", 1: "RIGHT", 2: "FORWARD", 3: "BACKWARD"}
WIDTH, HEIGHT = 480, 480


def _font(size=18):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _decorate(
    frame, title, episode, step, action, initial, distance, outcome="RUNNING"
):
    image = Image.fromarray(frame).convert("RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 78), fill=(12, 18, 28))
    draw.text((16, 9), title, fill="white", font=_font(20))
    draw.text(
        (16, 43),
        f"Episode {episode}  |  Step {step}  |  Action: {action}  |  Outcome: {outcome}",
        fill=(230, 235, 245),
        font=_font(15),
    )
    draw.rectangle((0, HEIGHT - 34, WIDTH, HEIGHT), fill=(12, 18, 28))
    distance_label = "Current" if outcome == "RUNNING" else "Final"
    draw.text(
        (16, HEIGHT - 28),
        f"Initial target distance: {initial:.3f} m     {distance_label} target distance: {distance:.3f} m",
        fill="white",
        font=_font(15),
    )
    return np.asarray(image)


def render(
    agent=None,
    name="untrained_q_learning",
    seed=11,
    out="learning/results",
    fps=24,
    episodes=2,
    max_steps=60,
    output_path=None,
):
    """Record ``episodes`` independent executions; each action is held at its physical pace."""
    if fps not in (24, 30):
        raise ValueError("fps must be 24 or 30")
    if episodes < 1:
        raise ValueError("episodes must be positive")
    env = PushingEnvironment(max_steps=max_steps, seed=seed)
    renderer = mujoco.Renderer(env.model, height=HEIGHT, width=WIDTH)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = (0, 0, 0.03)
    camera.distance = 2.0
    camera.azimuth, camera.elevation = 90, -65
    frames = []
    # This fixed task matches the successful pilot's box-to-target geometry.
    target, box, hand = (0.16, 0), (0, 0), (-0.22, 0)
    initial_distance = float(np.linalg.norm(np.asarray(target) - np.asarray(box)))
    hold_count = max(1, round(fps * 0.6))
    # One observation per 0.12 s physical action, repeated to the requested FPS.
    frames_per_action = max(1, round(fps * env.CONTROL_INTERVAL))
    try:
        for ep in range(1, episodes + 1):
            state = env.reset(seed=seed + ep - 1, target=target, box=box, hand=hand)
            # Explicit episode slate separates independent physical rollouts.
            slate = Image.new("RGB", (WIDTH, HEIGHT), (12, 18, 28))
            draw = ImageDraw.Draw(slate)
            draw.text(
                (30, 190), name.replace("_", " ").upper(), fill="white", font=_font(30)
            )
            draw.text(
                (30, 245),
                f"Episode {ep} of {episodes}  |  fresh MuJoCo reset",
                fill=(220, 230, 240),
                font=_font(22),
            )
            draw.text(
                (30, 290),
                "Pusher: blue   Box: brown   Target: green",
                fill=(220, 230, 240),
                font=_font(18),
            )
            frames.extend([np.asarray(slate)] * round(fps * 1.0))
            done = False
            action_name = "—"
            info = {"distance": env.distance()}
            step = 0
            while not done:
                action = (
                    agent.act(state, explore=False)
                    if agent is not None
                    else int(env.rng.integers(4))
                )
                action_name = ACTION_NAMES[action]
                state, _, term, trunc, info = env.step(action)
                step += 1
                done = term or trunc
                outcome = "SUCCESS" if term else "TIME LIMIT" if trunc else "RUNNING"
                renderer.update_scene(env.data, camera=camera)
                frame = _decorate(
                    renderer.render().copy(),
                    name,
                    ep,
                    step,
                    action_name,
                    initial_distance,
                    info["distance"],
                    outcome,
                )
                frames.extend([frame] * frames_per_action)
            # End at the actual terminal/truncated physical state, with a short hold.
            frames.extend([frame] * hold_count)
    finally:
        renderer.close()
    path = Path(output_path) if output_path else Path(out) / f"demo_{name}.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=fps, macro_block_size=1)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=int, choices=(24, 30), default=24)
    parser.add_argument("--output", default="learning/results")
    parser.add_argument("--episodes", type=int, default=2, help="episodes per agent")
    args = parser.parse_args()
    out = Path(args.output)
    paths = [
        render(
            None,
            "untrained_q_learning",
            seed=11,
            out=out,
            fps=args.fps,
            episodes=args.episodes,
        )
    ]
    checkpoint = out / "original_11.npz"
    if checkpoint.exists():
        paths.append(
            render(
                QLearningAgent.load(checkpoint),
                "trained_q_learning",
                seed=11,
                out=out,
                fps=args.fps,
                episodes=args.episodes,
            )
        )
    else:
        raise FileNotFoundError(f"trained Q-table not found: {checkpoint}")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
