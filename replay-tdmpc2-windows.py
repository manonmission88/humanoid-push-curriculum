"""Record one Windows HumanoidBench rollout from a local TD-MPC2 checkpoint."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "humanoid-bench" / "upstream-windows"
TRAINER = UPSTREAM / "tdmpc2"
os.environ["MUJOCO_GL"] = "glfw"
sys.path[:0] = [str(TRAINER), str(UPSTREAM)]

from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from tdmpc2.common.parser import parse_cfg
from tdmpc2.common.seed import set_seed
from tdmpc2.envs import make_env
from tdmpc2.tdmpc2 import TDMPC2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Local checkpoint from training")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/trained-replay/baseline.mp4")
    parser.add_argument("--seed", type=int, default=642)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}. Choose another --output.")
    output.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_dir = ROOT / ".venv/Lib/site-packages/imageio_ffmpeg/binaries"
    ffmpeg = next(ffmpeg_dir.glob("ffmpeg-*.exe"), None)
    if ffmpeg is None:
        parser.error("FFmpeg executable missing from the Windows demo environment.")

    with initialize_config_dir(config_dir=str(TRAINER / "tdmpc2"), version_base=None):
        cfg = compose(
            config_name="config",
            overrides=["hydra/launcher=basic", "task=humanoid_h1hand-push-v0"],
            return_hydra_config=True,
        )
        HydraConfig.instance().set_config(cfg)
        cfg = parse_cfg(cfg)
    reaching = UPSTREAM / "data/reach_one_hand"
    cfg.policy_type = "reach_single"
    cfg.policy_path = str(reaching / "torch_model.pt")
    cfg.mean_path = str(reaching / "mean.npy")
    cfg.var_path = str(reaching / "var.npy")
    set_seed(args.seed)

    env = make_env(cfg)
    temp_output = output.with_suffix(".partial.mp4")
    try:
        agent = TDMPC2(cfg)
        agent.load(str(checkpoint))
        obs, _ = env.reset()
        frame = env.unwrapped.render()
        height, width = frame.shape[:2]
        fps = round(1 / env.unwrapped.dt)
        command = [
            str(ffmpeg), "-loglevel", "error", "-y", "-f", "rawvideo",
            "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", str(fps), "-i", "-", "-c:v", "libx264",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
            str(temp_output),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            encoder.stdin.write(frame.tobytes())
            steps = 0
            while True:
                action = agent.act(obs, t0=steps == 0, eval_mode=True)
                obs, _, terminated, truncated, info = env.step(action)
                encoder.stdin.write(env.unwrapped.render().tobytes())
                steps += 1
                if terminated or truncated:
                    break
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("FFmpeg failed to encode the rollout.")
        temp_output.rename(output)
        print(f"Recorded {steps} steps. Success: {bool(info['success'])}. Video: {output}")
    finally:
        env.close()
        temp_output.unlink(missing_ok=True)


if __name__ == "__main__":
    main()