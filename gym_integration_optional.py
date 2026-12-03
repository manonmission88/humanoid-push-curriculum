"""Optional adapter to the *full*, installed HumanoidBench Gymnasium environment.

Not used by the lightweight native MuJoCo demo. Requires gymnasium and the
original `humanoid_bench` Python package with its normal dependencies.

This is the code path to use if you later run TD-MPC2 and want a curriculum
inside h1hand-push-v0, rather than only a scripted demonstration.
"""

import numpy as np

from curriculum import AdaptiveScheduler, DistanceTargetSampler, FixedScheduler


def make_environment(
    mode="adaptive", seed=0, checkpoint_dir="data/reach_one_hand", training=True
):
    from pathlib import Path

    import gymnasium as gym
    import humanoid_bench  # noqa: F401 — registers environment IDs

    chk = Path(checkpoint_dir)
    env = gym.make(
        "h1hand-push-v0",
        policy_path=str(chk / "torch_model.pt"),
        mean_path=str(chk / "mean.npy"),
        var_path=str(chk / "var.npy"),
        policy_type="reach_single",
        render_mode=None,  # avoid creating a renderer unless needed
    )
    sampler = DistanceTargetSampler(mode, seed=seed)
    evaluation_sampler = DistanceTargetSampler("original", seed=seed + 100000)
    scheduler = (
        AdaptiveScheduler()
        if mode == "adaptive"
        else FixedScheduler()
        if mode == "fixed"
        else None
    )

    class CurriculumWrapper(gym.Wrapper):
        """Changes the goal only at reset, not the physics or reward."""

        def __init__(self, original):
            super().__init__(original)
            self.training = training
            self.scheduler = scheduler
            self.last_sample_level = 0
            self.total_episodes = 0

        def reset(self, **kwargs):
            obs, info = self.env.reset(**kwargs)
            task = self.env.unwrapped.task.unwrapped
            # Push originally stores object's position at end of qpos.
            box = np.asarray(
                self.env.unwrapped.data.joint("free_object").qpos[:3]
            ).copy()
            level = self.scheduler.level if (self.scheduler and self.training) else 0
            new_goal = (sampler if self.training else evaluation_sampler).sample(
                box, level
            )
            task.goal[:] = new_goal
            self.last_sample_level = level
            # The original observation includes the goal. Recompute it after
            # swapping target; otherwise the returned obs contains old goal.
            obs = self.env.unwrapped.task.get_obs()
            info = dict(info)
            info["curriculum_level"] = level
            info["initial_target_distance"] = float(np.linalg.norm(box - new_goal))
            return obs, info

        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            if terminated or truncated:
                self.total_episodes += 1
                # Test/evaluation episodes must not affect stage advancement.
                if self.training and self.scheduler is not None:
                    self.scheduler.record_training_episode(
                        bool(info.get("success", False))
                    )
            return obs, reward, terminated, truncated, info

    return CurriculumWrapper(env)
