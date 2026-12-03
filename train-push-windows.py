"""Run the Windows TD-MPC2 trainer with the project's pushing curriculum."""
import sys
from pathlib import Path

import numpy as np
import torch

from tdmpc2 import train as upstream
from tdmpc2.envs.humanoid import HumanoidWrapper
from tdmpc2.envs.wrappers.tensor import TensorWrapper
from tdmpc2.trainer.online_trainer import OnlineTrainer

from gym_integration_optional import make_environment


class PushTrainer(OnlineTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mode = self.cfg.get("push_mode", "original")
        self.eval_env = upstream_make_env(self.cfg)
        if mode in ("fixed", "adaptive"):
            curriculum_env = self.curriculum_environment(mode)
            self.env.close()
            self.env = curriculum_env

    def curriculum_environment(self, mode):
        from curriculum import AdaptiveScheduler, FixedScheduler

        env = make_environment(
            mode=mode, seed=self.cfg.seed,
            checkpoint_dir=Path(self.cfg.policy_path).parent,
        )
        if mode == "fixed":
            milestones = tuple(self.cfg.get("fixed_milestones", [100, 200]))
            if len(milestones) != 2 or not 0 < milestones[0] < milestones[1]:
                raise ValueError("Fixed milestones must be two increasing positive episode counts.")
            env.scheduler = FixedScheduler(milestones)
        else:
            env.scheduler = AdaptiveScheduler(
                window=self.cfg.get("adaptive_window", 100),
                threshold=self.cfg.get("adaptive_threshold", 0.8),
                max_episodes_per_level=self.cfg.get("adaptive_budget", 400),
            )
        wrapped = HumanoidWrapper(env, self.cfg)
        wrapped.max_episode_steps = self.cfg.episode_length
        return LoggedTrainingEnv(wrapped, env)

    def eval(self):
        returns, successes = [], []
        numpy_state = np.random.get_state()
        cuda_devices = [self.agent.device.index or 0] if self.agent.device.type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=cuda_devices):
                for index in range(self.cfg.eval_episodes):
                    seed = 642 + index
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    raw_obs, _ = self.eval_env.env.reset(seed=seed)
                    obs = self.eval_env._obs_to_tensor(raw_obs)
                    task = self.eval_env.unwrapped.task.unwrapped
                    box = task._env.named.data.qpos["free_object"][:3]
                    print(f"Eval scenario {index}: box={box.tolist()} goal={task.goal.tolist()}")
                    total = 0.0
                    for step in range(self.cfg.episode_length):
                        action = self.agent.act(obs, t0=step == 0, eval_mode=True)
                        obs, reward, terminated, truncated, info = self.eval_env.step(action)
                        total += float(reward)
                        if terminated or truncated:
                            break
                    returns.append(total)
                    successes.append(info["success"])
        finally:
            np.random.set_state(numpy_state)
        self.last_eval_step = self._step
        return dict(episode_reward=np.mean(returns), episode_success=np.mean(successes))

    def train(self):
        finish = self.logger.finish

        def finish_with_evaluation(agent):
            if getattr(self, "last_eval_step", None) != self._step:
                metrics = self.eval()
                metrics.update(self.common_metrics())
                self.logger.log(metrics, "eval")
            finish(agent)

        self.logger.finish = finish_with_evaluation
        try:
            super().train()
        finally:
            self.logger.finish = finish
            self.eval_env.close()
            self.env.close()


class LoggedTrainingEnv(TensorWrapper):
    def __init__(self, env, curriculum_env):
        super().__init__(env)
        self.curriculum_env = curriculum_env
        self.last_level = None

    def reset(self, task_idx=None):
        obs, info = super().reset(task_idx)
        level = info["curriculum_level"]
        if level != self.last_level:
            print(f"Training difficulty level {level} after "
                  f"{self.curriculum_env.total_episodes} completed episodes "
                  f"(target distance {info['initial_target_distance']:.3f} m)")
            events = getattr(self.curriculum_env.scheduler, "events", ())
            if events:
                event = events[-1]
                print(f"Adaptive advancement: {event.reason}; "
                      f"previous level success rate {event.recent_success_rate:.1%}")
            self.last_level = level
        return obs, info


upstream_make_env = upstream.make_env

if __name__ == "__main__":
    upstream.OnlineTrainer = PushTrainer
    upstream.train()