# Source and code attribution — important for CSCE 642

## External materials (NOT written by the student team)

- **HumanoidBench** — Carmelo Sferrazza, Dun-Ming Huang, Xingyu Lin, Youngwoon Lee, Pieter Abbeel (2024), *HumanoidBench: Simulated Humanoid Benchmark for Whole-Body Locomotion and Manipulation*, Robotics: Science and Systems (RSS). Source: https://github.com/carlosferrazza/humanoid-bench . This package loads the exact upstream `humanoid_bench/assets/envs/h1hand_pos_push.xml` robot/table/box model and its included assets from a separate git clone; these files are not bundled here.
- **Original task parameters** — the box-target X/Y workspace, reward terms, success radius, initial-state randomization, and simulation frame skip were derived from `humanoid_bench/envs/push.py`, `humanoid_bench/env.py`, and `humanoid_bench/tasks.py`. The target marker is local visualization, not part of upstream physics.
- **Original one-hand controller** — the pretrained `torch_model.pt` weights and `mean.npy`/`var.npy` normalization arrays remain in upstream `data/reach_one_hand/`. The adapter in `h1_push_simulation.py` follows `humanoid_bench/wrappers.py` (`SingleReachWrapper`) and `humanoid_bench/mjx/flax_to_torch.py` (`TorchModel`), but uses a locally defined PyTorch network with the same layers. This avoids installing Flax and JAX to load the frozen PyTorch checkpoint. The checkpoint is reused as-is and was not trained by this project.
- **MuJoCo** — DeepMind/Google DeepMind simulation package (`mujoco`). License and documentation: https://mujoco.readthedocs.io/ .

The upstream GitHub project is licensed under MIT, and its repository also includes license notices for other components. If you redistribute upstream assets or checkpoints directly, include and comply with the applicable notices in its LICENSE file. No original pretrained network was trained in this package.

## Project-owned components (authorship should reflect actual student contributions)

- `curriculum.py`: original sampler and curriculum scheduler for this project.
- `h1_push_simulation.py`: minimal adapter to initialize the upstream XML physics, load the pretrained checkpoint, run a scripted high-level hand-target demonstration, save reward/success logs, and optionally render MP4.
- `target_sampling_experiment.py` and `plot_target_sampling.py`: sample validation and basic goal-distribution analysis.
- `tests/test_curriculum.py`: unit tests for sampler and scheduler logic.

This code was generated with AI assistance. **Review, modify, run, and understand the code before submitting it as student work**, and follow your course's AI-use policy. You must describe all reused and AI-assisted material accurately.

## What is not included

- Full HumanoidBench Gymnasium wrapper and all task/robot Python modules.
- Trained high-level reinforcement learning model; no TD-MPC2 training.
- Any actual measured humanoid learning improvement.

Do not describe `target_sampling_experiment.py` as reinforcement learning or the scripted hand-target policy as a learned high-level TD-MPC2 agent.

- `fallback_simulation.py`: independently written simplified MuJoCo MJCF with a kinematic fingertip and box/table geometry/reward values inspired by upstream `assets/tasks/push.xml` and `envs/push.py`. This is intentionally labeled as **not** the HumanoidBench humanoid environment.

- `gym_integration_optional.py`: project-owned optional Gymnasium wrapper for changing target selection at `reset` and updating the scheduler at episode completion, based on HumanoidBench's public task attributes. Does not modify upstream files and has not been integration-tested here.
