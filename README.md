
# Curriculum Learning for Humanoid Object Pushing

## Project Presentation

https://www.youtube.com/watch?v=ZIIUNF0yHLk

## Project Goal

Our original goal is to investigate whether a humanoid robot can learn to push a box toward a target more efficiently by practicing shorter, easier pushes before progressing to harder ones.

![Humanoid object-pushing goal concept](images/goal.jpeg)

*Conceptual illustration of the proposed humanoid object-pushing task.*

![MuJoCo object-and-goal scene](images/mujoco_object_goal.png)

**Implementation scope:** The original HumanoidBench H1Hand model is used for a separate MuJoCo simulation and controller demonstration. Our reinforcement learning (RL) experiments instead train a tabular Q-learning agent in a **simplified MuJoCo tabletop pushing environment**. The tabletop agent is not a policy trained on the H1Hand humanoid.

## Research Question

**Does learning to push nearby targets first, then advancing to more distant targets based on recent success, improve RL training compared with sampling targets from the full difficulty range from the beginning?**

The original proposal considered the H1Hand humanoid and hierarchical TD-MPC2. The implemented RL experiment tests the curriculum-learning question in a smaller physics-based pushing task.

## Project Features

- **Distance-Based Target Sampling:** Samples box-to-target distances at different difficulty levels.
- **Original Target Distribution:** Samples across the full valid target-distance range throughout training.
- **Fixed Curriculum:** Supports progression at predetermined milestones in the target-sampling implementation.
- **Adaptive Curriculum:** Adjusts target difficulty using recent training-episode success and a per-level episode budget.
- **HumanoidBench H1Hand Simulation:** Loads the original H1Hand model and runs MuJoCo physics.
- **Pretrained Reaching Controller:** Supports a frozen upstream one-hand reaching controller driven by scripted hand-position commands.
- **MuJoCo Tabletop Pushing Environment:** Simulates a two-axis actuated pusher, a freely moving box, physical contact, and a target.
- **Tabular Q-Learning:** Learns action values from rewards using discrete pusher actions and epsilon-greedy exploration.
- **Reproducible Evaluation:** Supports multiple random seeds, saved policies, evaluation logs, plots, and MP4 demonstrations.

## Reinforcement Learning Implementation

The RL training code is located in `learning/`, with the tabletop MuJoCo model at `learning/models/tabletop_push.xml`.

This environment is separate from the original H1Hand simulation.

### Environment and Agent

| Component | Implementation |
|---|---|
| **Environment** | MuJoCo tabletop with a two-axis pusher, movable box, and target |
| **Observation / State** | A discretized representation of the pusher, box, and target configuration; see `learning/environment.py` for the exact encoding |
| **Actions** | Four discrete pusher movements: left, right, forward, and backward |
| **Transitions** | MuJoCo advances the physical simulation; the box moves through contact rather than being teleported during steps |
| **Learning Algorithm** | Tabular Q-learning with epsilon-greedy exploration |
| **Goal Condition** | Box center within 0.09 m of the target |

The Q-learning agent updates its estimate of the value of taking action `a` in state `s`:

```text
Q(s, a) ← Q(s, a) + α [r + γ max_a' Q(s', a') − Q(s, a)]
```

Here:

- `α` is the learning rate.
- `γ` is the discount factor.
- `r` is the received reward.
- `s'` is the next observed state.

Terminal transitions do not bootstrap from future rewards.

The agent uses epsilon-greedy exploration during training and a greedy policy during evaluation.

### Reward Function

For each tabletop action, the primary reward is:

```text
reward = 20 × (previous_box_target_distance − current_box_target_distance)
         − 0.02
         + 5 × success_indicator
```

The reward encourages the agent to reduce the distance between the box and the target.

- Moving the box closer to the goal increases reward.
- Moving the box away reduces the progress reward.
- Each action incurs a small step penalty.
- Successfully reaching the goal provides an additional reward.

The optional pusher-to-box distance penalty is configurable and defaults to zero.

Distances are measured in meters.

**This reward is specific to our tabletop environment and is different from the original HumanoidBench reward.**

### Curriculum Learning Strategies

We use target distance as the task-difficulty measure.

The adaptive schedule uses the following target-distance bands on the 1.44 m square tabletop:

| Difficulty | Initial Box-to-Target Distance |
|---|---|
| Easy | 0.12–0.22 m |
| Medium | 0.18–0.42 m |
| Hard | 0.35–0.95 m |

#### Original Target Distribution

The original-distribution strategy samples valid targets across the full distance range, approximately 0.09–0.95 m, throughout training.

It does not progressively change the difficulty of target selection.

#### Fixed Curriculum

The fixed curriculum increases task difficulty at predefined training milestones.

This strategy is supported by the project's target-sampling utilities.

#### Adaptive Curriculum

The adaptive curriculum begins with shorter pushing distances and advances to more difficult targets based on the agent's performance.

Progression occurs when either:

1. The agent achieves at least **80% success over the most recent 100 completed training episodes**, after a full window is available.
2. The agent completes **400 episodes** at the current difficulty level.

After advancement, the sampler retains **15% easier targets**.

Only training-episode success is used to determine curriculum progression. Evaluation outcomes are not used to advance the curriculum.

The primary tabletop RL experiment compares:

- **Original-distribution Q-learning**
- **Adaptive-curriculum Q-learning**

Both approaches are evaluated using a common target distribution.

### Training and Evaluation

The training workflow begins with a fixed easy-target pilot to verify that the Q-learning agent improves before attempting the broader curriculum comparison.

The evaluation workflow uses saved policies without updating the Q-table.

Experimental artifacts are stored in:

```text
learning/results/
```

These include:

- Training and evaluation logs
- Saved Q-learning policies
- Experiment configurations
- Learning curves
- Comparison figures
- MuJoCo demonstration videos

Detailed experimental results, statistics, and discussion are presented in the **final project report**.

## Getting Started: H1Hand Simulation

These steps run the original humanoid simulation and controller demonstrations, not the tabletop Q-learning training.

### 1. Clone the Repository

```bash
git clone https://github.com/manonmission88/humanoid-push-curriculum.git
cd humanoid-push-curriculum
```

### 2. Set Up Python

Python 3.11 is recommended.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Download HumanoidBench Assets

The H1Hand demonstration needs upstream HumanoidBench assets and the reaching-controller checkpoint.

Clone the upstream repository alongside this project:

```bash
cd ..

git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/carlosferrazza/humanoid-bench.git

cd humanoid-bench

git sparse-checkout set humanoid_bench/assets data/reach_one_hand

cd ../humanoid-push-curriculum
```

If the upstream repository is already present, reuse it.

### 5. Verify and Run the Humanoid Simulation

```bash
bash run.sh check
bash run.sh demo-hold
```

- `check` verifies H1Hand model loading and physics stepping.
- `demo-hold` runs a simulation episode using held actuator commands.

### 6. Run the Frozen Reaching Controller

Install the additional controller dependencies:

```bash
python -m pip install -r requirements-controller.txt
```

Run the controller demonstration:

```bash
bash run.sh demo-reach
```

This uses an upstream pretrained one-hand reaching controller with scripted hand-position commands.

**It does not train a new reinforcement learning policy.**

### 7. Run Sampling, Tests, and Controller Comparison

```bash
bash run.sh sample
bash run.sh test
```

Compare the hold and reaching controllers:

```bash
bash run.sh compare --controller both --seed 42 --x 0.85 --y 0.10 --steps 170
```

The comparison supports:

- `hold`
- `reach`
- `both`

When `both` is selected, each controller is evaluated using the same seed and target.

Console output and `outputs/controller_comparison.csv` report:

- Initial target distance
- Final target distance
- Distance improvement
- Box displacement
- Success
- Episode steps

Simulation videos and other outputs are saved under `outputs/`.

## Getting Started: MuJoCo Q-Learning Experiment

From the repository root, activate a Python 3.11 environment and install the RL dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install -r learning/requirements.txt
```

Run the learning commands from the repository root:

```bash
# Run unit tests and physical-contact checks
bash learning/run.sh test

# Run a short smoke-test experiment
bash learning/run.sh smoke

# Run the fixed-task learning pilot and curriculum training
bash learning/run.sh train

# Evaluate saved Q-learning policies
bash learning/run.sh evaluate

# Generate evaluation plots
bash learning/run.sh plot

# Generate MuJoCo demonstration videos
bash learning/run.sh demo

# Run the complete supported workflow
bash learning/run.sh all
```

The `learning/results/` directory contains generated experiment files, policy checkpoints, figures, and videos.

The demonstration videos show the simplified MuJoCo tabletop pusher, not the original H1Hand humanoid.


## Resources

The following resources provide the simulation framework, reference implementations, and background research for this project.

| Resource | Description |
|---|---|
| [HumanoidBench Repository](https://github.com/carlosferrazza/humanoid-bench) | Original humanoid benchmark, robot assets, and pretrained controllers |
| [HumanoidBench Project Website](https://humanoid-bench.github.io/) | Research overview and benchmark information |
| [MuJoCo Documentation](https://mujoco.readthedocs.io/en/stable/) | Physics simulation and Python API |
| [TD-MPC2 Repository](https://github.com/nicklashansen/tdmpc2) | Reference implementation of the algorithm in the original proposal |
| [Python 3.11 Documentation](https://docs.python.org/3.11/) | Python reference and environment setup |

## Acknowledgments and References

This project builds upon the open-source **HumanoidBench** framework.

The H1Hand robot model, manipulation assets, and pretrained reaching controller come from the HumanoidBench authors.

**MuJoCo**, developed by Google DeepMind, provides the physics simulator.

Our project implements the separate tabletop pushing environment, Q-learning experiment, and curriculum sampling and evaluation workflow.

See [ATTRIBUTION.md](ATTRIBUTION.md) for details of reused software and external contributions.

Upstream components remain subject to their original licenses.

### References

1. C. Sferrazza et al., ["HumanoidBench: Simulated Humanoid Benchmark for Whole-Body Locomotion and Manipulation"](https://humanoid-bench.github.io/), *Robotics: Science and Systems (RSS)*, 2024.

2. N. Hansen, H. Su, and X. Wang, ["TD-MPC2: Scalable, Robust World Models for Continuous Control"](https://proceedings.iclr.cc/paper_files/paper/2024/hash/cf73d57b6dcda32b293df7c2d5341f49-Abstract-Conference.html), *International Conference on Learning Representations (ICLR)*, 2024.

3. C. Florensa, D. Held, X. Geng, and P. Abbeel, ["Automatic Goal Generation for Reinforcement Learning Agents"](https://proceedings.mlr.press/v80/florensa18a.html), *Proceedings of the 35th International Conference on Machine Learning (ICML)*, 2018.
