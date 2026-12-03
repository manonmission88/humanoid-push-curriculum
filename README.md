# Curriculum Learning for Humanoid Object Pushing

## Research Question

Does starting with shorter pushes and gradually increasing target difficulty based on recent success help a humanoid robot learn object pushing more efficiently?

## Project Features

- **Distance-Based Target Sampling:** Generates pushing targets based on the initial box-to-target distance, supporting easy, medium, and hard difficulty levels.
- **Fixed Curriculum:** Increases target difficulty at predefined training milestones.
- **Adaptive Curriculum:** Adjusts target difficulty based on recent episode success, using a configurable success threshold and episode budget.
- **Humanoid Simulation:** Uses the original HumanoidBench H1Hand robot model with MuJoCo physics.
- **Pretrained Reaching Controller:** Supports a frozen one-hand reaching controller with scripted hand-position commands.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/humanoid-push-curriculum.git
cd humanoid-push-curriculum
```

### 2. Set Up the Python Environment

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

The original HumanoidBench assets are required to run the humanoid simulation. Clone the upstream repository alongside this project.

```bash
cd ..

git clone --depth 1 --filter=blob:none --sparse \
https://github.com/carlosferrazza/humanoid-bench.git

cd humanoid-bench

git sparse-checkout set humanoid_bench/assets data/reach_one_hand

cd ../humanoid-push-curriculum
```

If the repository has already been downloaded, reuse the existing folder.

### 5. Verify the Simulation

```bash
bash run.sh check
```

This loads the original H1Hand MuJoCo model and verifies that the physics simulation runs.

### 6. Run the Humanoid Simulation

```bash
bash run.sh demo-hold
```

This runs the H1Hand simulation using held actuator commands.

### 7. Run the Pretrained Reaching Controller

Install the additional dependencies:

```bash
python -m pip install -r requirements-controller.txt
```

Run the controller demonstration:

```bash
bash run.sh demo-reach
```

This uses the pretrained reaching controller with scripted hand-position commands.

### 8. Run the Target-Sampling Experiment

```bash
bash run.sh sample
```

### 9. Run Unit Tests

```bash
bash run.sh test
```

### 10. Compare the Controllers

```bash
bash run.sh compare --controller both --seed 42 --x 0.85 --y 0.10 --steps 170
```

Choose `hold`, `reach`, or `both` with `--controller`; `both` resets each run from
the same seed and target. The terminal and `outputs/controller_comparison.csv`
report initial/final target distance, distance improvement, box displacement,
success, and steps. The reach option uses the existing frozen pretrained reach
controller with scripted hand-position commands; this comparison does not train
a TD-MPC2 policy or measure reinforcement-learning efficiency.

Generated simulation videos and experiment files are saved in the `outputs/` directory.

## Resources

The following resources provide the simulation framework, reference implementations, and background research for this project.

| Resource | Description |
|---|---|
| [HumanoidBench Repository](https://github.com/carlosferrazza/humanoid-bench) | Original humanoid manipulation benchmark, robot models, and pretrained controllers |
| [HumanoidBench Project Website](https://humanoid-bench.github.io/) | Benchmark documentation and research overview |
| [MuJoCo Documentation](https://mujoco.readthedocs.io/en/stable/) | Physics simulation, model configuration, and Python API |
| [TD-MPC2 Repository](https://github.com/nicklashansen/tdmpc2) | Reference implementation of the model-based RL algorithm proposed for the original project |
| [Python Documentation](https://docs.python.org/3.11/) | Python 3.11 reference and environment setup |

## Acknowledgments and References

This project builds upon the open-source HumanoidBench framework. The H1Hand robot model, manipulation environment assets, and pretrained reaching controller are provided by the HumanoidBench authors.

MuJoCo, developed by Google DeepMind, is used for physics simulation. The curriculum sampling and scheduling components are maintained separately as part of this project.

All reused software, models, and external contributions are acknowledged in [ATTRIBUTION.md](ATTRIBUTION.md). The upstream repositories retain their respective licensing and attribution requirements.

### References

[1] C. Sferrazza, D.-M. Huang, X. Lin, Y. Lee, and P. Abbeel, "[HumanoidBench: Simulated Humanoid Benchmark for Whole-Body Locomotion and Manipulation](https://doi.org/10.15607/RSS.2024.XX.061)," *Proceedings of Robotics: Science and Systems (RSS)*, 2024.

[2] N. Hansen, H. Su, and X. Wang, "[TD-MPC2: Scalable, Robust World Models for Continuous Control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/cf73d57b6dcda32b293df7c2d5341f49-Abstract-Conference.html)," *International Conference on Learning Representations (ICLR)*, 2024.

[3] C. Florensa, D. Held, X. Geng, and P. Abbeel, "[Automatic Goal Generation for Reinforcement Learning Agents](https://proceedings.mlr.press/v80/florensa18a.html)," *Proceedings of the 35th International Conference on Machine Learning (ICML)*, 2018.
