"""MuJoCo tabletop pushing task used by the tabular Q-learning experiments.

Coordinates are meters in the table plane. One RL action commands the pusher
target by 4 cm and advances MuJoCo for 12 internal steps (0.12 s at 100 Hz).
The compact state is (pusher-box x/y bins, box-target x/y bins, box velocity
x/y bins); it intentionally omits the rest of MuJoCo's physical state.
"""

from pathlib import Path

import mujoco
import numpy as np

MODEL_PATH = Path(__file__).parent / "models" / "tabletop_push.xml"


class PushingEnvironment:
    # left, right, forward(+y), backward(-y)
    ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, 1), 3: (0, -1)}
    WORKSPACE = 0.72
    workspace = WORKSPACE
    BOX_HALF_SIZE = 0.07
    SUCCESS_RADIUS = 0.09
    ACTION_DELTA = 0.04
    CONTROL_STEPS = 12
    CONTROL_INTERVAL = 0.12

    def __init__(
        self,
        max_steps=100,
        success_radius=SUCCESS_RADIUS,
        seed=None,
        progress_weight=20.0,
        step_penalty=0.02,
        hand_box_penalty=0.0,
        success_bonus=5.0,
    ):
        if max_steps < 1 or success_radius <= 0:
            raise ValueError("max_steps and success_radius must be positive")
        self.max_steps = int(max_steps)
        self.success_radius = float(success_radius)
        self.progress_weight = float(progress_weight)
        self.step_penalty = float(step_penalty)
        self.hand_box_penalty = float(hand_box_penalty)
        self.success_bonus = float(success_bonus)
        self.rng = np.random.default_rng(seed)
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.box_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box")
        self.pusher_body = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "pusher"
        )
        self.target_site = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "target"
        )
        self.x_joint = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "pusher_x"
        )
        self.y_joint = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "pusher_y"
        )
        self.x_qpos, self.y_qpos = self.model.jnt_qposadr[[self.x_joint, self.y_joint]]
        self.x_dof, self.y_dof = self.model.jnt_dofadr[[self.x_joint, self.y_joint]]
        self.steps = 0
        self._initial_box = np.zeros(2)
        self._target = np.zeros(2)
        self._prev_distance = 0.0

    def reset(self, seed=None, target=None, box=None, hand=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        xy = (
            lambda v, label: np.asarray(v, dtype=float).reshape(2)
            if v is not None
            else None
        )
        b = xy(box, "box")
        t = xy(target, "target")
        h = xy(hand, "hand")
        b = b if b is not None else self.rng.uniform(-0.28, 0.28, 2)
        if t is None:
            t = self._sample_target(b)
        if h is None:
            # Start to one side, behind the box relative to a sampled target.
            direction = t - b
            direction /= max(np.linalg.norm(direction), 1e-9)
            h = b - direction * 0.22
        for label, p in (("box", b), ("target", t), ("hand", h)):
            if p.shape != (2,) or np.any(np.abs(p) > self.WORKSPACE - 0.12):
                raise ValueError(
                    f"{label} must be a 2-D point inside the usable workspace"
                )
        if np.linalg.norm(t - b) <= self.success_radius:
            raise ValueError("target cannot be inside success radius at reset")
        self.data.qpos[self.x_qpos] = h[0]
        self.data.qpos[self.y_qpos] = h[1]
        box_joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "box_free")
        adr = self.model.jnt_qposadr[box_joint]
        self.data.qpos[adr : adr + 3] = (b[0], b[1], 0.15)
        self.data.qpos[adr + 3 : adr + 7] = (1, 0, 0, 0)
        self.data.mocap_pos[0] = (t[0], t[1], 0.012)
        mujoco.mj_forward(self.model, self.data)
        self._initial_box, self._target = b.copy(), t.copy()
        self.steps = 0
        self._prev_distance = self.distance()
        return self.state()

    def _sample_target(self, box):
        for _ in range(10000):
            p = self.rng.uniform(-self.WORKSPACE + 0.12, self.WORKSPACE - 0.12, 2)
            if self.success_radius < np.linalg.norm(p - box) <= 0.95:
                return p
        raise RuntimeError("could not sample a reachable target")

    @property
    def hand(self):
        return self.data.xpos[self.pusher_body, :2].copy()

    @property
    def box(self):
        return self.data.xpos[self.box_body, :2].copy()

    @property
    def box_velocity(self):
        v = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.box_body, v, 0
        )
        return v[3:5].copy()

    @property
    def target(self):
        return self.data.mocap_pos[0, :2].copy()

    def distance(self):
        return float(np.linalg.norm(self.target - self.box))

    @staticmethod
    def _bin(v, width, limit):
        return tuple(np.clip(np.rint(np.asarray(v) / width), -limit, limit).astype(int))

    def state(self):
        return (
            *self._bin(self.hand - self.box, 0.04, 8),
            *self._bin(self.target - self.box, 0.06, 16),
            *self._bin(self.box_velocity, 0.04, 4),
        )

    def step(self, action):
        if action not in self.ACTIONS:
            raise ValueError("action must be 0, 1, 2, or 3")
        delta = np.asarray(self.ACTIONS[action], dtype=float) * self.ACTION_DELTA
        desired = np.clip(self.hand + delta, -self.WORKSPACE, self.WORKSPACE)
        self.data.ctrl[0], self.data.ctrl[1] = desired
        for _ in range(self.CONTROL_STEPS):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        distance = self.distance()
        success = distance <= self.success_radius
        progress = self._prev_distance - distance
        penalty = self.hand_box_penalty * float(np.linalg.norm(self.hand - self.box))
        reward = self.progress_weight * progress - self.step_penalty - penalty
        if success:
            reward += self.success_bonus
        self._prev_distance = distance
        terminated = bool(success)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        contacts = sum(
            1
            for i in range(self.data.ncon)
            if {
                self.model.geom_bodyid[self.data.contact[i].geom1],
                self.model.geom_bodyid[self.data.contact[i].geom2],
            }
            == {self.box_body, self.pusher_body}
        )
        return (
            self.state(),
            float(reward),
            terminated,
            truncated,
            {
                "success": success,
                "final_target_error": distance,
                "distance": distance,
                "box_position": self.box,
                "box_velocity": self.box_velocity,
                "hand_position": self.hand,
                "target_position": self.target,
                "box_displacement": float(np.linalg.norm(self.box - self._initial_box)),
                "contact": contacts > 0,
                "contact_count": contacts,
                "control_interval": self.CONTROL_INTERVAL,
                "simulation_steps": self.CONTROL_STEPS,
            },
        )
