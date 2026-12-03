"""Sparse tabular Q-learning agent."""

import json
from pathlib import Path

import numpy as np


class QLearningAgent:
    def __init__(
        self,
        alpha=0.2,
        gamma=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.05,
        seed=0,
    ):
        if not (
            0 < alpha <= 1
            and 0 <= gamma <= 1
            and 0 <= epsilon <= 1
            and 0 < epsilon_decay <= 1
            and 0 <= epsilon_min <= 1
        ):
            raise ValueError("invalid Q-learning hyperparameters")
        self.alpha, self.gamma, self.epsilon, self.epsilon_decay, self.epsilon_min = (
            map(float, (alpha, gamma, epsilon, epsilon_decay, epsilon_min))
        )
        self.rng = np.random.default_rng(seed)
        self.q = {}

    def values(self, state):
        return self.q.setdefault(tuple(state), np.zeros(4, dtype=float))

    def act(self, state, explore=True):
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(4))
        # Greedy evaluation of an unseen state must not even add an empty row.
        row = self.q.get(tuple(state), np.zeros(4, dtype=float))
        choices = np.flatnonzero(row == np.max(row))
        return int(self.rng.choice(choices))

    def update(self, state, action, reward, next_state, terminal=False):
        row = self.values(state)
        target = float(reward)
        if not terminal:
            target += self.gamma * float(np.max(self.values(next_state)))
        row[action] += self.alpha * (target - row[action])
        return float(row[action])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state_dim = len(next(iter(self.q))) if self.q else 8
        np.savez_compressed(
            path,
            states=np.array(list(self.q), dtype=np.int32).reshape(-1, state_dim),
            values=np.array(list(self.q.values()), dtype=float),
            params=np.array(
                [
                    self.alpha,
                    self.gamma,
                    self.epsilon,
                    self.epsilon_decay,
                    self.epsilon_min,
                ]
            ),
        )

    @classmethod
    def load(cls, path, seed=0):
        data = np.load(path)
        a = cls(*data["params"], seed=seed)
        a.q = {
            tuple(int(x) for x in s): v.copy()
            for s, v in zip(data["states"], data["values"])
        }
        return a
