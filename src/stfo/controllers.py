"""Signal controllers: a fixed-time baseline and a wrapper for a trained DQN."""
from __future__ import annotations

import numpy as np

from . import config as C
from .env import NS, EW, TrafficEnv


class FixedTimeController:
    """Classic cycle: NS green, then EW green, each for ``green_seconds``."""

    name = "Fixed-time"

    def __init__(self, green_seconds: int = C.FIXED_GREEN):
        self.green_seconds = green_seconds

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray, env: TrafficEnv) -> int:
        if env.green_timer >= self.green_seconds:
            return EW if env.green == NS else NS
        return env.green

    def q_values(self, obs: np.ndarray):
        return None


class DQNController:
    """Greedy policy from a trained Q-network (epsilon = 0)."""

    name = "DQN"

    def __init__(self, agent):
        self.agent = agent

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray, env: TrafficEnv) -> int:
        return self.agent.select_action(obs, epsilon=0.0)

    def q_values(self, obs: np.ndarray):
        return self.agent.q_values(obs)
