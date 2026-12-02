"""Deep Q-Network agent: Q-network, target network, replay buffer, epsilon-greedy."""
from __future__ import annotations

import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import N_ACTIONS, STATE_DIM


class QNetwork(nn.Module):
    def __init__(self, state_dim: int = STATE_DIM, n_actions: int = N_ACTIONS, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000):
        self.buf: deque = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done) -> None:
        self.buf.append((s, a, r, s2, float(done)))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (
            torch.as_tensor(np.stack(s), dtype=torch.float32),
            torch.as_tensor(a, dtype=torch.int64),
            torch.as_tensor(r, dtype=torch.float32),
            torch.as_tensor(np.stack(s2), dtype=torch.float32),
            torch.as_tensor(d, dtype=torch.float32),
        )

    def __len__(self) -> int:
        return len(self.buf)


class DQNAgent:
    def __init__(self, state_dim: int = STATE_DIM, n_actions: int = N_ACTIONS,
                 lr: float = 1e-3, gamma: float = 0.95, batch_size: int = 64,
                 buffer_size: int = 50_000, target_sync: int = 200, seed: int = 0):
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync = target_sync
        self.q = QNetwork(state_dim, n_actions)
        self.target = QNetwork(state_dim, n_actions)
        self.target.load_state_dict(self.q.state_dict())
        self.target.eval()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        self.learn_steps = 0

    # ----------------------------------------------------------------- acting
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()

    def select_action(self, obs: np.ndarray, epsilon: float) -> int:
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        return int(np.argmax(self.q_values(obs)))

    # --------------------------------------------------------------- learning
    def learn(self) -> float | None:
        if len(self.buffer) < self.batch_size:
            return None
        s, a, r, s2, d = self.buffer.sample(self.batch_size)
        q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            # Bellman target: r + gamma * max_a' Q_target(s', a') * (1 - done)
            target = r + self.gamma * self.target(s2).max(1).values * (1.0 - d)
        loss = F.smooth_l1_loss(q_sa, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 5.0)
        self.opt.step()
        self.learn_steps += 1
        if self.learn_steps % self.target_sync == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss.item())

    # ------------------------------------------------------------ persistence
    def save(self, path: Path, extra: dict | None = None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"q": self.q.state_dict(), "extra": extra or {}}, path)

    @classmethod
    def load(cls, path: Path) -> "DQNAgent":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls()
        agent.q.load_state_dict(ckpt["q"])
        agent.target.load_state_dict(ckpt["q"])
        agent.q.eval()
        return agent
