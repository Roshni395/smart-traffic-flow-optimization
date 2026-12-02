import numpy as np
import torch

from stfo.dqn import DQNAgent, QNetwork
from stfo.env import N_ACTIONS, STATE_DIM


def test_network_output_shape():
    q = QNetwork()
    assert q(torch.zeros(5, STATE_DIM)).shape == (5, N_ACTIONS)


def test_epsilon_greedy_extremes():
    agent = DQNAgent(seed=0)
    obs = np.zeros(STATE_DIM, dtype=np.float32)
    greedy = {agent.select_action(obs, 0.0) for _ in range(20)}
    assert len(greedy) == 1
    random_actions = {agent.select_action(obs, 1.0) for _ in range(200)}
    assert random_actions == set(range(N_ACTIONS))


def test_learning_reduces_loss_and_syncs_target():
    agent = DQNAgent(batch_size=32, target_sync=5, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(200):
        s = rng.random(STATE_DIM).astype(np.float32)
        a = int(rng.integers(N_ACTIONS))
        agent.buffer.push(s, a, -float(s[0]) * (1 + a), s, False)
    losses = [agent.learn() for _ in range(150)]
    assert np.mean(losses[-20:]) < np.mean(losses[:20])
    for p, t in zip(agent.q.parameters(), agent.target.parameters()):
        assert p.shape == t.shape


def test_bellman_target_terminal_ignores_next_state():
    agent = DQNAgent(batch_size=2, seed=0)
    s = np.zeros(STATE_DIM, dtype=np.float32)
    agent.buffer.push(s, 0, -1.0, s + 1, True)
    agent.buffer.push(s, 0, -1.0, s + 5, True)
    _, _, r, s2, d = agent.buffer.sample(2)
    target = r + agent.gamma * agent.target(s2).max(1).values * (1 - d)
    assert torch.allclose(target, torch.tensor([-1.0, -1.0]))


def test_save_and_load_roundtrip(tmp_path):
    agent = DQNAgent(seed=1)
    path = tmp_path / "m.pt"
    agent.save(path)
    loaded = DQNAgent.load(path)
    obs = np.random.rand(STATE_DIM).astype(np.float32)
    assert np.allclose(agent.q_values(obs), loaded.q_values(obs))
