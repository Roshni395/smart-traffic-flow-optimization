"""Train the DQN signal controller across all four traffic scenarios."""
from __future__ import annotations

import argparse
import time

import pandas as pd

from . import config as C
from .dqn import DQNAgent
from .env import TrafficEnv

TRAIN_SEED_BASE = 1000  # evaluation uses seeds 0-4, so train/test traffic never overlap


def train(episodes: int = 60, eps_start: float = 1.0, eps_end: float = 0.05,
          eps_decay_frac: float = 0.7, seed: int = 0, log_every: int = 1) -> pd.DataFrame:
    agent = DQNAgent(seed=seed)
    env = TrafficEnv()
    scenarios = list(C.SCENARIOS)
    rows = []
    t0 = time.time()
    for ep in range(episodes):
        frac = min(ep / max(episodes * eps_decay_frac, 1), 1.0)
        eps = eps_start + (eps_end - eps_start) * frac
        scenario = scenarios[ep % len(scenarios)]
        obs = env.reset(scenario=scenario, seed=TRAIN_SEED_BASE + ep)
        done, ep_reward, losses = False, 0.0, []
        while not done:
            action = agent.select_action(obs, eps)
            nxt, reward, done, _ = env.step(action)
            agent.buffer.push(obs, action, reward, nxt, done)
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)
            obs, ep_reward = nxt, ep_reward + reward
        m = env.metrics.summary()
        env.close()
        rows.append({
            "episode": ep + 1, "scenario": scenario, "epsilon": round(eps, 3),
            "total_reward": ep_reward,
            "mean_loss": sum(losses) / len(losses) if losses else float("nan"),
            "avg_wait_time_s": m["avg_wait_time_s"], "avg_queue_length": m["avg_queue_length"],
            "throughput": m["throughput"],
        })
        if (ep + 1) % log_every == 0:
            print(f"ep {ep + 1:3d}/{episodes} {scenario:8s} eps={eps:.2f} "
                  f"reward={ep_reward:8.1f} wait={m['avg_wait_time_s']:.1f}s "
                  f"queue={m['avg_queue_length']:.1f} [{time.time() - t0:.0f}s]", flush=True)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS_DIR / "training_log.csv", index=False)
    agent.save(C.MODEL_PATH, extra={"episodes": episodes, "seed": seed})
    print(f"saved model -> {C.MODEL_PATH}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train(episodes=args.episodes, seed=args.seed)


if __name__ == "__main__":
    main()
