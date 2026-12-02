"""Evaluate controllers under identical traffic (same scenario + same seeds)."""
from __future__ import annotations

import argparse

import pandas as pd

from . import config as C
from .controllers import DQNController, FixedTimeController
from .dqn import DQNAgent
from .env import TrafficEnv


def run_episode(env: TrafficEnv, controller, scenario: str, seed: int) -> dict:
    obs = env.reset(scenario=scenario, seed=seed)
    controller.reset()
    done = False
    total_reward = 0.0
    while not done:
        action = controller.act(obs, env)
        obs, reward, done, _ = env.step(action)
        total_reward += reward
    res = env.metrics.summary()
    res["total_reward"] = total_reward
    res["phase_switches"] = env.n_switches
    env.close()
    return res


def compare(seeds=(0, 1, 2, 3, 4), scenarios=None, model_path=C.MODEL_PATH) -> pd.DataFrame:
    scenarios = scenarios or list(C.SCENARIOS)
    agent = DQNAgent.load(model_path)
    controllers = [FixedTimeController(), DQNController(agent)]
    env = TrafficEnv()
    rows = []
    for sc in scenarios:
        for seed in seeds:
            for ctrl in controllers:
                m = run_episode(env, ctrl, sc, seed)
                rows.append({"scenario": sc, "seed": seed, "controller": ctrl.name, **m})
                print(f"{sc:8s} seed={seed} {ctrl.name:10s} wait={m['avg_wait_time_s']:.1f}s "
                      f"queue={m['avg_queue_length']:.1f} thr={m['throughput']:.0f} "
                      f"tt={m['avg_travel_time_s']:.1f}s", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    C.RESULTS_DIR.mkdir(exist_ok=True)
    df = compare(seeds=tuple(range(args.seeds)))
    df.to_csv(C.RESULTS_DIR / "comparison_raw.csv", index=False)
    cols = ["avg_wait_time_s", "avg_queue_length", "throughput", "avg_travel_time_s"]
    summary = df.groupby(["scenario", "controller"])[cols].mean().round(2).reset_index()
    summary.to_csv(C.RESULTS_DIR / "comparison_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
