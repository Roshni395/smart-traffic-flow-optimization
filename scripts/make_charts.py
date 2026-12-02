"""Create PNG charts from the real CSV results in results/."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    log = pd.read_csv(R / "training_log.csv")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(log["episode"], log["total_reward"]); ax[0].set_title("Reward per episode")
    ax[1].plot(log["episode"], log["mean_loss"]); ax[1].set_title("Mean TD loss")
    ax[2].plot(log["episode"], log["epsilon"]); ax[2].set_title("Epsilon")
    for a in ax:
        a.set_xlabel("episode"); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(R / "training_curves.png", dpi=150); plt.close(fig)

    raw = pd.read_csv(R / "comparison_raw.csv")
    metrics = {"avg_wait_time_s": "Avg wait (s)", "avg_queue_length": "Avg queue (veh)",
               "throughput": "Throughput (veh)", "avg_travel_time_s": "Avg travel time (s)"}
    mean = raw.groupby(["scenario", "controller"])[list(metrics)].mean().reset_index()
    std = raw.groupby(["scenario", "controller"])[list(metrics)].std().reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    order = ["low", "medium", "high", "unequal"]
    for ax, (k, label) in zip(axes.ravel(), metrics.items()):
        for i, ctrl in enumerate(["Fixed-time", "DQN"]):
            m = mean[mean.controller == ctrl].set_index("scenario").loc[order, k]
            s = std[std.controller == ctrl].set_index("scenario").loc[order, k]
            ax.bar([x + i * 0.38 for x in range(4)], m, 0.38, yerr=s, label=ctrl, capsize=3)
        ax.set_xticks([x + 0.19 for x in range(4)]); ax.set_xticklabels(order)
        ax.set_title(label); ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(R / "comparison.png", dpi=150); plt.close(fig)
    print("charts written to", R)


if __name__ == "__main__":
    main()
