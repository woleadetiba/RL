"""Plot the DQN learning curve: win rate against each baseline as self-play goes on.

usage:  python plot_training.py      -> figures/training.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = np.load("models/dqn_training_log.npz")
os.makedirs("figures", exist_ok=True)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
for name, color in [("random", "#9aa5b1"), ("greedy", "#e08a3c"), ("minimax2", "#3b6fb6")]:
    ax1.plot(log["game"], log[f"win_vs_{name}"] * 100, color=color, lw=2, label=f"vs {name}")
ax1.axhline(50, color="#bbb", lw=1, ls="--")
ax1.set(title="DQN win rate (100 games per point)", xlabel="self-play games", ylabel="win %", ylim=(0, 100))
ax1.legend(frameon=False)

ax2.plot(log["game"], log["loss"], color="#555", lw=2)
ax2.set(title="TD loss (Huber)", xlabel="self-play games", yscale="log")
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/training.png", dpi=130)
print("saved figures/training.png")
