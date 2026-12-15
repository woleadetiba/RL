"""
Step 4: visualise what the Q-learning agent learned.

Run q_learning.py first (it saves data/q_table.npy and data/q_training_log.npz).
Writes three PNGs to figures/:
  1_learning_curve.png    test-day lost customers as training goes on, vs the baselines
  2_policy_comparison.png lost customers and truck moves for every policy
  3_what_it_does.png      when and where the agent moves bikes, next to the demand it never saw
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

from bike_env import BikeRebalanceEnv, evaluate, do_nothing, random_policy, demand_aware_heuristic
from q_learning import greedy_policy

OUT = "./figures"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ZONE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # categorical slots 1-6
ACCENT, MUTED = "#257de0", "#b3b3b3"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2, "axes.edgecolor": GRID,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 120, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def title(ax, main, sub):
    ax.set_title(main, loc="left", fontsize=12, fontweight="bold", pad=22)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=TEXT2, va="bottom")


def learning_curve(log, baselines, fname="1_learning_curve.png", label="Q-learning",
                   sub="Greedy policy scored every 2,000 episodes on 52 weekdays it never trained on"):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(log["episode"], log["eval_lost_pct"], color=ACCENT, lw=2)
    ax.plot(log["episode"][-1], log["eval_lost_pct"][-1], "o", color=ACCENT, ms=6)
    ax.annotate(label, (log["episode"][-1], log["eval_lost_pct"][-1]),
                xytext=(6, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)
    for name, val in baselines.items():
        ax.axhline(val, color=TEXT2, lw=1, ls=(0, (4, 3)))
        ax.text(log["episode"][-1] * 0.2, val - 0.12, name, color=TEXT2, fontsize=9, va="top")
    # mark where exploration (epsilon) bottoms out
    end_explore = log["episode"][np.argmax(log["epsilon"] <= log["epsilon"].min() + 1e-9)]
    ax.axvspan(0, end_explore, color="#f5f5f5", zorder=0)
    ax.text(end_explore / 2, 0.97, "exploring (ε falling from 1.0 to 0.02)",
            ha="center", va="top", fontsize=8, color=TEXT2, transform=ax.get_xaxis_transform())
    ax.set_xlim(0, log["episode"][-1] * 1.13)
    ax.set_ylim(0, max(log["eval_lost_pct"].max(), *baselines.values()) * 1.15)
    ax.set_xlabel("training episodes (simulated days)")
    ax.set_ylabel("customers lost on test days (%)")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x/1000:.0f}k")
    title(ax, "The agent learns to lose fewer customers", sub)
    fig.savefig(f"{OUT}/{fname}")
    plt.close(fig)


def policy_comparison(results, fname="2_policy_comparison.png",
                      headline="Q-learning loses the fewest customers"):
    names = list(results)
    y = np.arange(len(names))[::-1]
    colors = [ACCENT if n.startswith(("Q-learning", "DQN")) else MUTED for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, key, label, fmt in [(axes[0], "lost_pct", "customers lost (%)", "{:.1f}%"),
                                (axes[1], "moved", "bikes moved by truck per day", "{:.1f}")]:
        vals = [results[n][key] for n in names]
        ax.barh(y, vals, color=colors, height=0.6)
        for yi, v in zip(y, vals):
            ax.text(v, yi, " " + fmt.format(v), va="center", fontsize=9, color=TEXT)
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.2)
    axes[0].set_yticks(y, names)
    axes[0].tick_params(axis="y", length=0)
    title(axes[0], headline,
          "Test weekdays, 3 runs each, same customers for every policy")
    fig.savefig(f"{OUT}/{fname}")
    plt.close(fig)


def what_it_does(env, pol, fname="3_what_it_does.png", runs=3):
    """Average net bikes the truck delivers to each zone at each hour on test days."""
    net = np.zeros((env.n_zones, 24))
    n = 0
    for d in env.day_ids:
        for r in range(runs):
            s = env.reset(day=d, seed=int(d) * 100 + r)
            done = False
            while not done:
                a = pol(env, s)
                h = s[0]
                s, _, done, info = env.step(a)
                if env.actions[a] is not None:
                    i, j = env.actions[a]
                    net[i, h] -= info["moved"]
                    net[j, h] += info["moved"]
            n += 1
    net /= n
    demand = env.demand[env.day_ids].mean(0).T          # (zones, 24)

    fig, (top, bot) = plt.subplots(2, 1, figsize=(9, 6 + 0.3 * (env.n_zones - 3)), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1], "hspace": 0.45})
    hours = np.arange(24)
    # place end labels in order of the line ends, at least 0.4 apart so they never collide
    ends = demand[:, 23]
    label_y = {}
    last = -np.inf
    for z in np.argsort(ends):
        last = max(ends[z], last + 0.4)
        label_y[z] = last
    for z in range(env.n_zones):
        top.plot(hours, demand[z], color=ZONE_COLORS[z], lw=2, label=env.zone_names[z])
        if env.n_zones <= 3:   # few lines: name them at their ends; more: use a legend
            top.text(23.4, label_y[z], env.zone_names[z], color=TEXT, fontsize=9, va="center")
    if env.n_zones > 3:
        top.legend(loc="upper left", frameon=False, fontsize=9, ncol=2, labelcolor=TEXT)
    top.set_ylabel("rentals wanted per hour")
    top.set_xlim(-0.5, 25)
    title(top, "Demand the agent never sees...", "Average customers per zone and hour, test weekdays")

    lim = np.abs(net).max()
    im = bot.imshow(net, aspect="auto", cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim),
                    extent=(-0.5, 23.5, env.n_zones - 0.5, -0.5))
    bot.set_yticks(range(env.n_zones), env.zone_names)
    bot.tick_params(axis="y", length=0)
    bot.grid(False)
    for z in range(env.n_zones):
        for h in hours:
            if abs(net[z, h]) >= 0.25:
                bot.text(h, z, f"{net[z, h]:+.1f}", ha="center", va="center", fontsize=7,
                         color="white" if abs(net[z, h]) > lim * 0.6 else TEXT)
    bot.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    bot.set_xlabel("hour of day")
    cb = fig.colorbar(im, ax=bot, orientation="horizontal", fraction=0.06, pad=0.28, aspect=40)
    cb.set_label("net bikes delivered by truck (blue = bikes in, red = bikes out)", color=TEXT2)
    cb.outline.set_visible(False)
    title(bot, "...and the moves it learned to make anyway",
          "Average net bikes the truck delivers to each zone at each hour")
    fig.savefig(f"{OUT}/{fname}")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    Q = np.load("./data/q_table.npy")
    log = dict(np.load("./data/q_training_log.npz"))
    env = BikeRebalanceEnv(days="test", seed=1)

    results = {}
    for name, pol in [("Q-learning", greedy_policy(Q)),
                      ("Rule given demand forecast", demand_aware_heuristic),
                      ("Do nothing", do_nothing), ("Random", random_policy)]:
        results[name] = evaluate(env, pol)
        print(f"{name:28s} lost {results[name]['lost_pct']:4.1f}% | moved {results[name]['moved']:4.1f}")

    learning_curve(log, {"do nothing": results["Do nothing"]["lost_pct"],
                         "rule given demand forecast": results["Rule given demand forecast"]["lost_pct"]})
    policy_comparison(results)
    what_it_does(env, greedy_policy(Q))
    print(f"Saved figures to {OUT}/")


if __name__ == "__main__":
    main()
