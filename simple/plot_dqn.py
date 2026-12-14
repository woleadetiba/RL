"""
Step 5 plots: how the DQN did. Run dqn.py (3, 6 and optionally 10) and q_learning.py first.
Writes to figures/:
  4_dqn_learning_curve_3zones.png, 4_dqn_learning_curve_6zones.png
  5_dqn_comparison_3zones.png,     5_dqn_comparison_6zones.png
  6_dqn_what_it_does_6zones.png
"""
import os
import numpy as np
from bike_env import evaluate, do_nothing, random_policy, demand_aware_heuristic
from dqn import MLP, dqn_policy, SETTINGS, EVAL_EVERY, make_env
from q_learning import greedy_policy
from plot_results import OUT, learning_curve, policy_comparison, what_it_does


def main():
    os.makedirs(OUT, exist_ok=True)
    for n in [k for k in (3, 6, 10) if os.path.exists(f"./data/dqn{k}.npz")]:
        cfg = SETTINGS[n]
        env = make_env(n, days="test", seed=1)
        net = MLP.load(f"./data/dqn{n}.npz")
        log = dict(np.load(f"./data/dqn{n}_training_log.npz"))

        policies = [("DQN", dqn_policy(net))]
        if n == 3:
            policies.append(("Q-learning", greedy_policy(np.load("./data/q_table.npy"))))
        policies += [("Rule given demand forecast", demand_aware_heuristic),
                     ("Do nothing", do_nothing), ("Random", random_policy)]
        results = {}
        for name, pol in policies:
            results[name] = evaluate(env, pol)
            print(f"{n} zones | {name:28s} lost {results[name]['lost_pct']:4.1f}% "
                  f"| moved {results[name]['moved']:4.1f} | net {results[name]['net']:5.1f}")

        learning_curve(log, {"do nothing": results["Do nothing"]["lost_pct"],
                             "rule given demand forecast": results["Rule given demand forecast"]["lost_pct"]},
                       fname=f"4_dqn_learning_curve_{n}zones.png", label="DQN",
                       sub=f"{n} zones, {cfg['n_bikes']} bikes. Greedy policy scored every "
                           f"{EVAL_EVERY} episodes on {len(env.day_ids)} unseen weekdays")
        best = min(results, key=lambda k: results[k]["lost_pct"])
        policy_comparison(results, fname=f"5_dqn_comparison_{n}zones.png",
                          headline=f"{n} zones: {best} loses the fewest customers")
        if n == 6:
            what_it_does(env, dqn_policy(net), fname="6_dqn_what_it_does_6zones.png")
    print(f"Saved figures to {OUT}/")


if __name__ == "__main__":
    main()
