"""
Bundle the trained agents and the test-day demand into ui/model.json, so the web page
(ui/index.html) can run the agents in the browser. The page re-implements the same
forward pass and simulator in JavaScript.

Run after q_learning.py and dqn.py:   python export_ui.py
Then view locally:                    python -m http.server 8765 --directory ui
"""
import json
import numpy as np
import os
from bike_env import MOVE_COST
from dqn import MLP, SETTINGS, make_env

# readable names for the zones (from each zone's centre and busiest stations)
ZONE_LABELS = {
    3: ["Brooklyn", "Lower Manhattan", "Midtown & up"],
    6: ["Downtown Brooklyn", "Williamsburg", "Jersey City", "Lower Manhattan", "Midtown", "Upper Manhattan"],
    10: ["Downtown Brooklyn", "Fort Greene", "Lower Manhattan", "Williamsburg", "Jersey City",
         "Union Square", "Midtown", "Long Island City", "Upper East & West", "Harlem"],
}


def r(a, nd=4):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def zone_set(n):
    cfg = SETTINGS[n]
    env = make_env(n, days="test")
    z = np.load(cfg["data"])
    return {
        "zones": n,
        "n_bikes": cfg["n_bikes"],
        "move_size": cfg["move_size"],
        "move_cost": MOVE_COST,
        "codes": env.zone_names,
        "labels": ZONE_LABELS[n],
        "centers": r(z["zone_centers"], 4),
        "dest_prob": r(env.dest_prob, 4),
        "mean_profile": r(env.mean_profile, 3),          # used by the forecast rule
        "dates": [str(env.dates[d]) for d in env.day_ids],
        "demand": r(env.demand[env.day_ids], 3),          # (test days, 24, zones)
    }


def dqn_weights(path):
    net = MLP.load(path)
    return [r(p, 5) for p in net.params]


def main():
    q = np.load("./data/q_table.npy")[:24]                # (24, 21, 21, 7)
    out = {
        "zone_sets": {"3": zone_set(3), "6": zone_set(6)},
        "agents": {} if not os.path.exists("./data/dqn10.npz") else {
            "dqn10": {"label": "DQN, 10 zones", "zones": 10, "kind": "dqn", "params": dqn_weights("./data/dqn10.npz")}},
    }
    if "dqn10" in out["agents"]:
        out["zone_sets"]["10"] = zone_set(10)
    out["agents"].update({
            "dqn6": {"label": "DQN, 6 zones", "zones": 6, "kind": "dqn", "params": dqn_weights("./data/dqn6.npz")},
            "dqn3": {"label": "DQN, 3 zones", "zones": 3, "kind": "dqn", "params": dqn_weights("./data/dqn3.npz")},
            "q3": {"label": "Q-learning, 3 zones", "zones": 3, "kind": "table", "shape": list(q.shape),
                   "table": r(q.ravel(), 2)},
    })
    with open("./ui/model.json", "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"Wrote ui/model.json ({os.path.getsize('./ui/model.json') / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
