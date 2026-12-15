"""
The whole workflow as five commands. Every run lives in its own folder, runs/<run>/,
so different sizes and retrainings never overwrite each other.

  1. prepare    python pipeline.py prepare --zones 8 --bikes 40 --move 3
                -> runs/z8_b40_m3/config.json, zones.npz
  2. baselines  python pipeline.py baselines --run z8_b40_m3
                -> runs/z8_b40_m3/baselines.json
  3. train      python pipeline.py train --run z8_b40_m3 --episodes 30000 --hidden 128,128 --lr 0.0005
                -> runs/z8_b40_m3/dqn.npz, training_log.npz, train_config.json
                   (--hidden lists the hidden layers: "64", "128,128", "256,128,64", ...;
                    dqn_live.npz holds the latest weights while training runs)
  4. evaluate   python pipeline.py evaluate --run z8_b40_m3
                -> runs/z8_b40_m3/eval.json, figures/learning_curve.png, figures/comparison.png
  5. export     python pipeline.py export --run z8_b40_m3
                -> runs/z8_b40_m3/model.json (open it in the simulator page)

Also: python pipeline.py list               (show all runs)
      python pipeline.py import-legacy      (turn the earlier 3/6/10-zone agents into runs)

The app in app/server.py runs exactly these commands and shows their output.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"


# ---------------------------------------------------------------- helpers
def run_id_for(zones, bikes, move):
    return f"z{zones}_b{bikes}_m{move}"


def default_move(bikes):
    """Truck size that moves a similar share of the fleet as 2 bikes out of 26."""
    return max(1, round(bikes * 2 / 26))


def run_dir(run):
    d = RUNS / run
    if not (d / "config.json").exists():
        sys.exit(f"No run '{run}'. Prepare it first:  python pipeline.py prepare --zones Z --bikes B")
    return d


def load_config(run):
    return json.loads((run_dir(run) / "config.json").read_text())


def make_run_env(run, days="test", seed=None):
    from bike_env import BikeRebalanceEnv
    c = load_config(run)
    return BikeRebalanceEnv(str(RUNS / run / "zones.npz"), days=days, seed=seed,
                            n_bikes=c["bikes"], move_size=c["move_size"])


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2))
    print(f"wrote {path.relative_to(ROOT)}")


def baseline_policies():
    from bike_env import do_nothing, demand_aware_heuristic

    def random_valid(env, state):
        return int(env.rng.choice(np.flatnonzero(env.valid_mask())))
    return [("Do nothing", do_nothing), ("Random", random_valid), ("Forecast rule", demand_aware_heuristic)]


def summary(r):
    return {k: round(float(r[k]), 2) for k in ("lost_pct", "moved", "net", "served", "lost")}


# ---------------------------------------------------------------- 1. prepare
def cmd_prepare(a):
    from prepare_data import prepare
    move = a.move or default_move(a.bikes)
    run = a.run or run_id_for(a.zones, a.bikes, move)
    d = RUNS / run
    d.mkdir(parents=True, exist_ok=True)
    print(f"Run folder: {d}")
    prepare(a.zones, a.bikes, str(d / "zones.npz"))
    write_json(d / "config.json", {"run": run, "zones": a.zones, "bikes": a.bikes, "move_size": move,
                                   "created": time.strftime("%Y-%m-%d %H:%M")})


# ---------------------------------------------------------------- 2. baselines
def cmd_baselines(a):
    from bike_env import evaluate
    env = make_run_env(a.run, seed=1)
    env.reset()
    print(f"{env.n_zones} zones, {env.n_bikes} bikes, truck moves {env.move_size}, {env.n_actions} actions")
    out = {}
    for name, pol in baseline_policies():
        out[name] = summary(evaluate(env, pol))
        print(f"  {name:14s} lost {out[name]['lost_pct']:5.1f}% | moved {out[name]['moved']:5.1f} "
              f"| net rentals/day {out[name]['net']:6.1f}")
    write_json(RUNS / a.run / "baselines.json", out)


# ---------------------------------------------------------------- 3. train
def parse_layers(text):
    layers = [int(x) for x in str(text).replace(" ", "").split(",") if x]
    if not 1 <= len(layers) <= 4 or not all(8 <= n <= 1024 for n in layers):
        sys.exit("--hidden takes 1 to 4 layer sizes between 8 and 1024, e.g. 128,128")
    return layers


def cmd_train(a):
    from dqn import train
    d = run_dir(a.run)
    layers = parse_layers(a.hidden)
    env = make_run_env(a.run, days="train", seed=a.seed)
    test_env = make_run_env(a.run, days="test", seed=a.seed + 1)
    sizes = [24 + env.n_zones, *layers, env.n_actions]
    n_w = sum(i * o + o for i, o in zip(sizes[:-1], sizes[1:]))
    print(f"Training {a.run}: {a.episodes} episodes, network {' -> '.join(map(str, sizes))} "
          f"({n_w:,} weights), lr {a.lr}", flush=True)
    t0 = time.time()
    net, log = train(env, test_env, a.episodes, seed=a.seed, hidden=layers, lr=a.lr,
                     checkpoint=d / "dqn_live.npz")
    net.save(str(d / "dqn.npz"))
    (d / "dqn_live.npz").unlink(missing_ok=True)
    np.savez(d / "training_log.npz", **log)
    print(f"wrote {(d / 'dqn.npz').relative_to(ROOT)} and {(d / 'training_log.npz').relative_to(ROOT)}")
    write_json(d / "train_config.json", {"episodes": a.episodes, "hidden": layers, "lr": a.lr,
                                         "seed": a.seed, "minutes": round((time.time() - t0) / 60, 1),
                                         "finished": time.strftime("%Y-%m-%d %H:%M")})


# ---------------------------------------------------------------- 4. evaluate
def cmd_evaluate(a):
    import plot_results
    from bike_env import evaluate
    from dqn import MLP, dqn_policy
    d = run_dir(a.run)
    if not (d / "dqn.npz").exists():
        sys.exit("No trained weights yet. Run step 3:  python pipeline.py train --run " + a.run)
    env = make_run_env(a.run, seed=1)
    net = MLP.load(str(d / "dqn.npz"))
    results = {}
    for name, pol in [("DQN", dqn_policy(net))] + baseline_policies():
        results[name] = summary(evaluate(env, pol))
        print(f"  {name:14s} lost {results[name]['lost_pct']:5.1f}% | moved {results[name]['moved']:5.1f} "
              f"| net rentals/day {results[name]['net']:6.1f}")
    write_json(d / "eval.json", results)

    figs = d / "figures"
    figs.mkdir(exist_ok=True)
    plot_results.OUT = str(figs)
    c = load_config(a.run)
    if (d / "training_log.npz").exists():
        log = dict(np.load(d / "training_log.npz"))
        plot_results.learning_curve(
            log, {"do nothing": results["Do nothing"]["lost_pct"],
                  "forecast rule": results["Forecast rule"]["lost_pct"]},
            fname="learning_curve.png", label="DQN",
            sub=f"{c['zones']} zones, {c['bikes']} bikes. Greedy policy scored on {len(env.day_ids)} unseen weekdays")
    best = min(results, key=lambda k: results[k]["lost_pct"])
    plot_results.policy_comparison({k: results[k] for k in ["DQN", "Forecast rule", "Do nothing", "Random"]},
                                   fname="comparison.png", headline=f"{c['zones']} zones: {best} loses the fewest customers")
    print(f"wrote {figs.relative_to(ROOT)}/learning_curve.png and comparison.png")


# ---------------------------------------------------------------- 5. export
LEGACY_LABELS = {
    "z3_b20_m2": ["Brooklyn", "Lower Manhattan", "Midtown & up"],
    "z6_b26_m2": ["Downtown Brooklyn", "Williamsburg", "Jersey City", "Lower Manhattan", "Midtown", "Upper Manhattan"],
    "z10_b60_m4": ["Downtown Brooklyn", "Fort Greene", "Lower Manhattan", "Williamsburg", "Jersey City",
                   "Union Square", "Midtown", "Long Island City", "Upper East & West", "Harlem"],
}


def zone_labels(run, z):
    if run in LEGACY_LABELS:
        return LEGACY_LABELS[run]
    if "zone_busiest" in z.files:      # name each zone after its busiest station
        return [s if len(s) <= 22 else s[:21] + "…" for s in map(str, z["zone_busiest"])]
    return [str(n) for n in z["zone_names"]]


def cmd_export(a):
    from bike_env import MOVE_COST
    from dqn import MLP
    d = run_dir(a.run)
    if not (d / "dqn.npz").exists():
        sys.exit("No trained weights yet. Run step 3:  python pipeline.py train --run " + a.run)
    c = load_config(a.run)
    env = make_run_env(a.run)
    z = np.load(d / "zones.npz")
    r = lambda x, nd: np.round(np.asarray(x, dtype=float), nd).tolist()
    zone_set = {
        "zones": c["zones"], "n_bikes": c["bikes"], "move_size": c["move_size"], "move_cost": MOVE_COST,
        "codes": env.zone_names, "labels": zone_labels(a.run, z), "centers": r(z["zone_centers"], 4),
        "dest_prob": r(env.dest_prob, 4), "mean_profile": r(env.mean_profile, 3),
        "dates": [str(env.dates[i]) for i in env.day_ids], "demand": r(env.demand[env.day_ids], 3),
    }
    agent = {"label": f"DQN, {c['zones']} zones, {c['bikes']} bikes ({a.run})", "zones": c["zones"],
             "kind": "dqn", "params": [r(p, 5) for p in MLP.load(str(d / "dqn.npz")).params]}
    (d / "model.json").write_text(json.dumps({"zone_sets": {str(c["zones"]): zone_set},
                                              "agents": {a.run: agent}}, separators=(",", ":")))
    print(f"wrote {(d / 'model.json').relative_to(ROOT)}")
    print(f"open it: http://localhost:8766/viewer/?model=/runs/{a.run}/model.json  (with app/server.py running)")


# ---------------------------------------------------------------- extras
def cmd_list(a):
    RUNS.mkdir(exist_ok=True)
    for d in sorted(RUNS.iterdir()):
        if (d / "config.json").exists():
            have = [f for f in ("zones.npz", "baselines.json", "dqn.npz", "eval.json", "model.json") if (d / f).exists()]
            print(f"{d.name:16s} {', '.join(have)}")


def cmd_import_legacy(a):
    """Copy the agents trained earlier (data/dqn3, dqn6, dqn10) into the runs/ layout."""
    from dqn import SETTINGS
    for zones, cfg in SETTINGS.items():
        src_w = ROOT / f"data/dqn{zones}.npz"
        if not src_w.exists():
            continue
        run = run_id_for(zones, cfg["n_bikes"], cfg["move_size"])
        d = RUNS / run
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / cfg["data"].lstrip("./"), d / "zones.npz")
        shutil.copy(src_w, d / "dqn.npz")
        log = ROOT / f"data/dqn{zones}_training_log.npz"
        if log.exists():
            shutil.copy(log, d / "training_log.npz")
        (d / "config.json").write_text(json.dumps({"run": run, "zones": zones, "bikes": cfg["n_bikes"],
                                                   "move_size": cfg["move_size"], "created": "earlier (imported)"}, indent=2))
        (d / "train_config.json").write_text(json.dumps({"episodes": cfg["episodes"], "hidden": [128, 128], "lr": 5e-4,
                                                         "seed": 0, "finished": "earlier (imported)"}, indent=2))
        print(f"imported {run}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare"); s.add_argument("--zones", type=int, required=True)
    s.add_argument("--bikes", type=int, required=True); s.add_argument("--move", type=int)
    s.add_argument("--run")
    for name in ("baselines", "evaluate", "export"):
        sub.add_parser(name).add_argument("--run", required=True)
    s = sub.add_parser("train"); s.add_argument("--run", required=True)
    s.add_argument("--episodes", type=int, default=20_000); s.add_argument("--hidden", default="128,128",
                                                   help="hidden layer sizes, e.g. 64 or 128,128 or 256,128,64")
    s.add_argument("--lr", type=float, default=5e-4); s.add_argument("--seed", type=int, default=0)
    sub.add_parser("list"); sub.add_parser("import-legacy")
    a = p.parse_args()
    {"prepare": cmd_prepare, "baselines": cmd_baselines, "train": cmd_train, "evaluate": cmd_evaluate,
     "export": cmd_export, "list": cmd_list, "import-legacy": cmd_import_legacy}[a.cmd](a)


if __name__ == "__main__":
    main()
