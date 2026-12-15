"""
Using a trained agent: no training, no exploration, just "what should I do now?".

Making the weights work takes three steps:
  1. describe the situation as numbers     features(env, state)  -> hour one-hot + bikes per zone
  2. run the network forward               net.forward(x)        -> one Q-value per action
  3. take the action with the highest Q    argmax

Examples:
  python use_agent.py --agent dqn6 --hour 7 --bikes 5 5 4 4 4 4    # ask for one recommendation
  python use_agent.py --agent q3   --hour 16 --bikes 4 13 3
  python use_agent.py --agent dqn6 --play 0                        # let it run test day #0
  python use_agent.py --agent dqn6 --play 0 --bikes 1 9 0 3 8 5    # ...starting from your own bikes
  python use_agent.py --agent dqn10 --hour 17 --bikes 6 6 6 6 6 6 6 6 6 6

  python use_agent.py --run z8_b40_m3 --hour 8 --bikes ...        # any run from pipeline.py

Moves out of an empty zone are never chosen (they would do nothing).
"""
import argparse
import numpy as np
from dqn import MLP, features, SETTINGS, make_env, masked_argmax

AGENTS = {
    "dqn10": dict(zones=10, kind="dqn", file="./data/dqn10.npz"),
    "dqn6": dict(zones=6, kind="dqn", file="./data/dqn6.npz"),
    "dqn3": dict(zones=3, kind="dqn", file="./data/dqn3.npz"),
    "q3": dict(zones=3, kind="table", file="./data/q_table.npy"),
}


def load_run(run):
    """A DQN trained with pipeline.py, stored in runs/<run>/dqn.npz."""
    from pipeline import make_run_env, RUNS
    env = make_run_env(run, days="test", seed=0)
    net = MLP.load(str(RUNS / run / "dqn.npz"))
    return env, lambda s: net.forward(features(env, s)[None])[0][0]


def load_agent(name):
    """Returns (env, q_values_fn). q_values_fn(state) -> array of one Q-value per action."""
    a = AGENTS[name]
    env = make_env(a["zones"], days="test", seed=0)
    if a["kind"] == "dqn":
        net = MLP.load(a["file"])
        return env, lambda s: net.forward(features(env, s)[None])[0][0]
    Q = np.load(a["file"])
    return env, lambda s: Q[s]


def recommend(env, q_values, hour, bikes):
    if len(bikes) != env.n_zones or sum(bikes) != env.n_bikes:
        raise SystemExit(f"Give {env.n_zones} bike counts that add up to {env.n_bikes}.")
    state = (hour, *bikes[:-1])
    q = np.where(env.valid_mask(bikes), q_values(state), -np.inf)
    order = [a for a in np.argsort(-q) if np.isfinite(q[a])]
    print(f"Hour {hour:02d}:00, bikes {dict(zip(env.zone_names, bikes))}")
    print(f"Recommended: {env.action_name(order[0])}\n")
    print("Top actions (Q = expected future penalty, closer to 0 is better):")
    for a in order[:6]:
        print(f"  {env.action_name(a):8s} Q = {q[a]:7.2f}")


def play(env, q_values, day_index, bikes=None):
    day = env.day_ids[day_index]
    if bikes is not None and (len(bikes) != env.n_zones or sum(bikes) != env.n_bikes):
        raise SystemExit(f"Give {env.n_zones} bike counts that add up to {env.n_bikes}.")
    s = env.reset(day=day, seed=int(day) * 100, bikes=bikes)   # bikes=None -> even split
    print(f"Test day {env.dates[day]}  ({env.n_zones} zones, {env.n_bikes} bikes)")
    print(f"{'hour':>5}  {'bikes before':<24} {'action':8} {'wanted':>6} {'lost':>4}")
    done, lost = False, 0
    while not done:
        a = masked_argmax(q_values(s), env.valid_mask())
        before = env.bikes.copy()
        s, _, done, info = env.step(a)
        lost += info["lost"]
        print(f"{s[0]-1:02d}:00  {str(before.tolist()):<24} {env.action_name(a):8} "
              f"{info['wanted']:>6} {info['lost']:>4}")
    print(f"\nLost {lost} customers today.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=AGENTS, default="dqn6")
    p.add_argument("--run", help="use runs/<run>/dqn.npz from pipeline.py instead of --agent")
    p.add_argument("--hour", type=int, default=7)
    p.add_argument("--bikes", type=int, nargs="+",
                   help="bikes per zone: the situation to ask about, or with --play the start of the day")
    p.add_argument("--play", type=int, metavar="TEST_DAY_INDEX")
    args = p.parse_args()

    env, q_values = load_run(args.run) if args.run else load_agent(args.agent)
    if args.play is not None:
        play(env, q_values, args.play, args.bikes)
    else:
        bikes = args.bikes or list(env.reset())[1:] + [env.n_bikes - sum(list(env.reset())[1:])]
        recommend(env, q_values, args.hour, bikes)
