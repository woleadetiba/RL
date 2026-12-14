"""
Step 3: tabular Q-learning on the bike-rebalancing environment.

Q[hour, bikes_zone0, bikes_zone1, action] = expected future reward of taking `action`
in that situation and acting well afterwards. Update rule (one step of experience):

    Q(s, a) <- Q(s, a) + alpha * ( r + gamma * max_a' Q(s', a') - Q(s, a) )

The agent never sees demand numbers; it learns from rewards alone which moves pay off.
"""
import time
import numpy as np
from bike_env import (BikeRebalanceEnv, evaluate, do_nothing, random_policy,
                      demand_aware_heuristic, HOURS)

EPISODES = 60_000
ALPHA_POWER = 0.6      # learning rate for (s, a) = 1 / visits^0.6: big steps early, small later.
                       # A fixed rate (e.g. 0.1) never averages out the random demand and the
                       # agent ends up making lots of pointless moves.
GAMMA = 1.0            # finite 24-hour day, so no discounting is needed
EPS_START, EPS_END = 1.0, 0.02
EPS_DECAY_FRAC = 0.7   # epsilon falls linearly over the first 70% of training
RANDOM_START = 0.5     # half the episodes start from a random bike split (better coverage)
EVAL_EVERY = 2_000
SEED = 0


def make_q(env):
    return np.zeros((HOURS + 1, env.n_bikes + 1, env.n_bikes + 1, env.n_actions))


def greedy_policy(Q):
    def policy(env, s):
        return int(np.argmax(Q[s]))
    return policy


def train(env, eval_env, episodes=EPISODES, seed=SEED, verbose=True):
    rng = np.random.default_rng(seed)
    Q = make_q(env)
    visits = np.zeros_like(Q)
    log = {"episode": [], "train_reward": [], "eval_net": [], "eval_lost_pct": [], "epsilon": []}
    recent = []
    t0 = time.time()

    for ep in range(episodes):
        eps = max(EPS_END, EPS_START - (EPS_START - EPS_END) * ep / (EPS_DECAY_FRAC * episodes))
        bikes = env.random_bikes() if rng.random() < RANDOM_START else None
        s = env.reset(bikes=bikes)
        done, total = False, 0.0
        while not done:
            # epsilon-greedy: explore sometimes, otherwise take the best known action
            a = rng.integers(env.n_actions) if rng.random() < eps else int(np.argmax(Q[s]))
            s2, r, done, _ = env.step(a)
            target = r if done else r + GAMMA * Q[s2].max()
            visits[s + (a,)] += 1
            alpha = visits[s + (a,)] ** -ALPHA_POWER
            Q[s + (a,)] += alpha * (target - Q[s + (a,)])
            s, total = s2, total + r
        recent.append(total)

        if (ep + 1) % EVAL_EVERY == 0:
            ev = evaluate(eval_env, greedy_policy(Q), runs=1)
            log["episode"].append(ep + 1)
            log["train_reward"].append(np.mean(recent))
            log["eval_net"].append(ev["net"])
            log["eval_lost_pct"].append(ev["lost_pct"])
            log["epsilon"].append(eps)
            recent = []
            if verbose:
                print(f"ep {ep+1:6d} | eps {eps:.2f} | train reward {log['train_reward'][-1]:6.1f} "
                      f"| test (greedy): net rentals {ev['net']:5.1f}, lost {ev['lost_pct']:4.1f}% "
                      f"| {time.time()-t0:4.0f}s")
    np.save("./data/q_visits.npy", visits)
    return Q, {k: np.array(v) for k, v in log.items()}


def main():
    env = BikeRebalanceEnv(days="train", seed=SEED)
    test_env = BikeRebalanceEnv(days="test", seed=SEED + 1)
    print(f"Training on {len(env.day_ids)} weekdays, testing on {len(test_env.day_ids)} unseen weekdays")
    print(f"Q-table: {make_q(env).size:,} entries\n")

    Q, log = train(env, test_env)
    np.save("./data/q_table.npy", Q)
    np.savez("./data/q_training_log.npz", **log)

    print("\nFinal comparison on test days (3 runs per day, same customers for every policy):")
    for name, pol in [("do nothing", do_nothing), ("random", random_policy),
                      ("demand-aware heuristic", demand_aware_heuristic),
                      ("Q-learning (greedy)", greedy_policy(Q))]:
        r = evaluate(test_env, pol)
        print(f"  {name:24s} net rentals/day {r['net']:5.1f} | served {r['served']:5.1f} "
              f"| lost {r['lost']:5.1f} ({r['lost_pct']:4.1f}%) | bikes moved {r['moved']:4.1f}")

    # what did it learn? follow the greedy policy through one test day
    pol = greedy_policy(Q)
    s = test_env.reset(day=test_env.day_ids[0], seed=1)
    print(f"\nOne test day ({test_env.dates[test_env.day_ids[0]]}), greedy policy "
          f"(bikes shown as S/M/N before the action):")
    done = False
    while not done:
        a = pol(test_env, s)
        b = test_env.bikes.copy()
        s, r, done, info = test_env.step(a)
        if a or info["lost"]:
            print(f"  {s[0]-1:02d}:00  bikes {b}  action {test_env.action_name(a):5s} "
                  f"wanted {info['wanted']:2d} lost {info['lost']}")


if __name__ == "__main__":
    main()
