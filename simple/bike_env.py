"""
Step 2: a small bike-rebalancing environment driven by real NYC demand.

One episode = one real weekday, 24 hourly steps.
Each hour:
  1. the agent sees the state (hour, bikes in each zone)
  2. it picks an action: do nothing, or move MOVE_SIZE bikes from zone i to zone j by truck
  3. customers arrive: demand ~ Poisson(real scaled pickups for that zone, day and hour)
     served = min(demand, bikes in zone); the rest are lost customers
  4. each rented bike is returned at the end of the hour, to a zone drawn from
     the real origin->destination probabilities
Reward = -(lost customers) - MOVE_COST * bikes moved.

Why penalise lost customers instead of rewarding rentals? Demand does not depend on
our actions, so served = wanted - lost and both rewards rank every policy identically.
But "lost" is zero most hours, so returns are far less noisy and the agent can
actually tell that a pointless truck move (cost 0.4) is a bad idea. We still report
"net rentals" = served - MOVE_COST * moved, the business number we care about.

The total number of bikes never changes (a closed system), so the state can be
written as (hour, bikes_in_zone_0, bikes_in_zone_1); zone 2 holds the rest.

Note that the agent is never told the demand. It only sees the hour and where the
bikes are, and must learn which moves pay off later in the day.
"""
import itertools
import numpy as np

N_BIKES = 20
MOVE_SIZE = 2
MOVE_COST = 0.2
HOURS = 24


class BikeRebalanceEnv:
    def __init__(self, data_path="./data/zones.npz", days="train", seed=None,
                 n_bikes=N_BIKES, move_size=MOVE_SIZE, move_cost=MOVE_COST, test_frac=0.2):
        z = np.load(data_path)
        self.zone_names = [str(n) for n in z["zone_names"]]
        self.dest_prob = z["dest_prob"]
        self.n_zones = len(self.zone_names)
        self.n_bikes, self.move_size, self.move_cost = n_bikes, move_size, move_cost

        # fixed train/test split of days (same split every time)
        all_days = np.random.default_rng(42).permutation(len(z["demand"]))
        n_test = int(len(all_days) * test_frac)
        split = {"train": all_days[n_test:], "test": all_days[:n_test], "all": all_days}
        self.day_ids = np.sort(split[days])
        self.demand = z["demand"]                       # (days, 24, zones), expected rentals
        self.dates = z["dates"]
        # average hourly demand on the training days, used by the heuristic baseline
        self.mean_profile = z["demand"][np.sort(split["train"])].mean(0)

        # action 0 = do nothing, then every (from, to) pair
        self.actions = [None] + list(itertools.permutations(range(self.n_zones), 2))
        self.n_actions = len(self.actions)
        self._src = np.array([-1] + [i for i, _ in self.actions[1:]])
        self.rng = np.random.default_rng(seed)

    def action_name(self, a):
        if self.actions[a] is None:
            return "stay"
        i, j = self.actions[a]
        short = (lambda n: n[0]) if self.n_zones == 3 else (lambda n: n)
        return f"{short(self.zone_names[i])}->{short(self.zone_names[j])}"

    # ---------------- core API ----------------
    def reset(self, day=None, bikes=None, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.day = self.rng.choice(self.day_ids) if day is None else day
        if bikes is None:   # default: spread evenly at midnight
            bikes = np.full(self.n_zones, self.n_bikes // self.n_zones)
            bikes[: self.n_bikes % self.n_zones] += 1
        self.bikes = np.array(bikes, dtype=int)
        assert self.bikes.sum() == self.n_bikes
        self.hour = 0
        return self.state()

    def random_bikes(self):
        """A random split of the fleet across zones (used for exploring starts)."""
        cuts = np.sort(self.rng.integers(0, self.n_bikes + 1, self.n_zones - 1))
        return np.diff(np.concatenate([[0], cuts, [self.n_bikes]]))

    def valid_mask(self, bikes=None):
        """Which actions make sense now: 'stay' always, a move only if its source zone has bikes."""
        b = self.bikes if bikes is None else np.asarray(bikes)
        return np.where(self._src < 0, True, b[self._src] > 0)

    def state(self):
        return (self.hour, *self.bikes[:-1])

    def step(self, action):
        # 1. rebalancing truck
        moved = 0
        if self.actions[action] is not None:
            i, j = self.actions[action]
            moved = min(self.move_size, self.bikes[i])
            self.bikes[i] -= moved
            self.bikes[j] += moved

        # 2. customers arrive and rent what is available
        wanted = self.rng.poisson(self.demand[self.day, self.hour])
        served = np.minimum(wanted, self.bikes)
        lost = wanted - served
        self.bikes -= served

        # 3. rented bikes are returned somewhere at the end of the hour
        for i in range(self.n_zones):
            if served[i]:
                self.bikes += self.rng.multinomial(served[i], self.dest_prob[i])

        reward = -lost.sum() - self.move_cost * moved
        self.hour += 1
        done = self.hour == HOURS
        info = {"served": served.sum(), "lost": lost.sum(), "moved": moved, "wanted": wanted.sum(),
                "net": served.sum() - self.move_cost * moved}
        return self.state(), reward, done, info


# ---------------- baseline policies ----------------
def do_nothing(env, state):
    return 0


def random_policy(env, state):
    return env.rng.integers(env.n_actions)


def demand_aware_heuristic(env, state):
    """A hand-written rule that IS given the average demand forecast:
    move bikes from the zone with the biggest surplus to the zone with the biggest
    shortfall for the coming hours, if the shortfall is real."""
    hour = state[0]
    look = env.mean_profile[hour: hour + 3].sum(0)       # expected rentals in the next 3 hours
    gap = env.bikes - look
    i, j = int(np.argmax(gap)), int(np.argmin(gap))
    if i != j and gap[j] < -1 and gap[i] > env.move_size:
        return env.actions.index((i, j))
    return 0


def evaluate(env, policy, days=None, runs=3):
    """Run a policy on each day with fixed seeds, so different policies face the same customers."""
    days = env.day_ids if days is None else days
    totals = {"reward": 0.0, "net": 0.0, "served": 0, "lost": 0, "moved": 0, "wanted": 0}
    n = 0
    for d in days:
        for r in range(runs):
            s = env.reset(day=d, seed=int(d) * 100 + r)
            done = False
            while not done:
                s, rew, done, info = env.step(policy(env, s))
                totals["reward"] += rew
                for k in ("net", "served", "lost", "moved", "wanted"):
                    totals[k] += info[k]
            n += 1
    out = {k: v / n for k, v in totals.items()}
    out["lost_pct"] = 100 * totals["lost"] / max(totals["wanted"], 1)
    return out


if __name__ == "__main__":
    env = BikeRebalanceEnv(days="test")
    print(f"{len(env.day_ids)} test days, {env.n_bikes} bikes, actions: "
          f"{[env.action_name(a) for a in range(env.n_actions)]}")
    for name, pol in [("do nothing", do_nothing), ("random", random_policy),
                      ("demand-aware heuristic", demand_aware_heuristic)]:
        r = evaluate(env, pol)
        print(f"{name:24s} net rentals/day {r['net']:5.1f} | served {r['served']:5.1f} "
              f"| lost {r['lost']:5.1f} ({r['lost_pct']:.1f}%) | bikes moved {r['moved']:4.1f}")
