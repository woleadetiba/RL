"""
Step 5: Deep Q-Network (DQN), written in plain numpy.

Tabular Q-learning stores one number per (state, action). That works for 3 zones
(77k entries) but not for 6 zones with 26 bikes (~126 million entries, most never visited).
A DQN replaces the table with a neural network Q(s; w) that takes a description of
the state and outputs one Q-value per action. Similar states share weights, so the
agent can generalise to situations it has never seen exactly.

The update is the same idea as Q-learning:
    target = r + gamma * Q_target(s', best action)
    move Q(s, a) towards target
plus the three standard tricks that make it stable:
  1. Experience replay: store transitions and train on random mini-batches,
     so consecutive (highly correlated) hours don't dominate each update.
  2. Target network: a frozen copy of the network computes the targets and is
     refreshed every TARGET_SYNC steps, so the target doesn't move with every update.
  3. Double DQN: the online network picks the best next action and the target network
     scores it. This reduces the over-optimism that a max over noisy estimates causes,
     the same noise problem we hit with tabular Q-learning.

usage:  python dqn.py            # 3 zones, compare with the Q-table from q_learning.py
        python dqn.py 6          # 6 zones, where a Q-table is impractical
        python dqn.py 10         # 10 zones, 60 bikes, truck moves 4
"""
import os
import sys
import time
import numpy as np
from bike_env import BikeRebalanceEnv, evaluate, do_nothing, random_policy, demand_aware_heuristic

GAMMA = 1.0
HIDDEN = 128
LR = 5e-4
BATCH = 64
BUFFER = 100_000
WARMUP = 2_000            # transitions collected before learning starts
TARGET_SYNC = 1_000       # steps between target-network refreshes
EPS_START, EPS_END, EPS_DECAY_FRAC = 1.0, 0.02, 0.6
RANDOM_START = 0.5
EVAL_EVERY = 250
SEED = 0

SETTINGS = {              # per number of zones: data file, fleet size, truck size, training length
    3: dict(data="./data/zones.npz", n_bikes=20, move_size=2, episodes=8_000),
    6: dict(data="./data/zones6.npz", n_bikes=26, move_size=2, episodes=30_000),
    10: dict(data="./data/zones10.npz", n_bikes=60, move_size=4, episodes=40_000),
}


def make_env(n_zones, days="test", seed=None):
    cfg = SETTINGS[n_zones]
    return BikeRebalanceEnv(cfg["data"], days=days, seed=seed, n_bikes=cfg["n_bikes"],
                            move_size=cfg["move_size"])


def masked_argmax(q, mask):
    """Best action among the valid ones (moves out of an empty zone are not allowed)."""
    return int(np.argmax(np.where(mask, q, -np.inf)))


# ---------------------------------------------------------------- the network
class MLP:
    """Fully connected net: input -> ReLU -> ReLU -> one output per action. Adam optimiser."""

    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.params = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            self.params += [rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out)), np.zeros(n_out)]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x):
        acts = [x]
        n_layers = len(self.params) // 2
        for k in range(n_layers):
            W, b = self.params[2 * k], self.params[2 * k + 1]
            z = acts[-1] @ W + b
            acts.append(np.maximum(z, 0) if k < n_layers - 1 else z)
        return acts[-1], acts

    def backward(self, acts, grad_out):
        """Backpropagation: returns d(loss)/d(param) for every parameter."""
        grads = [None] * len(self.params)
        g = grad_out
        for k in reversed(range(len(self.params) // 2)):
            W = self.params[2 * k]
            grads[2 * k] = acts[k].T @ g
            grads[2 * k + 1] = g.sum(0)
            if k > 0:
                g = (g @ W.T) * (acts[k] > 0)        # back through the ReLU
        return grads

    def adam_step(self, grads, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= b1; m += (1 - b1) * g
            v *= b2; v += (1 - b2) * g * g
            p -= lr * (m / (1 - b1 ** self.t)) / (np.sqrt(v / (1 - b2 ** self.t)) + eps)

    def copy_from(self, other):
        self.params = [p.copy() for p in other.params]

    def save(self, path, **extra):
        np.savez(path, *self.params, **extra)

    @staticmethod
    def load(path):
        z = np.load(path)
        net = MLP.__new__(MLP)
        net.params = [z[f"arr_{i}"] for i in range(len([k for k in z.files if k.startswith("arr_")]))]
        return net


# ---------------------------------------------------------------- state -> features
def features(env, state):
    """What the network sees: hour of day (one-hot) and bikes per zone, relative to an even split.
    The agent still never sees demand."""
    hour, *bikes_but_last = state
    bikes = np.array(list(bikes_but_last) + [env.n_bikes - sum(bikes_but_last)], dtype=float)
    x = np.zeros(24 + env.n_zones)
    x[min(hour, 23)] = 1.0
    x[24:] = bikes / (env.n_bikes / env.n_zones)
    return x


def dqn_policy(net):
    def policy(env, s):
        q, _ = net.forward(features(env, s)[None])
        return masked_argmax(q[0], env.valid_mask())
    return policy


# ---------------------------------------------------------------- training
def train(env, eval_env, episodes, seed=SEED, verbose=True, hidden=HIDDEN, lr=LR, checkpoint=None):
    """hidden: units per hidden layer, either one number (two layers of that size, as before)
    or a list such as [256, 128, 64]. checkpoint: optional path; the current weights are
    saved there at every evaluation so they can be watched while training runs."""
    rng = np.random.default_rng(seed)
    n_feat = 24 + env.n_zones
    layers = [hidden, hidden] if isinstance(hidden, int) else list(hidden)
    net = MLP([n_feat, *layers, env.n_actions], seed=seed)
    target = MLP([n_feat, *layers, env.n_actions], seed=seed)
    target.copy_from(net)

    # replay buffer (fixed-size ring)
    S = np.zeros((BUFFER, n_feat)); S2 = np.zeros((BUFFER, n_feat))
    A = np.zeros(BUFFER, int); R = np.zeros(BUFFER); D = np.zeros(BUFFER)
    M2 = np.ones((BUFFER, env.n_actions), bool)     # which actions are valid in the next state
    size = ptr = steps = 0

    log = {"episode": [], "train_reward": [], "eval_net": [], "eval_lost_pct": [], "epsilon": [], "loss": []}
    recent, losses = [], []
    t0 = time.time()

    for ep in range(episodes):
        eps = max(EPS_END, EPS_START - (EPS_START - EPS_END) * ep / (EPS_DECAY_FRAC * episodes))
        s = env.reset(bikes=env.random_bikes() if rng.random() < RANDOM_START else None)
        x = features(env, s)
        done, total = False, 0.0
        while not done:
            valid = env.valid_mask()
            if rng.random() < eps:
                a = int(rng.choice(np.flatnonzero(valid)))
            else:
                a = masked_argmax(net.forward(x[None])[0][0], valid)
            s2, r, done, _ = env.step(a)
            x2 = features(env, s2)
            S[ptr], A[ptr], R[ptr], S2[ptr], D[ptr], M2[ptr] = x, a, r, x2, done, env.valid_mask()
            ptr = (ptr + 1) % BUFFER; size = min(size + 1, BUFFER)
            x, total, steps = x2, total + r, steps + 1

            if size >= WARMUP:
                idx = rng.integers(0, size, BATCH)
                # Double DQN target: online net chooses a', target net evaluates it
                a_next = np.argmax(np.where(M2[idx], net.forward(S2[idx])[0], -np.inf), axis=1)
                q_next = target.forward(S2[idx])[0][np.arange(BATCH), a_next]
                y = R[idx] + GAMMA * (1 - D[idx]) * q_next

                q, acts = net.forward(S[idx])
                err = q[np.arange(BATCH), A[idx]] - y
                # Huber loss: squared for small errors, linear for big ones (robust to noisy rewards)
                grad_q = np.zeros_like(q)
                grad_q[np.arange(BATCH), A[idx]] = np.clip(err, -1, 1) / BATCH
                net.adam_step(net.backward(acts, grad_q), lr)
                losses.append(float(np.mean(np.where(np.abs(err) < 1, 0.5 * err**2, np.abs(err) - 0.5))))

            if steps % TARGET_SYNC == 0:
                target.copy_from(net)
        recent.append(total)

        if (ep + 1) % EVAL_EVERY == 0:
            ev = evaluate(eval_env, dqn_policy(net), runs=1)
            for k, v in [("episode", ep + 1), ("train_reward", np.mean(recent)), ("eval_net", ev["net"]),
                         ("eval_lost_pct", ev["lost_pct"]), ("epsilon", eps),
                         ("loss", np.mean(losses) if losses else np.nan)]:
                log[k].append(v)
            recent, losses = [], []
            if checkpoint:          # write then rename, so a reader never sees a half-written file
                tmp = str(checkpoint).replace(".npz", ".tmp.npz")
                net.save(tmp, episode=ep + 1)
                os.replace(tmp, checkpoint)
            if verbose:
                print(f"ep {ep+1:6d} | eps {eps:.2f} | train reward {log['train_reward'][-1]:6.1f} "
                      f"| loss {log['loss'][-1]:.3f} | test (greedy): net rentals {ev['net']:5.1f}, "
                      f"lost {ev['lost_pct']:4.1f}%, moved {ev['moved']:4.1f} | {time.time()-t0:4.0f}s",
                      flush=True)
    return net, {k: np.array(v) for k, v in log.items()}


def main():
    n_zones = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    cfg = SETTINGS[n_zones]
    env = make_env(n_zones, days="train", seed=SEED)
    test_env = make_env(n_zones, days="test", seed=SEED + 1)
    n_states = 24 * np.prod(range(cfg["n_bikes"] + 1, cfg["n_bikes"] + n_zones)) // np.prod(range(1, n_zones))
    print(f"{n_zones} zones, {cfg['n_bikes']} bikes, truck moves {cfg['move_size']}, {env.n_actions} actions. "
          f"A Q-table would need {n_states * env.n_actions:,} entries.")
    print(f"Training DQN for {cfg['episodes']:,} episodes...\n")

    net, log = train(env, test_env, cfg["episodes"])
    net.save(f"./data/dqn{n_zones}.npz")
    np.savez(f"./data/dqn{n_zones}_training_log.npz", **log)

    policies = [("do nothing", do_nothing), ("random", random_policy),
                ("demand-aware heuristic", demand_aware_heuristic), ("DQN (greedy)", dqn_policy(net))]
    if n_zones == 3:
        try:
            from q_learning import greedy_policy
            policies.insert(3, ("Q-learning (greedy)", greedy_policy(np.load("./data/q_table.npy"))))
        except FileNotFoundError:
            print("(run q_learning.py first to include the Q-table in the comparison)")

    print("\nFinal comparison on test days (3 runs per day, same customers for every policy):")
    for name, pol in policies:
        r = evaluate(test_env, pol)
        print(f"  {name:24s} net rentals/day {r['net']:5.1f} | served {r['served']:5.1f} "
              f"| lost {r['lost']:5.1f} ({r['lost_pct']:4.1f}%) | bikes moved {r['moved']:4.1f}")


if __name__ == "__main__":
    main()
