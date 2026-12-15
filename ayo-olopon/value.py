"""
A value network for Ayo, trained by self-play with TD learning.

What changed compared with the DQN (dqn.py):

1. It learns V(position): "how good is this position for the player to move?", not Q(position, move).
   Ayo has no dice, so the result of every move is known exactly: to choose a move we play each one
   on a copy of the board and ask V about the position that results. The network no longer has to
   imagine where the seeds land; the rules engine does that.

2. Full one-move backup. For every position we visit, the learning target looks at *all* legal moves:

       target(s) = max over moves a of [ r(a) − V_target(s after a) ]        (r − 0 if a ends the game)

   (negamax again: the position after my move is my opponent's to play, so its value counts against me).
   The DQN only learned from the one move that was actually played.

3. Better inputs. Besides the 39 inputs the DQN had, it sees how many seeds each of my pits would
   capture if played now, and how many each of the opponent's pits would capture if it were their move:
   the threats on the board. 51 numbers in all.

4. Stronger teachers. In some games one side is played by Greedy, Minimax (2) or a short deep search.

5. Leaky ReLU, so neurons that stop firing can still recover (the DQN lost most of its second layer).

The trained V is used two ways: alone (look one move ahead, pick the best resulting position) and as
the leaf evaluation of the deep search in search.py ("search+value").

usage:  python value.py              # 10,000 self-play games
        python value.py 3000         # shorter run
"""
import json
import os
import random
import sys
import time
import numpy as np

from ayo import Ayo, PITS, WIN, NO_CAPTURE_LIMIT
from search import from_game, legal, play, search_agent
from agents import random_agent, greedy_agent, minimax_agent, match
from dqn import MLP

N_FEAT = 51
HIDDEN = [128, 64]
LEAK = 0.05
LR = 3e-4
BATCH = 64
BUFFER = 60_000
WARMUP = 3_000
TRAIN_EVERY = 2
TARGET_SYNC = 1_000
EPS_START, EPS_END, EPS_DECAY_FRAC = 0.3, 0.02, 0.6
WIN_BONUS = 1.0
TEACHER_FRAC = 0.4
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", 1_000))
EVAL_GAMES = 60
SEED = 0
MODEL = "models/value.npz"


# ------------------------------------------------------------------ network
class LeakyMLP(MLP):
    """Same as the DQN's network, but hidden units use leaky ReLU: max(z, 0.05·z)."""

    def forward(self, x):
        acts = [x]
        n_layers = len(self.params) // 2
        for k in range(n_layers):
            z = acts[-1] @ self.params[2 * k] + self.params[2 * k + 1]
            acts.append(np.where(z > 0, z, LEAK * z) if k < n_layers - 1 else z)
        return acts[-1], acts

    def backward(self, acts, grad_out):
        grads = [None] * len(self.params)
        g = grad_out
        for k in reversed(range(len(self.params) // 2)):
            grads[2 * k] = acts[k].T @ g
            grads[2 * k + 1] = g.sum(0)
            if k > 0:
                g = (g @ self.params[2 * k].T) * np.where(acts[k] > 0, 1.0, LEAK)
        return grads

    @staticmethod
    def load(path):
        net = MLP.load(path)
        net.__class__ = LeakyMLP
        return net


def load(path=None):
    from pathlib import Path
    return LeakyMLP.load(path or Path(__file__).resolve().parent / MODEL)


# ------------------------------------------------------------------ what the network sees
FEATURE_GROUPS = ["seeds / 12", "holds 1 or 2", "empty", "captures if played now / 10"]


def feature_names():
    pits = [f"my pit {i + 1}" for i in range(PITS)] + [f"their pit {i + 1}" for i in range(PITS)]
    return ([f"{p}: {g}" for g in FEATURE_GROUPS for p in pits]
            + ["my captured / 25", "their captured / 25", "moves since capture / 100"])


def threats(pos, player):
    """Seeds each of player's pits would capture if player sowed it now (0 if not legal)."""
    board, s, _, quiet = pos
    out = [0] * PITS
    as_player = (board, s, player, quiet)
    for a in legal(board, player):
        out[a] = play(as_player, a)[1]
    return out


def features(pos):
    board, s, p, quiet = pos
    b = PITS * p
    pits = np.array(board[b:b + PITS] + board[PITS - b:2 * PITS - b], float)
    caps = np.array(threats(pos, p) + threats(pos, 1 - p), float)
    return np.concatenate([pits / 12, (pits == 1) | (pits == 2), pits == 0, caps / 10,
                           [s[p] / WIN, s[1 - p] / WIN, quiet / NO_CAPTURE_LIMIT]])


def children(pos):
    """Every legal move from pos: (action, child position, reward for the mover, game over?)."""
    _, s, p, _ = pos
    lead = s[p] - s[1 - p]
    out = []
    for a in legal(pos[0], p):
        child, _, done = play(pos, a)
        cs = child[1]
        r = ((cs[p] - cs[1 - p]) - lead) / 24
        if done:
            d = cs[p] - cs[1 - p]
            r += WIN_BONUS * (1 if d > 0 else -1 if d < 0 else 0)
        out.append((a, child, r, done))
    return out


def move_values(net, kids, feats=None):
    """Value of each move for the mover: r − V(child) (no V term if the game ended)."""
    if feats is None:
        feats = np.array([features(c) for _, c, _, _ in kids])
    v = net.forward(feats)[0][:, 0]
    r = np.array([k[2] for k in kids])
    done = np.array([k[3] for k in kids], float)
    return r - (1 - done) * v, feats


# ------------------------------------------------------------------ agents built on V
def greedy_value_agent(net):
    def agent(game):
        kids = children(from_game(game))
        vals, _ = move_values(net, kids)
        top = vals.max()
        return random.choice([k[0] for k, v in zip(kids, vals) if v >= top - 1e-9])
    agent.__name__ = "value"
    return agent


def leaf_evaluator(net, cache_size=500_000):
    """For search.py: position value in seeds for the player to move = current lead + 24·V."""
    cache = {}

    def evaluate(pos):
        key = (pos[0], pos[1], pos[2])
        v = cache.get(key)
        if v is None:
            if len(cache) > cache_size:
                cache.clear()
            _, s, p, _ = pos
            v = cache[key] = (s[p] - s[1 - p]) + 24 * float(net.forward(features(pos)[None])[0][0, 0])
        return v
    return evaluate


# ------------------------------------------------------------------ training
def train(games, seed=SEED, verbose=True, checkpoint=None):
    rng = np.random.default_rng(seed)
    random.seed(seed)
    net = LeakyMLP([N_FEAT, *HIDDEN, 1], seed=seed)
    target = LeakyMLP([N_FEAT, *HIDDEN, 1], seed=seed)
    target.copy_from(net)

    S = np.zeros((BUFFER, N_FEAT), np.float32)
    C = np.zeros((BUFFER, PITS, N_FEAT), np.float32)       # features of every child position
    R = np.zeros((BUFFER, PITS), np.float32)
    D = np.ones((BUFFER, PITS), np.float32)
    M = np.zeros((BUFFER, PITS), bool)
    size = ptr = moves = updates = 0

    teachers = [("greedy", greedy_agent), ("minimax2", minimax_agent(2)), ("search", search_agent(0.03, name="search"))]
    opponents = [("greedy", greedy_agent), ("minimax2", minimax_agent(2)), ("minimax4", minimax_agent(4))]
    log = {"game": [], "epsilon": [], "loss": [], "moves_per_game": [], "value_start": []}
    for name, _ in opponents:
        log[f"win_vs_{name}"] = []; log[f"loss_vs_{name}"] = []
    losses, lengths = [], []
    start_x = features(from_game(Ayo()))[None]
    t0 = time.time()

    for ep in range(games):
        eps = max(EPS_END, EPS_START - (EPS_START - EPS_END) * ep / (EPS_DECAY_FRAC * games))
        g = Ayo()
        pos = from_game(g)
        x = features(pos)
        teacher_side, teacher = -1, None
        if rng.random() < TEACHER_FRAC:
            teacher_side = int(rng.integers(2))
            teacher = teachers[int(rng.integers(len(teachers)))][1]
        n = 0
        while True:
            kids = children(pos)
            vals, feats = move_values(net, kids)
            k = len(kids)
            S[ptr] = x
            C[ptr, :k] = feats; M[ptr] = False; M[ptr, :k] = True
            R[ptr, :k] = [kk[2] for kk in kids]; D[ptr, :k] = [kk[3] for kk in kids]
            ptr = (ptr + 1) % BUFFER; size = min(size + 1, BUFFER)

            if pos[2] == teacher_side:
                a = teacher(g)
                i = [kk[0] for kk in kids].index(a)
            elif rng.random() < eps:
                i = int(rng.integers(k))
            else:
                top = vals.max()
                i = int(rng.choice(np.flatnonzero(vals >= top - 1e-9)))
            a, pos, _, done = kids[i]
            x = feats[i]
            g.step(a)
            moves += 1; n += 1

            if size >= WARMUP and moves % TRAIN_EVERY == 0:
                idx = rng.integers(0, size, BATCH)
                vc = target.forward(C[idx].reshape(-1, N_FEAT))[0].reshape(BATCH, PITS)
                backup = np.where(M[idx], R[idx] - (1 - D[idx]) * vc, -np.inf)
                y = backup.max(1)
                v, acts = net.forward(S[idx])
                err = v[:, 0] - y
                grad = (np.clip(err, -1, 1) / BATCH)[:, None]               # Huber loss
                net.adam_step(net.backward(acts, grad), LR)
                losses.append(float(np.mean(np.where(np.abs(err) < 1, 0.5 * err**2, np.abs(err) - 0.5))))
                updates += 1
                if updates % TARGET_SYNC == 0:
                    target.copy_from(net)
            if done:
                break
        lengths.append(n)

        if (ep + 1) % EVAL_EVERY == 0:
            agent = greedy_value_agent(net)
            log["game"].append(ep + 1); log["epsilon"].append(eps)
            log["loss"].append(float(np.mean(losses)) if losses else None)
            log["moves_per_game"].append(float(np.mean(lengths)))
            log["value_start"].append(float(net.forward(start_x)[0][0, 0]))
            line = []
            for name, opp in opponents:
                res = match(agent, opp, games=EVAL_GAMES if name != "minimax4" else EVAL_GAMES // 2)
                log[f"win_vs_{name}"].append(res["win"]); log[f"loss_vs_{name}"].append(res["loss"])
                line.append(f"vs {name} {res['win']:4.0%}/{res['loss']:4.0%}")
            losses, lengths = [], []
            if checkpoint:
                tmp = checkpoint.replace(".npz", ".tmp.npz")
                net.save(tmp, game=ep + 1)
                os.replace(tmp, checkpoint)
            if verbose:
                print(f"game {ep+1:6d} | eps {eps:.2f} | loss {log['loss'][-1] or 0:.4f} "
                      f"| {log['moves_per_game'][-1]:5.1f} moves/game | win/loss {' | '.join(line)} "
                      f"| {time.time()-t0:5.0f}s", flush=True)
    return net, log


def config(games):
    return {"games": games, "features": N_FEAT, "hidden": HIDDEN, "leak": LEAK, "lr": LR, "batch": BATCH,
            "buffer": BUFFER, "warmup": WARMUP, "train_every": TRAIN_EVERY, "target_sync": TARGET_SYNC,
            "eps_start": EPS_START, "eps_end": EPS_END, "eps_decay_frac": EPS_DECAY_FRAC, "win_bonus": WIN_BONUS,
            "teacher_frac": TEACHER_FRAC, "teachers": ["greedy", "minimax2", "search 0.03s"],
            "eval_every": EVAL_EVERY, "eval_games": EVAL_GAMES, "seed": SEED}


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    os.makedirs("models", exist_ok=True)
    print(f"Value network: {games:,} self-play games, {N_FEAT} -> {HIDDEN} -> 1\n", flush=True)
    t0 = time.time()
    net, log = train(games, checkpoint="models/value_checkpoint.npz")
    net.save(MODEL)
    np.savez("models/value_training_log.npz", **{k: np.array(v, dtype=float) for k, v in log.items()})
    with open("models/value_config.json", "w") as f:
        json.dump(config(games) | {"train_seconds": round(time.time() - t0)}, f, indent=2)
    print(f"\nSaved {MODEL}, value_training_log.npz and value_config.json")

    print("\nFinal evaluation of the value network alone (1 move ahead):")
    agent = greedy_value_agent(net)
    results = {}
    for name, opp in [("random", random_agent), ("greedy", greedy_agent), ("minimax2", minimax_agent(2)),
                      ("minimax4", minimax_agent(4))]:
        n = 200 if name != "minimax4" else 100
        r = match(agent, opp, games=n)
        results[name] = r | {"games": n}
        print(f"  value vs {name:9s}: win {r['win']:4.0%}  draw {r['draw']:4.0%}  loss {r['loss']:4.0%}")
    with open("models/value_eval.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
