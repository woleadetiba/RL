"""
Self-play DQN for Ayo, written in plain numpy (same network code as the bike project).

Two-player twist: one network plays both sides. The board is always shown from
the point of view of the player to move ("my pits, then your pits"), so the same
Q(s, a) works for either player.

Because the game is zero-sum and players alternate, the opponent's best value is
my worst. So the Q-learning target becomes a *negamax* target:

    target = r - Q_target(s', best a')       (game not over)
    target = r                               (game over)

where r is my reward for this move and s' is the position the *opponent* now faces.

Training mixes pure self-play with games against a fixed "teacher" (greedy or
minimax2), so the agent also sees strong, punishing replies.

Reward for a move = (my captures - their captures) / 24, which at the end of the
game includes the seeds each side keeps, plus +1 for a win and -1 for a loss.
Summed over a game, my rewards minus theirs = final seed difference / 24 + result.

usage:  python dqn.py                 # train 20,000 self-play games
        python dqn.py 5000            # shorter run
"""
import json
import os
import sys
import time
import random
import numpy as np

from ayo import Ayo, PITS, WIN, NO_CAPTURE_LIMIT
from agents import random_agent, greedy_agent, minimax_agent, match

HIDDEN = [128, 128]
LR = 5e-4
BATCH = 64
BUFFER = 200_000
WARMUP = 5_000
TRAIN_EVERY = 4            # moves between gradient steps
TARGET_SYNC = 1_000        # gradient steps between target-network refreshes
EPS_START, EPS_END, EPS_DECAY_FRAC = 1.0, 0.05, 0.5
WIN_BONUS = 1.0
TEACHER_FRAC = 0.3         # share of games where one side is played by greedy or minimax2
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", 1_000))        # games
EVAL_GAMES = 100
SEED = 0
N_FEAT = 2 * PITS * 3 + 3


# ---------------------------------------------------------------- the network
class MLP:
    """Fully connected net: input -> ReLU layers -> one output per action. Adam optimiser."""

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
        grads = [None] * len(self.params)
        g = grad_out
        for k in reversed(range(len(self.params) // 2)):
            W = self.params[2 * k]
            grads[2 * k] = acts[k].T @ g
            grads[2 * k + 1] = g.sum(0)
            if k > 0:
                g = (g @ W.T) * (acts[k] > 0)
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


# ---------------------------------------------------------------- what the network sees
def features(game):
    """From the mover's point of view: my 6 pits then their 6 pits, each as
         count / 12,  [count == 1 or 2]  (capturable after one more seed),  [count == 0],
    then my captured seeds / 25, theirs / 25, and how close the no-capture limit is."""
    p = game.to_move
    b = PITS * p
    pits = np.array(game.board[b:b + PITS] + game.board[PITS - b:2 * PITS - b], float)
    return np.concatenate([pits / 12, (pits == 1) | (pits == 2), pits == 0,
                           [game.scores[p] / WIN, game.scores[1 - p] / WIN,
                            game.moves_since_capture / NO_CAPTURE_LIMIT]])


def masked_argmax(q, mask):
    return int(np.argmax(np.where(mask, q, -np.inf)))


def dqn_agent(net):
    def agent(game):
        return masked_argmax(net.forward(features(game)[None])[0][0], game.legal_mask())
    agent.__name__ = "dqn"
    return agent


# ---------------------------------------------------------------- training
def train(games, seed=SEED, verbose=True, checkpoint=None):
    rng = np.random.default_rng(seed)
    random.seed(seed)
    net = MLP([N_FEAT, *HIDDEN, PITS], seed=seed)
    target = MLP([N_FEAT, *HIDDEN, PITS], seed=seed)
    target.copy_from(net)

    S = np.zeros((BUFFER, N_FEAT), np.float32); S2 = np.zeros((BUFFER, N_FEAT), np.float32)
    A = np.zeros(BUFFER, int); R = np.zeros(BUFFER); D = np.zeros(BUFFER)
    M2 = np.ones((BUFFER, PITS), bool)
    size = ptr = moves = updates = 0

    opponents = [("random", random_agent), ("greedy", greedy_agent), ("minimax2", minimax_agent(2))]
    teachers = [greedy_agent, minimax_agent(2)]
    log = {"game": [], "epsilon": [], "loss": [], "moves_per_game": []}
    for name, _ in opponents:
        log[f"win_vs_{name}"] = []
        log[f"loss_vs_{name}"] = []
    losses, lengths = [], []
    t0 = time.time()

    for ep in range(games):
        eps = max(EPS_END, EPS_START - (EPS_START - EPS_END) * ep / (EPS_DECAY_FRAC * games))
        g = Ayo()
        x = features(g)
        n = 0
        # Some games: one side is a fixed "teacher" opponent. Its moves are stored and learned
        # from too: Q-learning is off-policy, so it can learn from moves it didn't choose.
        teacher_side, teacher = -1, None
        if rng.random() < TEACHER_FRAC:
            teacher_side = int(rng.integers(2))
            teacher = teachers[int(rng.integers(len(teachers)))]
        while not g.done:
            p = g.to_move
            mask = g.legal_mask()
            if p == teacher_side:
                a = teacher(g)
            elif rng.random() < eps:
                a = int(rng.choice(np.flatnonzero(mask)))
            else:
                a = masked_argmax(net.forward(x[None])[0][0], mask)
            before = g.scores[p] - g.scores[1 - p]
            g.step(a)
            r = (g.scores[p] - g.scores[1 - p] - before) / 24
            if g.done:
                r += WIN_BONUS * (1 if g.winner == p else -1 if g.winner == 1 - p else 0)
            x2 = features(g)
            S[ptr], A[ptr], R[ptr], S2[ptr], D[ptr] = x, a, r, x2, g.done
            M2[ptr] = g.legal_mask() if not g.done else True
            ptr = (ptr + 1) % BUFFER; size = min(size + 1, BUFFER)
            x, moves, n = x2, moves + 1, n + 1

            if size >= WARMUP and moves % TRAIN_EVERY == 0:
                idx = rng.integers(0, size, BATCH)
                # Double DQN, negamax style: online net picks the opponent's best reply,
                # target net scores it, and it counts against me.
                a_next = np.argmax(np.where(M2[idx], net.forward(S2[idx])[0], -np.inf), axis=1)
                q_next = target.forward(S2[idx])[0][np.arange(BATCH), a_next]
                y = R[idx] - (1 - D[idx]) * q_next

                q, acts = net.forward(S[idx])
                err = q[np.arange(BATCH), A[idx]] - y
                grad_q = np.zeros_like(q)
                grad_q[np.arange(BATCH), A[idx]] = np.clip(err, -1, 1) / BATCH   # Huber loss
                net.adam_step(net.backward(acts, grad_q), LR)
                losses.append(float(np.mean(np.where(np.abs(err) < 1, 0.5 * err**2, np.abs(err) - 0.5))))
                updates += 1
                if updates % TARGET_SYNC == 0:
                    target.copy_from(net)
        lengths.append(n)

        if (ep + 1) % EVAL_EVERY == 0:
            agent = dqn_agent(net)
            log["game"].append(ep + 1); log["epsilon"].append(eps)
            log["loss"].append(np.mean(losses) if losses else np.nan)
            log["moves_per_game"].append(np.mean(lengths))
            line = []
            for name, opp in opponents:
                res = match(agent, opp, games=EVAL_GAMES)
                log[f"win_vs_{name}"].append(res["win"]); log[f"loss_vs_{name}"].append(res["loss"])
                line.append(f"vs {name} {res['win']:4.0%}/{res['loss']:4.0%}")
            losses, lengths = [], []
            if checkpoint:
                tmp = str(checkpoint).replace(".npz", ".tmp.npz")
                net.save(tmp, game=ep + 1)
                os.replace(tmp, checkpoint)
            if verbose:
                print(f"game {ep+1:6d} | eps {eps:.2f} | loss {log['loss'][-1]:.4f} "
                      f"| {log['moves_per_game'][-1]:5.1f} moves/game | win/loss {' | '.join(line)} "
                      f"| {time.time()-t0:5.0f}s", flush=True)
    return net, {k: np.array(v) for k, v in log.items()}


def config(games):
    """The settings a model was trained with (saved next to it for the app)."""
    return {"games": games, "features": N_FEAT, "hidden": HIDDEN, "actions": PITS, "lr": LR,
            "batch": BATCH, "buffer": BUFFER, "warmup": WARMUP, "train_every": TRAIN_EVERY,
            "target_sync": TARGET_SYNC, "eps_start": EPS_START, "eps_end": EPS_END,
            "eps_decay_frac": EPS_DECAY_FRAC, "win_bonus": WIN_BONUS, "teacher_frac": TEACHER_FRAC,
            "eval_every": EVAL_EVERY, "eval_games": EVAL_GAMES, "seed": SEED}


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
    os.makedirs("models", exist_ok=True)
    print(f"Self-play DQN: {games:,} games, network {N_FEAT} -> {HIDDEN} -> {PITS}\n")
    t0 = time.time()
    net, log = train(games, checkpoint="models/dqn_checkpoint.npz")
    net.save("models/dqn.npz")
    np.savez("models/dqn_training_log.npz", **log)
    cfg = config(games) | {"train_seconds": round(time.time() - t0)}
    with open("models/dqn_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    print("\nSaved models/dqn.npz, dqn_training_log.npz and dqn_config.json")

    print("\nFinal evaluation (400 games each, alternating who starts):")
    agent = dqn_agent(net)
    results = {}
    for name, opp in [("random", random_agent), ("greedy", greedy_agent),
                      ("minimax2", minimax_agent(2)), ("minimax4", minimax_agent(4))]:
        n = 400 if name != "minimax4" else 100
        r = match(agent, opp, games=n)
        results[name] = r | {"games": n}
        print(f"  DQN vs {name:9s}: win {r['win']:4.0%}  draw {r['draw']:4.0%}  loss {r['loss']:4.0%}"
              f"  | avg seeds {r['seeds']:4.1f}")
    with open("models/dqn_eval.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
