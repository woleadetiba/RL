"""
Fast, deep game-tree search for Ayo.

agents.py's minimax is written for clarity: it copies Game objects and searches to a fixed depth.
This version is built for strength:

  * positions are small tuples, so copying and hashing them is cheap
  * alpha-beta pruning with good move ordering (the previous best move first, then captures)
  * a transposition table: the same position reached by different move orders is searched once
  * iterative deepening: search 1 move ahead, then 2, 3, ... until the time budget runs out,
    so it always has an answer and uses whatever time it is given
  * a pluggable leaf evaluation: plain captured-seed difference, or a learned value network

The rules come from ayo.py (same sow() and capture_pits()), and test_search.py checks that
this engine and the Ayo class agree move for move on thousands of random games.
"""
import random
import time

from ayo import Ayo, PITS, N, WIN, NO_CAPTURE_LIMIT, sow, capture_pits

WIN_VALUE = 1000.0


# ------------------------------------------------------------------ positions as tuples
# A position is (board, scores, to_move, quiet) with board a 12-tuple and scores a 2-tuple.
# `done` positions have to_move = -1 - winner_code so they are never expanded.

def from_game(g):
    return (tuple(g.board), tuple(g.scores), g.to_move, g.moves_since_capture)


def to_game(pos):
    board, scores, p, quiet = pos
    g = Ayo(list(board), p, scores)
    g.moves_since_capture = quiet
    return g


def legal(board, p):
    base = PITS * p
    moves = [i for i in range(PITS) if board[base + i]]
    other = PITS * (1 - p)
    if not any(board[other:other + PITS]):
        moves = [i for i in moves if board[base + i] >= PITS - i]
    return moves


def play(pos, a):
    """Play action a. Returns (new position, seeds captured, finished?)."""
    board, scores, p, quiet = pos
    b = list(board)
    last = sow(b, PITS * p + a)
    pits = capture_pits(b, last, p)
    gained = 0
    for i in pits:
        gained += b[i]
        b[i] = 0
    s = list(scores)
    s[p] += gained
    quiet = 0 if gained else quiet + 1
    q = 1 - p
    if s[0] >= WIN or s[1] >= WIN:
        return (tuple(b), tuple(s), q, quiet), gained, True
    if quiet >= NO_CAPTURE_LIMIT or not legal(b, q):
        s[0] += sum(b[:PITS]); s[1] += sum(b[PITS:])
        return ((0,) * N, tuple(s), q, quiet), gained, True
    return (tuple(b), tuple(s), q, quiet), gained, False


def final_value(pos):
    """Value of a finished game for the player who would move next."""
    _, s, p, _ = pos
    diff = s[p] - s[1 - p]
    return diff + (WIN_VALUE if diff > 0 else -WIN_VALUE if diff < 0 else 0.0)


def seed_eval(pos):
    """Leaf value for the player to move: captured-seed lead."""
    _, s, p, _ = pos
    return float(s[p] - s[1 - p])


# ------------------------------------------------------------------ the search
class TimeUp(Exception):
    pass


class Searcher:
    """Alpha-beta negamax with a transposition table and iterative deepening."""

    EXACT, LOWER, UPPER = 0, 1, 2

    def __init__(self, evaluate=seed_eval, tt_size=2_000_000):
        self.evaluate = evaluate
        self.tt = {}
        self.tt_size = tt_size
        self.nodes = 0
        self.deadline = None

    def _key(self, pos, depth):
        board, s, p, quiet = pos
        # the no-capture counter only matters when the limit is within reach of this search
        return board, s, p, quiet if quiet + depth >= NO_CAPTURE_LIMIT else -1

    def negamax(self, pos, depth, alpha, beta):
        self.nodes += 1
        if self.deadline and (self.nodes & 1023) == 0 and time.perf_counter() > self.deadline:
            raise TimeUp
        if depth == 0:
            return self.evaluate(pos), None
        key = self._key(pos, depth)
        hit = self.tt.get(key)
        tt_move = None
        if hit:
            d, v, flag, tt_move = hit
            if d >= depth:
                if flag == self.EXACT:
                    return v, tt_move
                if flag == self.LOWER and v >= beta:
                    return v, tt_move
                if flag == self.UPPER and v <= alpha:
                    return v, tt_move
        a0 = alpha
        children = []
        for a in legal(pos[0], pos[2]):
            child, gained, done = play(pos, a)
            children.append((a, child, gained, done))
        # move ordering: remembered best move first, then bigger captures
        children.sort(key=lambda c: (c[0] != tt_move, -c[2]))
        best, best_move = -float("inf"), None
        for a, child, gained, done in children:
            if done:
                v = -final_value(child)
            else:
                v = -self.negamax(child, depth - 1, -beta, -alpha)[0]
            if v > best:
                best, best_move = v, a
            if v > alpha:
                alpha = v
            if alpha >= beta:
                break
        flag = self.UPPER if best <= a0 else self.LOWER if best >= beta else self.EXACT
        if len(self.tt) > self.tt_size:
            self.tt.clear()
        self.tt[key] = (depth, best, flag, best_move)
        return best, best_move

    def root(self, pos, depth):
        """Score every root move at this depth (full window, so ties are real ties)."""
        scores = {}
        for a in legal(pos[0], pos[2]):
            child, _, done = play(pos, a)
            scores[a] = -final_value(child) if done else -self.negamax(child, depth - 1, -float("inf"), float("inf"))[0]
        return scores

    def search(self, pos, seconds=1.0, max_depth=30, min_depth=1):
        """Iterative deepening. Returns (best move, its value, depth completed, scores per move)."""
        self.nodes = 0
        start = time.perf_counter()
        self.deadline = None
        best = None
        depth = 0
        for d in range(1, max_depth + 1):
            self.deadline = None if d <= min_depth else start + seconds
            try:
                scores = self.root(pos, d)
            except TimeUp:
                break
            best, depth = scores, d
            if time.perf_counter() - start > seconds * 0.45:
                break        # the next depth would take ~3-5x longer: not enough time left
            if max(abs(v) for v in scores.values()) >= WIN_VALUE:
                break        # a forced result is already known
        self.deadline = None
        top = max(best.values())
        return [a for a, v in best.items() if v == top], top, depth, best


def search_agent(seconds=1.0, evaluate=seed_eval, max_depth=30, rng=random, name=None, info=None):
    """An agent for play()/match(): searches for `seconds` per move. If info is a dict, the last
    search's depth and node count are written into it."""
    s = Searcher(evaluate)

    def agent(game):
        moves, value, depth, _ = s.search(from_game(game), seconds, max_depth)
        if info is not None:
            info.update(depth=depth, nodes=s.nodes, value=value)
        return rng.choice(moves)
    agent.__name__ = name or f"search{seconds}s"
    return agent


if __name__ == "__main__":
    pos = from_game(Ayo())
    s = Searcher()
    for secs in (0.1, 0.5, 1.0, 2.0):
        s.tt.clear()
        t = time.perf_counter()
        moves, v, d, _ = s.search(pos, secs)
        print(f"{secs:4.1f}s budget: depth {d:2d}, {s.nodes:8,} nodes, {time.perf_counter() - t:5.2f}s, best pits {[m + 1 for m in moves]}, value {v}")
