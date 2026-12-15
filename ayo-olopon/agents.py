"""
Baseline opponents, and a function to play matches between any two agents.

An agent is any function  agent(game) -> action  (an int 0..5 from game.legal_actions()).

  random_agent    picks any legal move
  greedy_agent    takes the move that captures the most seeds right now (random among ties)
  minimax_agent   looks `depth` moves ahead (alpha-beta search), assuming the opponent
                  plays its best reply; scores positions by captured-seed difference

usage:  python agents.py     # round-robin between the baselines
"""
import random

from ayo import Ayo

WIN_VALUE = 1000


def random_agent(game, rng=random):
    return rng.choice(game.legal_actions())


def greedy_agent(game, rng=random):
    best, moves = -1, []
    for a in game.legal_actions():
        gained = game.copy().step(a)
        if gained > best:
            best, moves = gained, [a]
        elif gained == best:
            moves.append(a)
    return rng.choice(moves)


def _value(game):
    """Position value for the player to move: captured-seed lead, plus a big bonus for a finished game."""
    p = game.to_move
    diff = game.scores[p] - game.scores[1 - p]
    if game.done:
        return diff + (WIN_VALUE if game.winner == p else -WIN_VALUE if game.winner == 1 - p else 0)
    return diff


def negamax(game, depth, alpha=-float("inf"), beta=float("inf")):
    """Best value the player to move can force, looking `depth` moves ahead."""
    if depth == 0 or game.done:
        return _value(game)
    best = -float("inf")
    for a in game.legal_actions():
        child = game.copy()
        child.step(a)
        v = -negamax(child, depth - 1, -beta, -alpha)
        if v > best:
            best = v
        alpha = max(alpha, v)
        if alpha >= beta:
            break                       # the opponent would never allow this line
    return best


def minimax_agent(depth=4, rng=random):
    def agent(game):
        scored = []
        for a in game.legal_actions():
            child = game.copy()
            child.step(a)
            scored.append((-negamax(child, depth - 1), a))
        top = max(v for v, _ in scored)
        return rng.choice([a for v, a in scored if v == top])
    agent.__name__ = f"minimax{depth}"
    return agent


def play(agent0, agent1, game=None):
    """Play one game; returns the finished Ayo object."""
    g = game or Ayo()
    agents = (agent0, agent1)
    while not g.done:
        g.step(agents[g.to_move](g))
    return g


def match(agent_a, agent_b, games=100):
    """agent_a vs agent_b, swapping who starts every game. Returns win/draw/loss rates for agent_a
    and its average captured seeds."""
    w = d = l = seeds = 0
    for i in range(games):
        a_side = i % 2
        g = play(agent_a, agent_b) if a_side == 0 else play(agent_b, agent_a)
        seeds += g.scores[a_side]
        if g.winner == a_side:
            w += 1
        elif g.winner == -1:
            d += 1
        else:
            l += 1
    return {"win": w / games, "draw": d / games, "loss": l / games, "seeds": seeds / games}


if __name__ == "__main__":
    import json
    import time
    random.seed(0)
    results = []
    pool = [("random", random_agent), ("greedy", greedy_agent),
            ("minimax2", minimax_agent(2)), ("minimax4", minimax_agent(4))]
    for i, (na, a) in enumerate(pool):
        for nb, b in pool[i + 1:]:
            t = time.time()
            r = match(b, a, games=100)
            results.append({"player": nb, "opponent": na, **r, "games": 100})
            print(f"{nb:9s} vs {na:9s}: win {r['win']:4.0%}  draw {r['draw']:4.0%}  loss {r['loss']:4.0%}"
                  f"  | avg seeds {r['seeds']:4.1f} | {time.time() - t:4.1f}s")
    with open("models/baselines.json", "w") as f:
        json.dump(results, f, indent=2)
    print("saved models/baselines.json")
