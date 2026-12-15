"""
Every player in one place, by name. Used by play.py, tournament.py and the app.

  random, greedy, minimax2, minimax4      the original baselines (agents.py)
  dqn                                     the self-play DQN (dqn.py)
  search                                  deep alpha-beta search, scores leaves by captured seeds (search.py)
  value                                   the value network alone, looking one move ahead (value.py)
  search+value                            deep search that scores leaves with the value network
"""
from pathlib import Path

from agents import random_agent, greedy_agent, minimax_agent

ROOT = Path(__file__).resolve().parent
SEARCH_SECONDS = 1.0

DESCRIPTIONS = {
    "random": "Random",
    "greedy": "Greedy (biggest capture now)",
    "minimax2": "Minimax, 2 moves ahead",
    "minimax4": "Minimax, 4 moves ahead",
    "dqn": "DQN (learned by self-play)",
    "search": "Deep search (~10 moves ahead)",
    "value": "Value network (learned, 1 move ahead)",
    "search+value": "Deep search + value network (strongest)",
}


def available():
    names = ["random", "greedy", "minimax2", "minimax4", "search"]
    if (ROOT / "models" / "dqn.npz").exists():
        names.insert(4, "dqn")
    if (ROOT / "models" / "value.npz").exists():
        names += ["value", "search+value"]
    return names


def make(name, seconds=SEARCH_SECONDS, info=None):
    if name == "random":
        return random_agent
    if name == "greedy":
        return greedy_agent
    if name.startswith("minimax"):
        return minimax_agent(int(name[7:]))
    if name == "dqn":
        from dqn import MLP, dqn_agent
        return dqn_agent(MLP.load(ROOT / "models" / "dqn.npz"))
    if name == "search":
        from search import search_agent
        return search_agent(seconds, info=info, name="search")
    if name == "value":
        import value
        return value.greedy_value_agent(value.load())
    if name == "search+value":
        import value
        from search import search_agent
        return search_agent(seconds, evaluate=value.leaf_evaluator(value.load()), info=info, name="search+value")
    raise ValueError(f"unknown player {name!r}")
