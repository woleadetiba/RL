"""
Play Ayo against a computer opponent in the terminal.

usage:  python play.py                 # you vs the trained DQN (models/dqn.npz), you start
        python play.py minimax4        # you vs minimax search, depth 4
        python play.py greedy --second # any player from players.py; --second lets it start
        python play.py search+value    # the strongest player
        python play.py dqn minimax4    # watch two computer players

You are P0 (bottom row). Type the pit number 1-6 to sow, counted left to right
along your row, the direction the seeds travel.
"""
import sys

from ayo import Ayo


def make_agent(name):
    import players
    if name not in players.available():
        raise SystemExit(f"unknown player {name!r}: choose from {', '.join(players.available())}")
    return players.make(name)


def human(game):
    legal = game.legal_actions()
    while True:
        raw = input(f"Your move, pit {[a + 1 for a in legal]}: ").strip()
        if raw in ("q", "quit"):
            raise SystemExit
        if raw.isdigit() and int(raw) - 1 in legal:
            return int(raw) - 1
        print("  not a legal pit" + ("  (your opponent is empty: you must give them seeds)"
                                     if game.side_seeds(1 - game.to_move) == 0 else ""))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    names = args or ["dqn"]
    if len(names) == 1:
        players = [("You", human), (names[0], make_agent(names[0]))]
        if "--second" in sys.argv:
            players.reverse()
    else:
        players = [(n, make_agent(n)) for n in names[:2]]

    g = Ayo()
    print(f"P0 = {players[0][0]}, P1 = {players[1][0]}\n")
    while not g.done:
        print(g, "\n")
        name, agent = players[g.to_move]
        a = agent(g)
        gained = g.step(a)
        print(f"{name} (P{1 - g.to_move}) sows pit {a + 1}" + (f" and captures {gained}!" if gained else "") + "\n")
    print(g)
    result = "draw" if g.winner == -1 else f"{players[g.winner][0]} wins"
    print(f"\nGame over: {g.scores[0]} - {g.scores[1]}, {result}.")


if __name__ == "__main__":
    main()
