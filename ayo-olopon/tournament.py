"""
Round-robin tournament: every pair of players plays N games, swapping who starts.
Games run in parallel on all CPU cores. Results go to models/tournament.json (read by the app).

usage:  python tournament.py                                  # all available players, 20 games a pair
        python tournament.py search dqn minimax4 --games 40 --seconds 0.5
"""
import argparse
import itertools
import json
import os
import random
import time
from multiprocessing import Pool

from agents import play
from players import available, make, ROOT


def one_game(args):
    a, b, a_first, seconds, seed = args
    random.seed(seed)
    pa, pb = make(a, seconds), make(b, seconds)
    g = play(pa, pb) if a_first else play(pb, pa)
    a_side = 0 if a_first else 1
    return a, b, g.winner == a_side, g.winner == -1, g.scores[a_side], g.scores[1 - a_side]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("players", nargs="*")
    ap.add_argument("--games", type=int, default=20, help="games per pair")
    ap.add_argument("--seconds", type=float, default=0.5, help="thinking time per move for search players")
    ap.add_argument("--out", default=str(ROOT / "models" / "tournament.json"))
    args = ap.parse_args()
    names = args.players or available()

    jobs = [(a, b, i % 2 == 0, args.seconds, hash((a, b, i)) & 0xFFFFFF)
            for a, b in itertools.combinations(names, 2) for i in range(args.games)]
    print(f"{len(names)} players, {len(jobs)} games, {args.seconds}s per move for search players, "
          f"{os.cpu_count()} cores\n", flush=True)
    t0 = time.time()
    table = {}
    with Pool() as pool:
        for a, b, won, draw, sa, sb in pool.imap_unordered(one_game, jobs):
            r = table.setdefault((a, b), {"player": a, "opponent": b, "w": 0, "d": 0, "l": 0, "seeds": 0, "opp_seeds": 0, "games": 0})
            r["w"] += won; r["d"] += draw; r["l"] += not (won or draw)
            r["seeds"] += sa; r["opp_seeds"] += sb; r["games"] += 1
    results = []
    for (a, b), r in table.items():
        n = r["games"]
        results.append({"player": a, "opponent": b, "win": r["w"] / n, "draw": r["d"] / n, "loss": r["l"] / n,
                        "seeds": r["seeds"] / n, "opp_seeds": r["opp_seeds"] / n, "games": n})
        print(f"{a:13s} vs {b:13s}: win {r['w'] / n:4.0%}  draw {r['d'] / n:4.0%}  loss {r['l'] / n:4.0%}"
              f"  | seeds {r['seeds'] / n:4.1f} - {r['opp_seeds'] / n:4.1f}")

    # overall score: win = 1, draw = 0.5, averaged over all of a player's games
    score = {n: [0.0, 0] for n in names}
    for r in results:
        score[r["player"]][0] += (r["win"] + r["draw"] / 2) * r["games"]; score[r["player"]][1] += r["games"]
        score[r["opponent"]][0] += (r["loss"] + r["draw"] / 2) * r["games"]; score[r["opponent"]][1] += r["games"]
    ranking = sorted(({"player": n, "score": s / max(1, g), "games": g} for n, (s, g) in score.items()),
                     key=lambda r: -r["score"])
    print("\nRanking (win = 1, draw = ½):")
    for i, r in enumerate(ranking, 1):
        print(f"  {i}. {r['player']:13s} {r['score']:5.1%} of points over {r['games']} games")
    with open(args.out, "w") as f:
        json.dump({"seconds": args.seconds, "games_per_pair": args.games, "results": results, "ranking": ranking}, f, indent=2)
    print(f"\nsaved {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
