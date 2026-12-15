"""The fast search engine must follow exactly the same rules as ayo.py.   run: python -m unittest test_search"""
import random
import unittest

from ayo import Ayo
from agents import negamax
from search import from_game, legal, play, Searcher


class TestSearchEngine(unittest.TestCase):
    def test_same_rules_as_ayo(self):
        rng = random.Random(1)
        for _ in range(2000):
            g = Ayo()
            pos = from_game(g)
            while not g.done:
                self.assertEqual(legal(pos[0], pos[2]), g.legal_actions())
                a = rng.choice(g.legal_actions())
                gained_g = g.step(a)
                pos, gained, done = play(pos, a)
                self.assertEqual(gained, gained_g)
                self.assertEqual(done, g.done)
                self.assertEqual(list(pos[1]), g.scores)
                if not done:
                    self.assertEqual(list(pos[0]), g.board)
                    self.assertEqual(pos[2], g.to_move)

    def test_alpha_beta_matches_plain_minimax(self):
        # with the transposition table and pruning, root values must equal plain negamax
        rng = random.Random(2)
        for _ in range(25):
            g = Ayo()
            for _ in range(rng.randint(0, 30)):
                if g.done:
                    break
                g.step(rng.choice(g.legal_actions()))
            if g.done:
                continue
            for depth in (1, 2, 3, 4):
                scores = Searcher().root(from_game(g), depth)
                for a, v in scores.items():
                    child = g.copy(); child.step(a)
                    self.assertAlmostEqual(v, -negamax(child, depth - 1), msg=f"depth {depth} move {a}")


if __name__ == "__main__":
    unittest.main()
