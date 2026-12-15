"""Rule tests for the Ayo engine.   run:  python -m unittest test_ayo -v"""
import random
import unittest

from ayo import Ayo, TOTAL, NO_CAPTURE_LIMIT


def board(p0, p1):
    """Build a board from player 0's pits (0..5) and player 1's pits (6..11)."""
    return list(p0) + list(p1)


class TestRules(unittest.TestCase):
    def test_start(self):
        g = Ayo()
        self.assertEqual(sum(g.board), TOTAL)
        self.assertEqual(g.legal_actions(), [0, 1, 2, 3, 4, 5])

    def test_simple_sow_no_capture(self):
        g = Ayo()
        self.assertEqual(g.step(4), 0)                  # 4 seeds from pit 4 -> pits 5,6,7,8
        self.assertEqual(g.board, [4, 4, 4, 4, 0, 5, 5, 5, 5, 4, 4, 4])
        self.assertEqual(g.to_move, 1)

    def test_chain_capture(self):
        # the worked example: sow 4 from pit 4; opp pits 6,7,8 become 2,3,2 -> all captured (7)
        g = Ayo(board(p0=[1, 0, 0, 0, 4, 0], p1=[1, 2, 1, 0, 0, 5]))
        self.assertEqual(g.step(4), 7)
        self.assertEqual(g.board, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 5])
        self.assertEqual(g.scores, [7, 0])

    def test_chain_breaks(self):
        # last seed makes pit 8 = 2, pit 7 becomes 5 -> chain stops, pit 6 (=2) is not taken
        g = Ayo(board(p0=[1, 0, 0, 0, 4, 0], p1=[1, 4, 1, 0, 0, 5]))
        self.assertEqual(g.step(4), 2)
        self.assertEqual(g.board[6:9], [2, 5, 0])

    def test_only_last_pit_triggers(self):
        # pit 6 becomes 2 but the last seed lands in pit 7 making 4 -> no capture at all
        g = Ayo(board(p0=[1, 0, 0, 0, 0, 2], p1=[1, 3, 0, 0, 0, 5]))
        self.assertEqual(g.step(5), 0)

    def test_no_capture_on_own_side(self):
        # player 0 sows from pit 0 into own pits 1,2 making them 2 and 3: nothing captured
        g = Ayo(board(p0=[2, 1, 2, 0, 0, 0], p1=[4, 4, 4, 4, 4, 4]))
        self.assertEqual(g.step(0), 0)
        self.assertEqual(g.board[:3], [0, 2, 3])

    def test_chain_stops_at_own_side(self):
        # player 1's chain runs back from pit 1 to pit 0, then stops at the board edge (pit 11 is their own)
        g = Ayo(board(p0=[1, 2, 0, 0, 0, 5], p1=[0, 0, 0, 0, 1, 2]), to_move=1)
        self.assertEqual(g.step(5), 5)                  # pit 11 (2 seeds) -> pits 0,1 become 2,3
        self.assertEqual(g.board[:2], [0, 0])

    def test_grand_slam_captures_nothing(self):
        # same as the chain example but the opponent has nothing else: capture is cancelled
        g = Ayo(board(p0=[1, 0, 0, 0, 4, 0], p1=[1, 2, 1, 0, 0, 0]))
        self.assertEqual(g.step(4), 0)
        self.assertEqual(g.board[6:9], [2, 3, 2])
        self.assertEqual(g.scores, [0, 0])

    def test_lap_skips_origin(self):
        g = Ayo(board(p0=[12, 0, 0, 0, 0, 0], p1=[1, 1, 1, 1, 1, 1]))
        g.step(0)
        self.assertEqual(g.board[0], 0)                 # origin stays empty
        self.assertEqual(g.board[1], 2)                 # 12th seed goes to pit 1, not pit 0
        self.assertEqual(sum(g.board) + sum(g.scores), 18)

    def test_must_feed_starving_opponent(self):
        # player 1 empty; player 0's pit 0 (1 seed) can't reach, pit 4 (3 seeds) can
        g = Ayo(board(p0=[1, 0, 0, 0, 3, 0], p1=[0] * 6))
        self.assertEqual(g.legal_actions(), [4])

    def test_cannot_feed_ends_game_keep_own_side(self):
        # player 1 empty, player 0 cannot reach them -> game over, player 0 keeps their seeds
        g = Ayo(board(p0=[1, 1, 0, 0, 0, 0], p1=[0] * 6), scores=(22, 24))
        self.assertTrue(g.done)
        self.assertEqual(g.scores, [24, 24])
        self.assertEqual(g.winner, -1)

    def test_move_empties_own_side_then_opponent_must_feed(self):
        g = Ayo(board(p0=[0, 0, 0, 0, 0, 1], p1=[3, 0, 0, 0, 2, 1]), scores=(20, 22))
        g.step(5)                                       # player 0 plays their last seed
        self.assertFalse(g.done)
        self.assertEqual(g.legal_actions(), [4, 5])     # must feed: pit 6 (now 4 seeds) can't reach

    def test_win_at_25(self):
        g = Ayo(board(p0=[1, 0, 0, 0, 4, 0], p1=[1, 2, 1, 0, 0, 5]), scores=(18, 0))
        g.step(4)
        self.assertTrue(g.done)
        self.assertEqual(g.winner, 0)

    def test_no_capture_limit(self):
        g = Ayo(board(p0=[1, 0, 0, 0, 0, 0], p1=[1, 0, 0, 0, 0, 0]), scores=(23, 23))
        g.moves_since_capture = NO_CAPTURE_LIMIT - 1
        g.step(0)
        self.assertTrue(g.done)
        self.assertEqual(g.scores, [24, 24])

    def test_illegal_move_raises(self):
        g = Ayo(board(p0=[0, 4, 4, 4, 4, 4], p1=[4] * 6))
        with self.assertRaises(ValueError):
            g.step(0)

    def test_random_games_conserve_seeds(self):
        rng = random.Random(0)
        for _ in range(300):
            g = Ayo()
            while not g.done:
                g.step(rng.choice(g.legal_actions()))
                self.assertEqual(sum(g.board) + sum(g.scores), TOTAL)
            self.assertIn(g.winner, (0, 1, -1))


if __name__ == "__main__":
    unittest.main()
