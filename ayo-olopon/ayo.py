"""
Ayo Olopon: the game engine.

Board: 12 pits, numbered 0..11 counter-clockwise.
    Player 0 owns pits 0..5 (bottom row, left to right).
    Player 1 owns pits 6..11 (top row, right to left).

        11  10   9   8   7   6      <- player 1
         0   1   2   3   4   5      <- player 0

Rules (as played by the project owner):
  * 4 seeds in each pit, 48 in total. 25 or more captured wins.
  * A move: pick up every seed in one of your non-empty pits and sow them
    counter-clockwise, one per pit. A lap of 12+ seeds skips the starting pit.
  * Capture: if the last seed lands in an opponent's pit and makes it exactly
    2 or 3, take it, then keep stepping backwards through the opponent's pits,
    taking each one that holds 2 or 3, until the chain breaks.
  * Grand slam: a move that would capture every seed on the opponent's side
    may be played, but captures nothing.
  * Starvation: if the opponent's side is empty you must play a move that
    gives them seeds, if one exists.
  * End: someone reaches 25, or the player to move has no legal move (they
    must feed the opponent and cannot), or NO_CAPTURE_LIMIT moves pass without
    a capture (seeds circling forever). In the last two cases each player
    keeps the seeds on their own side.

Plain Python lists are used for the board: for 12 small numbers they are much
faster than numpy, which matters for minimax search and for training.
"""
import numpy as np

PITS = 6                 # pits per player
N = 2 * PITS             # pits on the board
SEEDS = 4                # seeds per pit at the start
TOTAL = N * SEEDS        # 48
WIN = TOTAL // 2 + 1     # 25
NO_CAPTURE_LIMIT = 100   # moves without a capture before the game is called


def side(player):
    """Board indices owned by player (0 or 1)."""
    return range(PITS * player, PITS * player + PITS)


class Ayo:
    def __init__(self, board=None, to_move=0, scores=(0, 0)):
        self.board = list(board) if board is not None else [SEEDS] * N
        self.scores = list(scores)
        self.to_move = to_move
        self.moves_since_capture = 0
        self.done = False
        self.winner = None          # 0, 1, or -1 for a draw (set when done)
        self._check_end()

    def copy(self):
        g = Ayo.__new__(Ayo)
        g.board, g.scores = self.board[:], self.scores[:]
        g.to_move, g.moves_since_capture = self.to_move, self.moves_since_capture
        g.done, g.winner = self.done, self.winner
        return g

    # ------------------------------------------------------------ rules
    def side_seeds(self, player):
        b = PITS * player
        return sum(self.board[b:b + PITS])

    def legal_actions(self):
        """Actions are 0..5: which of the mover's own pits to sow, counted counter-clockwise."""
        if self.done:
            return []
        base = PITS * self.to_move
        moves = [i for i in range(PITS) if self.board[base + i] > 0]
        if self.side_seeds(1 - self.to_move) == 0:
            # starvation rule: only moves that reach the opponent's first pit (6 - i steps away)
            moves = [i for i in moves if self.board[base + i] >= PITS - i]
        return moves

    def legal_mask(self):
        mask = np.zeros(PITS, bool)
        mask[self.legal_actions()] = True
        return mask

    def step(self, action):
        """Play an action for the player to move. Returns the number of seeds captured."""
        if action not in self.legal_actions():
            raise ValueError(f"illegal action {action} (legal: {self.legal_actions()})")
        p = self.to_move
        src = PITS * p + action
        last = sow(self.board, src)
        pits = capture_pits(self.board, last, p)
        gained = sum(self.board[i] for i in pits)
        for i in pits:
            self.board[i] = 0
        self.scores[p] += gained
        self.moves_since_capture = 0 if gained else self.moves_since_capture + 1
        self.to_move = 1 - p
        self._check_end()
        return gained

    def _check_end(self):
        if self.done:
            return
        if max(self.scores) >= WIN:
            self.done = True
        elif not self.legal_actions() or self.moves_since_capture >= NO_CAPTURE_LIMIT:
            # each player keeps the seeds on their own side
            for p in (0, 1):
                self.scores[p] += self.side_seeds(p)
            self.board = [0] * N
            self.done = True
        if self.done:
            a, b = self.scores
            self.winner = 0 if a > b else 1 if b > a else -1

    # ------------------------------------------------------------ display
    def __str__(self):
        cells = lambda idxs: "".join(f"{self.board[i]:4d}" for i in idxs)
        labels = lambda nums: "".join(f"{'#' + str(k + 1):>4}" for k in nums)
        return (f"P1 captured {self.scores[1]}\n"
                f"   pit {labels(reversed(range(PITS)))}\n"
                f"  P1   {cells(reversed(side(1)))}\n"
                f"  P0   {cells(side(0))}\n"
                f"   pit {labels(range(PITS))}\n"
                f"P0 captured {self.scores[0]}   (P{self.to_move} to move)")


def sow(board, src, path=None):
    """Sow the seeds of board[src] counter-clockwise, skipping src on a full lap.
    Changes board in place and returns the index of the pit that got the last seed.
    If a list is given as path, the pits are appended to it in the order they got a seed."""
    seeds, board[src], pos = board[src], 0, src
    while seeds:
        pos = (pos + 1) % N
        if pos == src:
            continue
        board[pos] += 1
        seeds -= 1
        if path is not None:
            path.append(pos)
    return pos


def capture_pits(board, last, player):
    """Pits captured when player's last seed landed in `last` (board already sown)."""
    lo = PITS * (1 - player)
    pits, pos = [], last
    while lo <= pos < lo + PITS and board[pos] in (2, 3):
        pits.append(pos)
        pos -= 1
    if pits and sum(board[i] for i in pits) == sum(board[lo:lo + PITS]):
        return []                      # grand slam: would take everything, so take nothing
    return pits
