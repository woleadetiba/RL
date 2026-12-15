# Ayo Olopon: reinforcement learning on the Yoruba seed game

A numpy-only project that teaches an agent to play **Ayo** (Ayò Ọlọ́pọ́n) by playing against itself.
It follows on from the bike-rebalancing project in `../bike-rental/`, and the DQN network code is the same.

## The rules implemented

- 2 rows × 6 pits, 4 seeds each (48 in total). **25 captured wins.**
- **Sow:** take every seed from one of your pits and drop them one per pit, counter-clockwise.
  A lap of 12 or more seeds skips the pit it started from.
- **Capture 2 or 3:** if the last seed makes an opponent's pit exactly 2 or 3, take it. Then step
  backwards through the opponent's pits, taking every pit with 2 or 3, until the chain breaks.
- **Grand slam:** a move that would take *every* seed on the opponent's side may be played, but
  captures nothing.
- **Starvation:** if the opponent's side is empty you must give them seeds if you can.
- **End:** someone reaches 25, or the player to move can't make a legal move, or 100 moves pass with
  no capture. In the last two cases **each player keeps the seeds on their own side**.

All of these are covered by `test_ayo.py`.

## Files

| File | What it is |
|---|---|
| `ayo.py` | Game engine: board, legal moves, sowing, captures, end of game |
| `test_ayo.py` | 16 rule tests (captures, chains, grand slam, starvation, laps, endings) |
| `agents.py` | Baseline opponents (random, greedy, minimax search) and `match()` for head-to-head games |
| `dqn.py` | Self-play Deep Q-Network in plain numpy (the first learned player) |
| `search.py` | Fast deep search: alpha-beta, transposition table, iterative deepening, pluggable leaf evaluation |
| `test_search.py` | Checks the search engine follows exactly the rules in `ayo.py` and matches plain minimax |
| `value.py` | Self-play value network V(position), the stronger learned player; also the leaf judge for search |
| `players.py` | Every player by name (used by the app, `play.py` and `tournament.py`) |
| `tournament.py` | Round robin between players on all CPU cores → `models/tournament.json` (the app's leaderboard) |
| `plot_training.py` | Learning curve → `figures/training.png` |
| `app/` | Browser app: `server.py` runs the rules and agents; `index.html` is the board; `learn.js`/`learn.css` are the *How it learns* tab |
| `play.py` | Play against any agent in the terminal, or watch two agents play |
| `models/` | Trained weights (`dqn.npz`, `value.npz`), training logs, settings, results |

## Play in the browser

```bash
../bike-rental/.venv/bin/python app/server.py      # then open http://localhost:8767
```

Choose an opponent (the DQN, minimax at depth 2, 4 or 6, greedy or random), choose whether you move
first, and click one of your pits on the bottom row. Each move is animated seed by seed, and captures
are highlighted. Tick **Show what the DQN thinks of your moves** to see the network's Q-value for
each of your legal moves, with its favourite in green. These values are the agent's estimate of
how well the game will go for you after that move.

The **How it learns** tab has one page per model, all working from the board you are playing:

- **DQN:**
  - the approach as a 5-step loop (see → score → act → reward → learn), with the negamax target and the stability tricks;
  - the 39 inputs the network sees for the current board;
  - a live picture of the network (39 → 128 → 128 → 6) showing which neurons fire and the strongest connections;
  - the Q-value it gives each pit;
  - every training curve (win rate against each baseline, TD loss, ε, game length, with hover values and a data table);
  - the settings used and the final results.
- **Minimax:** how the search works, plus its score for every move in the current position at depth 2 and 4, and the line of play it expects.
- **Greedy and Random:** how each one decides, their choice in the current position, and their results.

Training writes what this tab reads: `models/dqn_config.json`, `dqn_training_log.npz` and `dqn_eval.json`
from `dqn.py`, and `models/baselines.json` from `agents.py`.

The page holds no rules of its own. Every move goes through `ayo.py`, so the board you play on is
exactly the one the agent trained on. The server picks up a newly trained `models/dqn.npz`
automatically.

## Commands

These commands use the bike project's virtual environment, which already has numpy and matplotlib:

```bash
cd ayo-olopon
../bike-rental/.venv/bin/python -m unittest test_ayo -v      # check the rules
../bike-rental/.venv/bin/python agents.py                    # baselines against each other
../bike-rental/.venv/bin/python dqn.py 20000                 # train the DQN (≈15 min) → models/dqn.npz
../bike-rental/.venv/bin/python value.py 10000               # train the value network (≈40 min) → models/value.npz
../bike-rental/.venv/bin/python -m unittest test_search      # search engine agrees with the rules
../bike-rental/.venv/bin/python tournament.py --games 20     # every player against every other → leaderboard
../bike-rental/.venv/bin/python plot_training.py             # → figures/training.png
../bike-rental/.venv/bin/python play.py                      # you vs the trained DQN
../bike-rental/.venv/bin/python play.py search+value         # you vs the strongest player
../bike-rental/.venv/bin/python play.py minimax4 --second    # you vs search; it moves first
../bike-rental/.venv/bin/python play.py dqn minimax2         # watch two agents
```

## How the agent learns

**State.** The board is always shown from the point of view of the player to move: *my* 6 pits,
then *their* 6 pits. That way one network can play both sides. For each pit the network sees
the seed count, whether the pit holds 1 or 2 (so one more seed makes it capturable), and whether
it is empty. It also sees both captured totals and how close the no-capture limit is: 39 numbers in all.

**Actions.** 6 actions, one per pit. Empty pits and moves that break the starvation rule are
masked out.

**Reward.** After each move: (my captures − their captures) / 24, plus +1 for a win or −1 for a loss
at the end.

**Two-player Q-learning (negamax).** In Blackjack the dealer is part of the environment. Here the
opponent is the agent itself. Ayo is zero-sum, so the opponent's best outcome is my worst, and the
Q-learning target flips sign:

```
target = r − max_a' Q(s', a')      s' = the position my opponent now faces
target = r                          if the game ended
```

**Stability tricks.** These are the same as in the bike DQN: experience replay, a target network,
Double DQN and Huber loss.

**Teachers.** In 30% of training games, one side is played by `greedy` or `minimax2`. Q-learning is
*off-policy*, so the agent learns from those moves too, even though it didn't choose them. This
shows it strong, punishing replies that pure self-play takes a long time to discover.

## Baselines (100 games each, alternating who starts)

| | win | draw | loss |
|---|---|---|---|
| greedy vs random | 92% | 1% | 7% |
| minimax2 vs greedy | 100% | 0% | 0% |
| minimax4 vs minimax2 | 73% | 8% | 19% |

## Results

20,000 self-play games (about 14 minutes on this Mac), then evaluated greedily (ε = 0):

| DQN vs | win | draw | loss | avg seeds |
|---|---|---|---|---|
| random (400 games) | 100% | 0% | 0% | 26.8 |
| greedy (400 games) | 94% | 2% | 5% | 25.5 |
| minimax2 (400 games) | 53% | 4% | 42% | 18.8 |
| minimax4 (100 games) | 27% | 4% | 69% | 15.0 |

![training curve](figures/training.png)

- It beats random from the very start of training, and beats greedy within about 5,000 games.
- Against minimax2 it rose from 5% to around 50%. The curve is still noisy (100 games per point),
  and it levels off after about 11,000 games.
- minimax4 still beats it most of the time. Looking 4 moves ahead is hard to match with a
  one-move-ahead network. The ideas below are the natural next steps.

The full console output is in `models/train_20000.log`.

## Making it stronger: search and a value network

After people could beat every player, three things were added:

1. **Deep search** (`search.py`). This is the same minimax idea, made fast. Positions are tuples, and it adds alpha-beta with good
   move ordering, a transposition table and iterative deepening. In 1 second it looks about 10 moves ahead, where `minimax4`
   looks 4. It beat both minimax4 and the DQN in every test game.
2. **Value network** (`value.py`). It learns *V(position)* instead of *Q(position, move)*. Ayo has no dice, so the engine plays each
   move and the network only judges the result. Other changes from the DQN:
   - the learning target backs up over *all* legal moves;
   - 12 extra "threat" inputs: what each pit would capture right now;
   - stronger teachers, including a short deep search;
   - leaky ReLU.

   After 400 games it already beat minimax4 more often than the DQN did after 20,000.
3. **Search + value network.** Deep search that judges the positions at the end of each line with the value network
   (`lead + 24 × V`) instead of only counting captured seeds. This is the AlphaZero recipe in miniature: search guided by a network
   trained through self-play.

### Tournament (20 games per pair, 0.5 s per move for search players)

| Rank | Player | Points | Notes |
|---|---|---|---|
| 1 | Search + value network | **100%** | won all 140 games, including 20–0 against plain deep search |
| 2 | Deep search | 80% | lost only to Search + value network, and 6 of 20 games to the value network |
| 3 | Value network (1 move ahead) | 73% | beats Minimax (4) 90% of the time without any search |
| 4 | Minimax (4) | 53% | |
| 5 | Minimax (2) | 40% | |
| 6 | DQN | 39% | the first learned player |
| 7 | Greedy | 15% | |
| 8 | Random | 0% | |

The app's **How it learns → Leaderboard** page shows this, with a head-to-head table. The full output is in
`models/tournament.log`.

## Academic references

The published work each player is built on. The same list appears at the bottom of each page in the app's **How it learns** tab (source: `app/refs.js`).

### The game and the field

- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. [link](http://incompleteideas.net/book/the-book-2nd.html)  
  *Used here:* The standard textbook for everything learned here: Q-learning, TD learning, ε-greedy exploration, afterstates.
- Russell, S., & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.), ch. 5 “Adversarial Search and Games”. Pearson.  
  *Used here:* The standard textbook for minimax, alpha-beta pruning and evaluation functions.
- Romein, J. W., & Bal, H. E. (2003). Solving Awari with parallel retrograde analysis. *IEEE Computer*, 36(10), 26–33.  
  *Used here:* Awari (Oware) is a close cousin of Ayo. It was solved by computer: with perfect play the game is a draw.
- Zaslavsky, C. (1973). *Africa Counts: Number and Pattern in African Culture*. Prindle, Weber & Schmidt.  
  *Used here:* Describes mancala games, including Ayo, in their West African setting.
- Russ, L. (2000). *The Complete Mancala Games Book*. Marlowe & Company.  
  *Used here:* Rules of hundreds of sowing games, including the Ayo/Oware family whose rules this engine follows.

### Search + value network

- Samuel, A. L. (1959). Some studies in machine learning using the game of checkers. *IBM Journal of Research and Development*, 3(3), 210–229.  
  *Used here:* The original idea: look ahead with search, judge the end positions with a function that improves by playing itself.
- Tesauro, G. (1995). Temporal difference learning and TD-Gammon. *Communications of the ACM*, 38(3), 58–68.  
  *Used here:* A neural value network trained only by self-play reached expert backgammon, and played better with a little search on top.
- Baxter, J., Tridgell, A., & Weaver, L. (2000). Learning to play chess using temporal differences. *Machine Learning*, 40(3), 243–263.  
  *Used here:* KnightCap: a learned evaluation used inside alpha-beta search, as here.
- Veness, J., Silver, D., Uther, W., & Blair, A. (2009). Bootstrapping from game tree search. *Advances in Neural Information Processing Systems 22*.  
  *Used here:* Trains the evaluation towards values found by search, like the search teacher games used to train our value network.
- Silver, D., et al. (2016). Mastering the game of Go with deep neural networks and tree search. *Nature*, 529, 484–489. [link](https://doi.org/10.1038/nature16961)  
  *Used here:* AlphaGo: a learned value network combined with search beat a human champion.
- Silver, D., et al. (2018). A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play. *Science*, 362(6419), 1140–1144. [link](https://doi.org/10.1126/science.aar6404)  
  *Used here:* AlphaZero: the same search + self-played network recipe, with no human games. Ours is a miniature version (alpha-beta instead of Monte Carlo tree search).

### Deep search

- von Neumann, J. (1928). Zur Theorie der Gesellschaftsspiele. *Mathematische Annalen*, 100, 295–320.  
  *Used here:* The minimax theorem: in a two-player zero-sum game, each side assumes the other plays its best.
- Shannon, C. E. (1950). Programming a computer for playing chess. *Philosophical Magazine*, 41(314), 256–275.  
  *Used here:* Search a fixed number of moves ahead, then judge the positions with an evaluation function (here: seed lead).
- Knuth, D. E., & Moore, R. W. (1975). An analysis of alpha-beta pruning. *Artificial Intelligence*, 6(4), 293–326.  
  *Used here:* Alpha-beta pruning in negamax form: the same answer as full minimax while skipping most of the tree.
- Slate, D. J., & Atkin, L. R. (1977). CHESS 4.5 – The Northwestern University chess program. In P. W. Frey (Ed.), *Chess Skill in Man and Machine* (pp. 82–118). Springer.  
  *Used here:* Transposition tables and iterative deepening with a time limit, both used here.
- Korf, R. E. (1985). Depth-first iterative-deepening: An optimal admissible tree search. *Artificial Intelligence*, 27(1), 97–109.  
  *Used here:* Why searching depth 1, 2, 3, … costs little more than going straight to the last depth.
- Schaeffer, J. (1989). The history heuristic and alpha-beta search enhancements in practice. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 11(11), 1203–1212.  
  *Used here:* Move ordering (best move from the table first, then captures) makes alpha-beta prune far more.

### Value network

- Sutton, R. S. (1988). Learning to predict by the methods of temporal differences. *Machine Learning*, 3(1), 9–44.  
  *Used here:* Temporal-difference learning: update a guess about a position from the guess about the next one.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.), §6.8 “Games, Afterstates, and Other Special Cases”. MIT Press. [link](http://incompleteideas.net/book/the-book-2nd.html)  
  *Used here:* Afterstates: when a move's result is known exactly, as in Ayo, learn the value of the resulting position instead of a value per move.
- Bellman, R. (1957). *Dynamic Programming*. Princeton University Press.  
  *Used here:* The backup behind the training target: a position is worth its best move's reward plus the value of what follows.
- Tesauro, G. (1995). Temporal difference learning and TD-Gammon. *Communications of the ACM*, 38(3), 58–68.  
  *Used here:* A value network over board positions, trained by self-play: the model this player follows.
- Lin, L.-J. (1992). Self-improving reactive agents based on reinforcement learning, planning and teaching. *Machine Learning*, 8(3–4), 293–321.  
  *Used here:* Experience replay, and learning from a teacher's games, both used in training here.
- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533. [link](https://doi.org/10.1038/nature14236)  
  *Used here:* The slowly updated target network that keeps the training targets stable.
- Maas, A. L., Hannun, A. Y., & Ng, A. Y. (2013). Rectifier nonlinearities improve neural network acoustic models. *ICML Workshop on Deep Learning for Audio, Speech and Language Processing*.  
  *Used here:* Leaky ReLU, the activation in the hidden layers, which keeps neurons from going permanently silent.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*. [link](https://arxiv.org/abs/1412.6980)  
  *Used here:* The optimiser that updates the network's weights.

### DQN

- Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3–4), 279–292.  
  *Used here:* Q-learning, from Watkins's 1989 PhD thesis: learn a score for every move from the reward plus the best score afterwards.
- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533. [link](https://doi.org/10.1038/nature14236)  
  *Used here:* The DQN: a neural network in place of the Q-table, with experience replay and a target network.
- van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double Q-learning. *AAAI*. [link](https://arxiv.org/abs/1509.06461)  
  *Used here:* Double DQN: pick the next move with one network and score it with the other, which reduces overestimated values.
- Littman, M. L. (1994). Markov games as a framework for multi-agent reinforcement learning. *ICML*, 157–163.  
  *Used here:* Q-learning for two-player zero-sum games: the next state's value is from the opponent's side, hence the minus sign in our target.
- Lin, L.-J. (1992). Self-improving reactive agents based on reinforcement learning, planning and teaching. *Machine Learning*, 8(3–4), 293–321.  
  *Used here:* Experience replay, and learning from a teacher's games (the greedy and minimax games mixed into training).
- Hester, T., et al. (2018). Deep Q-learning from demonstrations. *AAAI*. [link](https://arxiv.org/abs/1704.03732)  
  *Used here:* Shows a DQN learns faster when part of its experience comes from a stronger player.
- Huber, P. J. (1964). Robust estimation of a location parameter. *Annals of Mathematical Statistics*, 35(1), 73–101.  
  *Used here:* The Huber loss, which stops a few large errors from dominating training.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*. [link](https://arxiv.org/abs/1412.6980)  
  *Used here:* The optimiser that updates the network's weights.

### Minimax

- von Neumann, J. (1928). Zur Theorie der Gesellschaftsspiele. *Mathematische Annalen*, 100, 295–320.  
  *Used here:* The minimax principle: choose the move whose worst case is best.
- Shannon, C. E. (1950). Programming a computer for playing chess. *Philosophical Magazine*, 41(314), 256–275.  
  *Used here:* Fixed-depth search with an evaluation at the end: exactly what Minimax (2) and Minimax (4) do.
- Knuth, D. E., & Moore, R. W. (1975). An analysis of alpha-beta pruning. *Artificial Intelligence*, 6(4), 293–326.  
  *Used here:* The negamax form with alpha-beta pruning used in the code.
- Russell, S., & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.), ch. 5. Pearson.  
  *Used here:* A readable textbook account of all of the above.

### Greedy

- Shannon, C. E. (1950). Programming a computer for playing chess. *Philosophical Magazine*, 41(314), 256–275.  
  *Used here:* Counting material (here: seeds captured) as a simple evaluation; greedy is that evaluation with a one-move look-ahead.
- Russell, S., & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.), ch. 3–5. Pearson.  
  *Used here:* Greedy choice as the simplest baseline, and why it falls into traps that look one move further.

### Random

- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533. [link](https://doi.org/10.1038/nature14236)  
  *Used here:* Like most RL studies, reports scores against a random player as the floor any learner must clear.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. [link](http://incompleteideas.net/book/the-book-2nd.html)  
  *Used here:* Random moves are also the exploration part of ε-greedy, used while training the DQN and the value network.

## Ideas for next steps

- **Train the value network from search** (TD-leaf / AlphaZero style): use the deep search's result as the learning target, so
  the network learns to predict what search would find.
- **Monte Carlo Tree Search** guided by the network, with a policy head that suggests which moves to search first.
- **An opening book:** precompute the best first few moves with long searches.
- **Rule variants:** a different no-capture limit, or grand slam as an illegal move.
