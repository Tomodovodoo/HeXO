# Threat solver

`src/threat_solver.cpp` proves wins and losses by continuous fours (VCF) several turns ahead. It needs about 20 µs for a
position, so the search asks it about every position it comes back to. `classify` in `src/gumbel.cpp` still settles whatever
one turn decides, and the Rust solver ([tactical-solver.md](tactical-solver.md)) still answers the deep queries and writes
certificates. This one fills the gap between them.

```cpp
#include "threat_solver.hpp"
hexo::threat::Solver solver;  // one per game; it is not thread-safe
solver.sync(history);         // the cells in playing order; replays only what changed
const auto report = solver.analyse(player, remaining, {64, 64, 128});
```

`analyse` takes a position in which nobody has six yet and answers for the player to move:

- `win`: the turn in `move` wins against every defence. The game is over within `plies` placements.
- `loss`: every turn loses within `plies` placements.
- `unknown` with `threatened`: the opponent wins if the player ignores the threat, and `keep` lists the cells that can
  stop it. With one stone left, a placement anywhere else loses within `refuted` placements. With two stones left, a
  turn without any stone in `keep` does.
- `unknown` without it: the solver found nothing within its budget.

The budget counts nodes, which are positions judged at sight and lists of attacks. `attack` is for the player's own
win. `threat` is for the opponent's win if the player passes, and again after each defence that is tried. `defence` is
the total for trying defences. With two stones left and no four to stop, a `defence` below 512 is not used, because it
hardly ever finds anything. A small budget gives `unknown` more often and never a wrong answer. `plies` and `refuted` are
upper bounds. `attack()` runs the first part alone. If it returns `unknown` with fewer `nodes` than its budget, that player
ran out of attacks. After a win `turns()` lists the winner's turns, which win in this order against every defence.

## How it works

### Board

Each of the 3 x 64 grid lines is 16 bytes, a word of stones for each player. Carry-save additions count the stones in all
64 windows of a line at once, so the windows with four or more stones and none of the opponent's take a few dozen
instructions. A summary says which lines have fours, threes and twos, so scans visit only those.

The board wraps around at 64 cells. Two stones at most 58 apart cannot share a window across the wrap, so the search
stays inside a 59 x 59 frame around the stones. A position wider than that is `unknown`. The widest game in the test
fixtures spans 43.

The search keeps the stones of its own board on the same torus (`src/gumbel_board.hpp`). It finds sixes, the fours of a turn
and the legal moves there, and looks through the list of stones for a position that is too wide.

### Attacks and their answers

A four is a window with four or five stones of one player and none of the other's. A turn attacks when stopping its
fours takes both of the defender's stones. If it takes more than two, the turn has won.

After an attack the defender has at most four answers. Take any of the fours: one stone must fill one of its gaps, of
which there are at most two. Take any four this leaves open: the other stone must fill one of its gaps. `cover` lists
exactly those pairs. In the leaves below an attack has 3.7 answers on average, where the rules allow about 260,000
turns.

Fours that share a stone lie on three lines with only that stone in common, so the blocks they need add up over the
axes. On one axis a single block is enough exactly when all windows share an empty cell, and the first and the last
window decide that. So one pass over the lines with threes finds every cell that makes a four and says how many blocks
it needs. From those cells, and from the lines with twos, the solver lists every attack that needs both of its stones.

One stone that needs two blocks by itself leaves the other one free. The solver tries that stone where it opens the
most new threes, and then where it opens the most new twos. This is how three in a row with both ends open wins, in 22
placements.

### All answers at once

A stone never helps the other side. So after an attack the solver gives the defender the cells of all its answers, up to
six, and lets the attacker go on. A line of attacks that wins against all these stones wins against each answer too, because
the stones of a real defence are always among them. A search for a win is then a search for one line, without a branch for
each answer, and it gets deep with few nodes.

The answers of an attack form two groups of cells, and each answer takes one cell of either. All of them block the
attacker. For the defender's own fours the solver counts one stone of each group, because the defender never has more.

The price is a win that needs another attack after each answer. That is rare. Both halves of the leaves and the games have
3,033 positions with two stones left and no four on the board, which makes 6,066 questions whether one side wins. With
32,768 nodes this search finds 1,297 wins. A search that looks at each answer by itself finds 40 others and misses 25 of
these. With 64 nodes this one finds 1,092 and the other one 807.

### Search

The search goes on with the most hopeful attack until it looks worse than the second best, with the attacker to move at every
node. A position is worth as much as its best attack, and a new one gets a guess at the work left: it is less with more
stones that make a four, with more of them that need two blocks and with more lines of open twos, and more with a four to
answer first. An attack that nobody has tried yet counts by the threes it opens. The lists of attacks stay in a pool, so
coming back to a position does not list them again.

An attack with a free stone gets the 4 best cells for it at first. If the budget is 4,096 nodes or more, the search
moves on to the 64 best once the short list runs dry or has used 4,096 nodes. Each length has its own table entries,
because "no attacks left" depends on it.

An attack that has won anywhere in the game so far is tried early where it comes up again, until the solver remembers 256
of them and starts afresh.

Before it reports a win, the solver plays the line out on the board. It counts the fours of both sides again after every
attack. The table only suggests the attacks. A key collision can therefore lose a win, but it cannot invent one.

### Losses and must-play cells

The replay also collects the zone of a win: the attacking stones, the gaps of the fours that matter, and the cells
where an extra stone would give the defender a four to win with first. Two extra stones can also do that together, so
the zone lists the windows where that takes both. Defending stones anywhere else leave the win as it is.

So a win of the opponent's is a clause: a turn that does not touch its zone loses to it. The solver starts with the
opponent's win against a pass. It then tries a turn that satisfies every clause it has. If the opponent still wins, the
new win is the next clause. If no win turns up, the turn may hold, and `keep` is what the clauses leave. If no turn
satisfies them all, the position is lost. SAT solvers learn clauses in the same way.

A win against a defence on trial gets its zone as if the stones of that defence were not on the board, because another
turn takes their place. So the clause always rules out the defence that led to it, and no defence is tried twice.

[proof-stamps.md](proof-stamps.md) keeps such conditions for whole certificates. This solver computes them for every
proof in microseconds and lets them guide the defence.

## In the search

`NeuralSearch(..., tactics=True, threat_nodes=n)` gives each game a solver (`Tree::study` in `src/gumbel.cpp`), which all
searches of the game share. The first visit to a position asks only the network. When the search comes back, and before it
chooses a move there, the position goes to the solver, unless somebody can win it within the turn. A third of the positions
are never visited again. The solver gets n nodes for the opponent's win, n for trying defences and 2n for the mover's own
win. A stone never helps the other side, so when the position before had a win for neither, only the side that just placed a
stone is asked again.

A search with a thread to itself, as in a timed turn or on the play page, leaves this work to other threads
(`src/gumbel_scouts.hpp`). They study a new position while the network evaluates it, so such a search has both answers at the
first visit. A process keeps up to four of these threads, a quarter of its processors. A question starts with an empty
table, so its answer does not depend on who gives it, and the search thread answers the questions that nobody has taken in
time.

- **A win or a loss** ends the simulation with its exact value. A search graph also records what the winning turn says about
  the positions after either of its stones.
- **A threat** leaves the search only the cells of `keep`. With one stone left every other move is marked lost, with its
  distance. With two left a turn needs one of those cells, its other stone may go anywhere, and the two stones may be
  placed in either order. So the stone that answers the threat goes first, and the other first stones are *spare*: search
  passes them over, because each turn they start either loses or is also started by a cell of `keep`. Once every cell of
  `keep` is lost, the spare moves are too, and so is the position. A later look with more nodes may go by another win of
  the opponent's. Its `keep` then takes the place of the earlier one, because a turn that stops both wins can have one stone
  for each.
- **The root** gets this budget for every fourth simulation, up to 64 times and twice as much of it for the mover's own win,
  before the network sees it. A won root needs neither the network nor simulations. A lost one asks the network which move
  to play.
- **The stone that ends the turn** gets a last look before the search returns it (`Owner::confirm`). The solver asks whether
  the opponent wins by fours in the position after it, with eight times this budget for each simulation of the search, up to
  2,048 times. If so, that stone is proven lost, and the next best one takes its place after the same look. A search with a
  clock does this in its last tenth, as far as the time allows. When the other side then searches that position in the same
  graph, the solver is not asked about its win again. Games that share a thread, as in self-play, hand the question to up to
  four helper threads, for at most 1,024 times the budget, and the thread goes on with the others.

A game's solver keeps a table of 512 positions, 17 KB with its lists of attacks. At this budget 256 to 2,048 positions make
no difference. The questions of a root borrow a solver whose table grows with them, up to 65,536 positions.

The solver proves only wins by fours. A quiet attack is one the network has to propose, and the solver then shows at the
next position that it is a threat, which moves answer it, or that nothing does. Together they search for wins by
continuous threats (VCT).

The rows of self-play keep their form. A decided root is written as `proven`, `proof_plies` and `proof_action`, like any
other proof of the tree. Moves that lose to the threat and spare moves get no policy, as with a forced block, so the
network learns to answer a threat with the first stone. The games of `solver_free_fraction` run without this solver as
well, which keeps the network's own mistakes visible.

`threat_nodes` (`--threat-nodes`, `--eval-threat-nodes`) is 64 for actors and the evaluator, and so it is for timed turns,
the play page, the browser and the opening book. 0 searches without the solver, as Deep Solve on the play page does,
because the tree it shows needs lines and certificates that this solver does not write. For any other proven turn the page
asks `forced_line` how the game ends: the winner's turns as the solver plays them, against the defence that holds out
longest.

`neural_search.threats(history, attack, threat, defence)` asks about a single position with any budget, from any thread.
The search of whole turns does so for its position and for the turns that get on
([time-controls.md](time-controls.md#a-clocked-turn)).

## Strength

All matches use paired openings and play the games out. The intervals are 95 percent.

With the six-block [strip network](strip-networks.md) the solver gained 115 ± 28 Elo at equal time (276 pairs). An RTX
3070 Ti and eight search threads played 2.4 times as many self-play placements a second without the solver, so the side
with it got 256 simulations and the other 616. The solver's side needed 0.41 times the evaluations. At equal simulations
128 nodes instead of 64 were worth +22 ± 27 Elo (226 pairs) and 32 instead of 64 +3 ± 32 (130 pairs). In all these matches
the solver saw every position at the first visit, which takes more time than asking at the second.

That was the solver before it gave the defender [all answers at once](#all-answers-at-once). The present one finds more with
the same nodes and takes less time. This is a tournament of 2,049 pairs with the strip network, on openings of all kinds and
with 128 simulations a stone. The time is the processor's, for the whole search:

| Solver and nodes for a leaf | Elo (95 percent) | Thousand cycles an evaluation |
| --- | ---: | ---: |
| Before, 64 | 0 | 347 |
| Present, 16 | -12 ± 17 | 113 |
| Present, 32 | +10 ± 17 | 157 |
| Present, 64, the default | +41 ± 17 | 232 |

In 1,005 more pairs 256 nodes gained 41 ± 19 Elo over 64 and took 646 thousand cycles, and 1,024 nodes gained 65 ± 20 and
took 1,977 thousand. Root looks and last looks grew with the budget of a leaf here, so part of these gains may be theirs.

A small network that runs on the CPU and is weak at tactics gains more. These matches are at equal simulations, and a leaf
got 64 nodes for each side's win and 128 for defences.

| Simulations | Elo (95 percent) | Pairs | Evaluations |
| --- | ---: | ---: | ---: |
| 64 | +284 ± 35 | 300 | -29% |
| 256 | +342 ± 49 | 200 | -23% |
| 2,048, as on the play page | +413 ± 82 | 100 | -30% |

Most games between equal players turn on one stone that loses by force. In 200 games that the strip network played against
itself with 128 simulations, 95 last stones of a turn lost to fours although another stone might have held. The table shows how
many of them a look finds, and its nodes on average over all turns of these games:

| Look | Finds | Nodes |
| --- | ---: | ---: |
| After the stone, 256 nodes for the opponent's win | 15 | 73 |
| 2,048 nodes | 31 | 372 |
| 16,384 nodes | 68 | 1,983 |
| 65,536 nodes | 95 | 4,593 |
| Before the stone, trying defences with 1,024 nodes | 35 | 1,030 |
| 4,096 nodes | 43 | 2,104 |
| 65,536 nodes | 75 | 14,402 |

So the last look gets the large budget. With the small network at 256 simulations 65,536 nodes for it gained 61 ± 14 Elo and
changed one stone in 35 (800 pairs). On top of that, a root look of 32,768 nodes for the opponent's win instead of 2,048
gained 5 ± 9, and 262,144 nodes for the last look 9 ± 9 (800 pairs).

In self-play a thread serves many games, and the others used to wait while it looked. These are the placements a second of an
actor with the strip network on an RTX 3070 Ti, on a busy PC:

| Last look | Placements a second |
| --- | ---: |
| None | 536 to 575 |
| Up to 131,072 nodes, the other games wait | 406 to 423 |
| Up to 32,768 nodes, the other games wait | 430 to 489 |
| Up to 65,536 nodes on helper threads | 442 to 528 |

With it 2.8% of the finished turns lose by force instead of 5.1% (1,500 turns each, 65,536 nodes), and the games got longer,
107 stones instead of 76. So part of the difference in pace is larger boards.

A budget that grows with the visits of a position finds more, but takes more time than that is worth. With the same small
network at 1,024 simulations a turn, 16 nodes for each visit gained 70 Elo [18, 127] over the one look of 64 nodes, and 63
nodes 93 [34, 159]. With the strip network on the RTX 3070 Ti a clocked turn then made a third fewer simulations and half as
many, and self-play with 64 nodes a visit made a third of its positions. Together with the last look, 16 nodes for each visit
gained only 12 ± 14 Elo. The search of whole turns asks about the few positions that matter most from threads of their own.

The parts of the budget are not worth the same. At 256 simulations with the small network, all but the first three and the
last two rows with the solver at every first visit:

| Change | Elo | Search time |
| --- | ---: | ---: |
| 128 instead of 256 for the mover's own win below the root | -1 ± 16 | -6% |
| No search for the mover's own win after the first stone of a turn that had none | -35 ± 16 | -9% |
| Giving a search up when its proof number is far too large for the nodes left | -17 ± 16 | -4% |
| 128 nodes instead of 64 for the mover's own win | +34 ± 29 | +5% |
| 256 instead of 128 for the mover's own win | +5 ± 22 | +5% |
| 128 instead of 64 for the opponent's win | -9 ± 29 | +14% |
| 128 instead of 64 for trying defences | -2 ± 17 | +9% |
| 32 instead of 64 for both of these | -22 ± 22 | -14% |
| Asking both sides again after a position without a win | +1 ± 17 | +8% |
| Searching the spare first stones too | -80 ± 23 | |
| Asking at the first visit to a position, not the second | -5 ± 16 | +26% |
| Trying defences with two stones left against any threat | +8 ± 16 | +8% |

With the solver the search threads of self-play spend about twice as long on each evaluation as without it.

## Tests and benchmarks

```sh
c++ -std=c++20 -O2 tests/threat_solver.cpp -o build/threat_solver && build/threat_solver 1 60
c++ -std=c++20 -O2 tests/threat_search.cpp -o build/threat_search && build/threat_search 1 24
python tools/threat_corpus.py build/threats
c++ -std=c++20 -O3 tools/threat_bench.cpp -o build/threat_bench
build/threat_bench build/threats/validation.txt 64 64 128
build/threat_bench --solve build/threats/puzzles.txt 3000000
```

The arguments of the tests are a seed and a number of rounds. `threat_solver` checks the parts against slow rules
written separately in `tests/threat_reference.hpp`: window counts, whole turns placed at once, covers, forks and lists
of attacks against every pair of cells. It then plays out every reported win against all answers, and proves a loss for
sampled turns outside `keep`. `threat_search` does the same for every proof, mask and spare move in finished search
trees. `threat_corpus.py` writes the benchmark positions from the fixtures in this repository.

## Measurements

These are from one thread of a busy desktop with a Ryzen 9 5900X, with g++ 15.2 and the flags of the release build. A look
for a win or a fork takes 0.12 to 0.16 µs, a list of attacks 0.65 µs and a node of a search about 0.6 µs.

What a leaf analysis adds to the one-turn rules, with budgets 64, 64 and 128. Leaves are game positions with one to
four plausible stones added, from the half of the games that was not used for fitting.

| Positions | Stones left | Time | New wins | New losses | Under a threat | Cells kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 972 leaves | 1 | 24 µs | 4.8% | 2.1% | 23.6% | 15.5 |
| 907 leaves | 2 | 17 µs | 13.8% | 0.8% | 25.4% | 41.9 |
| 1,866 game positions | 1 | 19 µs | 1.2% | 1.4% | 20.0% | 13.2 |
| 1,892 game positions | 2 | 17 µs | 3.1% | 0.7% | 35.5% | 43.4 |

The averages hide two cases. Facing a four, 1 or 2 cells are left of about 730 legal moves. Against a deeper threat it
is about 22 with one stone left and 73 with two.

Wins found and time per position, for positions with two stones left and no four on the board. Six's solver is
`tools/six/src/threats.cpp`. The Rust times include the certificate and its check, which this solver does not make. The times
of both are from a laptop with a Ryzen AI 7 PRO 350, which is about as fast.

| Solver and budget | 699 leaves: won | Time | 1,597 game positions: won | Time |
| --- | ---: | ---: | ---: | ---: |
| Here, 64 nodes | 121 | 9 µs | 51 | 7 µs |
| Here, 256 | 130 | 19 µs | 61 | 17 µs |
| Here, 1,024 | 134 | 42 µs | 68 | 42 µs |
| Here, 4,096 | 136 | 112 µs | 74 | 126 µs |
| Here, 32,768 | 137 | 295 µs | 76 | 378 µs |
| Six, 2 turns and 64 nodes | 85 | 76 µs | 26 | 61 µs |
| Six, 8 turns and 64 nodes | 94 | 186 µs | 33 | 149 µs |
| Six, 8 and 256 | 115 | 457 µs | 48 | 373 µs |
| Six, 8 and 1,024 | 128 | 1,013 µs | 63 | 843 µs |
| Six, 8 and 32,768 | 135 | 6,503 µs | 75 | 6,022 µs |
| Rust, 64 nodes | 82 | 1.1 ms | | |
| Rust, 256 | 95 | 3.0 ms | | |
| Rust, 2,500 | 123 | 15 ms | | |

It wins 12 of the 22 puzzles in 10,603 nodes and 7 ms together, and runs out of attacks in the others. `0l4291i_live`,
`lz60mfb`, `qietby7` and `zrugh2x` are won, but every line of attacks has an answer that asks for another one. Three of the
others are lost for the player to move, which `analyse` proves in 0.2 ms or less. `94gnnol`, `l9mxn59` and `mvp2lvc` stay
`unknown`, also for the Rust solver at 200,000 nodes.

Running out of attacks early is a reliable sign. Of the 6,066 questions [above](#all-answers-at-once), 4,039 run out of
attacks within 64 nodes. With 32,768 nodes 7 of these are won, because more free stones are tried then, and 17 by a search that
looks at each answer by itself.

## Limits

- Only wins in which every turn makes fours are found. A win that needs a quiet turn is `unknown`, and so is one that needs
  another attack after each answer.
- The free stone of an attack comes from a list of 4 or 64 cells, so `unknown` is not "no win by fours".
- What it sees at a glance is complete: a win this turn, a fork, and fours that cannot all be stopped. Everything deeper
  depends on the budget.
- The distances are upper bounds. A shorter win may exist.
- The solver does not know the placement radius or the ply cap. Its attacks and answers always lie within reach. A cell
  in `keep` may not. The search drops such a cell when one stone is left, and with two left it then leaves the choice to
  the network, because the first stone may bring the cell within reach.
