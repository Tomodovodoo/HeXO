# Elo history

[![Bubble against Six 1.3.3 over its training](../web/elo.svg)](../web/elo.svg)

In October 2026 Bubble lost to Six 1.3.3 at equal time, 13 games to 77. At the end of December it won 56 to 23, with steps 600,000 and 616,000. The curve puts 26 networks of the run on that scale, where Six is 0. The released step 663,000 stands at about +280. That is an estimate, because it has not played a match against Six.

## The old curve was wrong

Until now the banner showed the ladder that the run's evaluator keeps. It claimed +1,277 Elo from step 125,000 to step 565,000. Replayed against each other, the same networks are 461 apart. From step 220,000 to step 495,000 the ladder rose by 566 and the networks did not get any stronger.

From step 210,000 on, a new network met only the champion of its time, in 64 games. Luck alone moves such a match by 44 Elo. The lucky network became the champion, its luck stayed in the sum, and no match against an old network took it out again.

## How this one is measured

**The networks.** On 30 December 2026, 25 checkpoints from the whole run played 1,664 games against each other. All of them used today's search with 128 simulations a stone. Both games of a pair share an opening and swap the colours, and the openings come from all kinds of games. Two matches with 264 simulations on openings of all kinds count too, [628,000 against 600,000](strip-networks.md#all-games-of-all-kinds) in 200 pairs and [663,000 against 628,000](strip-networks.md#the-last-network) in 400.

**The scale.** It comes from games against Six 1.3.3, with the same time and the same GPU for both sides:

| Date | Bubble | A turn | Won-lost | Elo, 95% interval |
| --- | --- | --- | --- | --- |
| 20 October 2026 | 530,000 and 540,000 | 0.85 to 1 s | 13-77 | -309 (-410 to -208) |
| 30 December 2026 | 600,000, new search | 1 s | 23-8 | +183 (+47 to +320) |
| 30 December 2026 | 616,000, new search | 1 s | 33-15 | +137 (+33 to +241) |

All of these games ended with six in a row. In October the PC trained at the same time, and Six lost 86 more games by its clock. Those count for nobody. In December Six searched twice as many positions a turn as in October, so the difference between the two months is not Six getting weaker.

**The curve.** One Bradley-Terry fit takes both kinds of games. Networks before December get October's search, and 600,000 and 616,000 get December's. Steps 628,000 and 663,000 have not played a match against Six. Their points add what they gained on the networks before them and the [41 ± 17 Elo](threat-solver.md#strength) of the new threat solver. The fit expects networks 10,000 steps apart to differ by about 60 Elo, and by more in the first steps. Under that value the 25,380 games of the old ladder are most likely. It keeps one lucky score from moving the curve.

<!-- strengths -->
| Step | Search | Network alone, over step 125,000 | Bubble against Six 1.3.3 |
| ---: | --- | ---: | ---: |
| 500 | October 2026 | -960 ± 218 | -1715 ± 250 |
| 6,500 | October 2026 | -581 ± 153 | -1337 ± 195 |
| 15,000 | October 2026 | -410 ± 127 | -1165 ± 176 |
| 30,000 | October 2026 | -242 ± 112 | -997 ± 165 |
| 50,000 | October 2026 | -187 ± 99 | -943 ± 158 |
| 75,000 | October 2026 | -251 ± 94 | -1006 ± 152 |
| 100,000 | October 2026 | -80 ± 82 | -836 ± 146 |
| 125,000 | October 2026 | 0 | -756 ± 135 |
| 155,000 | October 2026 | +92 ± 81 | -664 ± 131 |
| 185,000 | October 2026 | +147 ± 85 | -609 ± 128 |
| 220,000 | October 2026 | +346 ± 93 | -410 ± 127 |
| 255,000 | October 2026 | +323 ± 92 | -432 ± 126 |
| 290,000 | October 2026 | +345 ± 93 | -411 ± 126 |
| 325,000 | October 2026 | +333 ± 95 | -423 ± 125 |
| 367,500 | October 2026 | +354 ± 95 | -402 ± 125 |
| 400,000 | October 2026 | +318 ± 95 | -437 ± 125 |
| 425,000 | October 2026 | +373 ± 95 | -382 ± 125 |
| 460,000 | October 2026 | +343 ± 95 | -413 ± 125 |
| 495,000 | October 2026 | +348 ± 95 | -408 ± 124 |
| 525,000 | October 2026 | +402 ± 94 | -353 ± 108 |
| 545,000 | October 2026 | +491 ± 95 | -265 ± 108 |
| 565,000 | October 2026 | +461 ± 95 | -295 ± 119 |
| 600,000 | December 2026 | +523 ± 90 | +156 ± 91 |
| 616,000 | December 2026 | +520 ± 94 | +154 ± 87 |
| 628,000 | December 2026, new threat solver | +562 ± 91 | +236 ± 95 |
| 663,000 | December 2026, new threat solver | +606 ± 94 | +280 ± 98 |
<!-- /strengths -->

## What it leaves out

- October's search stands in for every earlier one. The searches of September were weaker, so Bubble then played worse than the curve says.
- The simulations are equal, not the time. The networks up to step 425,000 have 6 blocks and answer faster than those with 10 blocks up to step 565,000.
- The part before December moves up and down with the 90 games of October. The shade includes that.
- Elo does not add up exactly from one opponent to the next. In batches with equal GPU time, 600,000 with the new search beat 565,000 with October's by [145 and 69 Elo](strip-networks.md#results), and against Six they lie further apart.

## Adding results

`docs/elo-history.json` holds every number above. `python tools/elo_history.py --add GAMES.jsonl` counts the games of a tournament in it, and games against Six are added by hand. The tool prints the table and redraws the chart and the curve of the banner; `--png` renders the banner as well.
