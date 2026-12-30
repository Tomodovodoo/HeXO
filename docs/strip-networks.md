# Strip networks

A strip network (`python/hexnet2.py`) is HexNet's line ResNet made cheap to evaluate. It draws the cells within 4 steps of a stone instead of all 8 that are legal, and has 6 blocks instead of 10. In full batches an evaluation takes 0.36 of the GPU time of checkpoint 565000 (10 blocks, 96 channels), so a search in the same GPU time looks at 2.6 times as many positions.

## Why small

Between networks of nearly the same strength, the faster one wins at equal time. In our games a doubling of the simulations is worth 154 Elo at 64 simulations a stone, about 90 at 100 to 200, and less beyond. A larger network has to earn that much at equal simulations before it breaks even.

- **The border.** Search policies have 0.4% of their weight more than 4 cells away from every stone. All legal cells outside the board share one logit, so none of them is lost.
- **The blocks.** Leaving out any one of the last four blocks of 565000 changed its policy by about 0.02 nats; any one of the first six changed it by 0.7 or more. Growing the network back to ten blocks and training it for 8,000 steps on two million positions left its losses on held-out games almost where they were.

## Results

The 6-block network with the new search against checkpoint 565000 with the search of October 2026, both in the same GPU time:

| Simulations a stone | Evaluations | Elo | 95% interval |
|---|---|---:|---|
| 264 against 64 | 2.6 to 1 | +145 | +117 to +176 |
| 1,220 against 256 | 2.6 to 1 | +69 | +41 to +98 |

Each is one match of 250 pairs, on openings kept for this test; both games of a pair share their opening and swap the colours. Of the 1,000 games, 998 ended by six in a row and two at the move limit.

The gain comes from speed. With 340 simulations a stone on both sides and the same search, the 6-block network scored -17 Elo (-49 to +14, 200 pairs). So it helps wherever the network takes most of the time: in batches on the GPU, in the browser and on a processor. A single game on a fast GPU is limited by the one thread that runs its search: in turns of 400 ms on a busy machine the 6-block network searched 1.2 to 1.3 times as many simulations as 565000.

### After a night of self-play

On 30 December 2026 the loop [below](#in-a-training-run) took this network from step 600,000 to 616,000 in 3 hours and 50 minutes on one RTX 3070 Ti, with 56,000 games and 4.5 million searched placements. With 264 simulations a stone on both sides the new network gained 52 Elo (+22 to +83) over the old one, in 250 pairs on openings that neither had trained on.

Both then played other engines with 1,000 ms a turn, in pairs that swap the colours. Each cell has the games won and lost and the difference in Elo:

| Opponent | Step 616,000 | Step 600,000 |
|---|---|---|
| Six 1.3.3, on the same GPU | 33-15, +137 (+32 to +275) | 23-8, +183 (+44 to +426) |
| Checkpoint 565000 with the same search | 13-3, +255 (+95 to +834) | 10-6, +89 (-85 to +330) |
| Strix 237000 | 15-1 | 16-0 |
| Seal, Shrimp and Drip, 16 games each | 48-0 | 48-0 |
| Lobster, online, 512 simulations | 9-3, +191 (+21 to +599) | |

- Every game ended with six in a row, none by a clock.
- Bubble used 500 to 800 ms a turn on average, since it plays a proven win at once. Six used 970 ms and searched 5,800 positions in a median turn.
- Strix, Seal, Shrimp and Drip ran on the processor. Strix and Shrimp take an amount of work, not a time, so a controller held their average turn at 1,000 ms.
- A match ended after 16 games if one side had 85% of the points by then.
- Lobster plays only on its own server. Bubble thought as long as Lobster's answers took on average, 1.5 to 2 s.

### All games, of all kinds

In that night the learner drew only from the newest 40% of its games. Step 605,000 already had +71 Elo (+38 to +106, at 128 simulations a stone) over step 600,000, and the 11,000 steps after it added nothing that could be measured. In the morning 616,000 trained 4,000 more steps, seven minutes, on all 1.86 million searched positions of the night, with the learning rate on a new cosine. `strip_live.py` now draws from the newest 10 million positions.

The openings decide how large a gain looks. These are matches with 264 simulations a stone on both sides, on openings from the loop's own games and on balanced openings of 3 to 9 stones from four kinds of games:

| Network | Against | Openings | Elo | 95% interval | Pairs |
|---|---|---|---:|---|---:|
| 616,000 | 600,000 | own games | +52 | +22 to +83 | 250 |
| 616,000, 4,000 more steps on all games | 616,000 | own games | +55 | +17 to +94 | 150 |
| 620,000: the same, and only the cells near stones | 600,000 | own games | +145 | +110 to +184 | 200 |
| 628,000: 8,000 more steps on the same games | 620,000 | own games | -4 | -42 to +35 | 150 |
| 628,000 | 600,000 | all kinds | +50 | +17 to +84 | 200 |
| 634,000: 6,000 more steps with 40% older games | 600,000 | all kinds | +24 | -8 to +57 | 200 |
| 634,000 | 628,000 | all kinds | +13 | -18 to +44 | 200 |
| 634,000 | 628,000 | own games | +21 | -13 to +55 | 200 |

So a network is much better in the openings that its loop plays than elsewhere, and only the rows with all kinds say how much stronger it is. Older games in the batches changed nothing that these matches can tell. `--training-start-pool FILE` with `--book-fraction .3` starts that share of the self-play games from positions in a file, which makes the games differ more; what it brings is not measured.

### Where the network errs

A search asks the network about positions inside its tree, and no game ever reaches most of them. We took 4,170 leaves of trees of 528 simulations and compared the networks' values there with searches of 2,048 simulations. These are root mean square errors of values from -1 to 1:

| Network | All leaves | Won or lost | Open |
|---|---:|---:|---:|
| 600,000 | 0.280 | 0.597 | 0.190 |
| 616,000 | 0.288 | 0.697 | 0.148 |
| 628,000 | 0.277 | 0.662 | 0.148 |
| 634,000 | 0.273 | 0.596 | 0.178 |

The long search proved 13% of the leaves won or lost. They hold three quarters of the squared error. The loop's own games make a network better at open positions and worse at decided ones, because self-play ends a game at its first proof. The older games went on to six in a row, so 634,000 judges decided positions better again. Their searches were weaker, and it judges open positions worse for it. The losses on held-out searches show none of this.

A search does not see all of that error. It asks the threat solver about every position it comes back to, and the solver decides 43% of the won or lost leaves with 64 nodes and 65% with 1,024. A network should be chosen by what is left behind it. Here are the mean squared errors, and they agree with the matches above:

| Network | All leaves | Left behind 64 nodes | Behind 1,024 |
|---|---:|---:|---:|
| 600,000 | 0.078 | 0.058 | 0.048 |
| 616,000 | 0.083 | 0.054 | 0.040 |
| 628,000 | 0.078 | 0.052 | 0.038 |
| 634,000 | 0.074 | 0.054 | 0.044 |

Validation logs it for every part as `left_error`, on the scale of a win probability and so a quarter of these.

### Positions from inside the trees

Since 30 December 2026 self-play searches some of these positions itself. Every full search of a game names two of the positions that it asked the network about, each as likely as any other. A third of an actor's slots (`branch_fraction`) search them, with 192 simulations on average, and one that has been proven by then needs no search. That makes about 30 positions a game. `strip_live.py` draws 35% of its batches from them. They have no game and no result, so they teach the value of their own search and its policy.

The values of positions that the solver decides count a quarter (`settled`), in every part. Value heads that were fitted to the leaves above on the frozen blocks of three networks, and judged on other openings, left 0.002 to 0.003 less behind 64 nodes that way than with equal weights, though their whole error was larger. Twice the weight for the decided positions that the solver misses left more.

### The last network

For the rest of 30 December the loop went on from step 634,000, with 65,000 more games, 3.4 million searched positions in them and a million positions from inside their trees. The learning rate stayed at its peak for two thirds of these steps and then fell along half a cosine. Step 663,000 is the end of that cycle and the [released](https://github.com/Tomodovodoo/HeXO/releases/tag/bubble-663000) network. The training stopped there.

It met 628,000 with 264 simulations a stone on both sides, on openings that no match had used before. The network, the openings and the number of pairs were fixed before the first game.

| Openings | Elo | 95% interval | Pairs |
|---|---:|---|---:|
| all kinds | +45 | +23 to +68 | 400 |
| own games | +62 | +38 to +87 | 400 |

On 4,106 leaves of other trees it leaves 0.052 behind 64 solver nodes and 0.038 behind 1,024, where 628,000 left 0.055 and 0.042.

Until step 639,000 40% of every batch came from older games: 32% from Bubble's and 8% from games that Six 1.3.3 had played against itself. After that the loop learned from Bubble's games only.

## The network

`hexnet2.Config` holds the size. The defaults are the winning ones: 96 channels, 6 blocks of which 2 and 5 are pooled, the cells within 4 steps of a stone.

What differs from HexNet:

- Batch norms are frozen into scales and biases, so training and play compute the same function.
- The heads predict five move distributions, the result, three averages of later search values, the error to expect, where stones will stand and the winning line. A search reads the first move distribution and the result; the others only shape the training.
- `convert` turns a HexNet into the strip network with a margin of 8 that computes the same function, `keep` takes blocks and cells away, `grow` adds blocks and channels.
- With `near`, the default, the network sees only the cells within `margin` steps of a stone, not the whole rectangle around them. The [solo engine](gpu-kernels.md#solo-engine) then computes 104,000 positions a second instead of 75,600 (margin 4, full batches). A network that was trained on rectangles needs some training to play this way: 4,000 steps were enough for step 616,000. A checkpoint says which kind it is, and `init --no-near` makes one of the older kind.

`hexnet.load_model` reads both kinds. Self-play, matches, timed play and the play page take a strip checkpoint wherever they take a HexNet, and run it on the [solo engine](gpu-kernels.md#solo-engine). `python/export_web.py` writes the same two graphs for the browser.

## Training

```sh
python python/replay.py runs/store deep=runs/bubble
python python/strip_learn.py init runs/small --source runs/bubble/checkpoints/main/565000/ema.pt --store runs/store
python python/strip_lessons.py runs/small
python python/strip_learn.py train runs/small
```

1. `replay.py` packs the games of a run, or of Six's self-play tool, into a store: a few flat files that hold every search policy as its likeliest moves. 512 positions with all their targets render in a few milliseconds, without worker processes.
2. `init` cuts the source to the wanted size and keeps the source itself as the teacher.
3. `strip_lessons.py` writes down what the teacher says of the store's positions, about 1,000 a second on an RTX 3070 Ti.
4. `train` runs one cosine cycle and exports the averaged weights to `runs/small/checkpoints/<step>.pt`.

`runs/small/config.json` holds every setting (`strip_learn.Settings`); edit it between cycles.

What mattered, in the order of its effect:

- **Average the teacher over its orientations.** Evaluators may draw a position in four orientations, and one of them differs from the network's own mean by 0.03 nats. As a target that is noise. With the mean of all four, a 6-block network came closer to its teacher in 2,500 steps than before in 6,500.
- **Teach the value through the search.** The value of the position's own search is three quarters of its target. Trained on results and later averages alone, the value moved a third further from what searches find and the network lost 40 Elo.
- **Keep the learning rate low once the targets are clean.** At 1.2e-3 a 6-block network got worse after step 2,500; at 6e-4 it kept improving.
- **Judge positions beside the games too.** Searches ask about positions that nobody played. Parts of the store with a `teacher` weight and no result carry them.

`replay.py` run again adds only the shards that the store does not have yet, and the next cycle reads them.

## In a training run

```sh
python python/strip_live.py --run runs/bubble --source runs/small/checkpoints/14500.pt --phases 0
python python/bubble.py train --run runs/bubble
```

The first command, needed once, exports the strip network as `runs/bubble/checkpoints/strip/014500` and has every service of the run follow that variant (`live-variant.json`; `--variant` gives it another name). From then on `bubble.py train` starts `strip_live.py` as the learner. It works in phases: once the actors' new searched positions, each used `samples_per_row` times, pay for the next `check` steps (1,000), the learner trains for two or three minutes and exports the averaged weights as the next checkpoint. The evaluator, the dashboard and the actors treat it like any other. The actors go on meanwhile, because sharing the GPU gives more than taking turns: on an RTX 3070 Ti the learner trains 4,500 to 5,700 positions a second while an actor makes 390 to 450 placements a second instead of 540 to 600. The learning rate falls over a cycle of `steps`, by default ten phases.

`runs/bubble/strip` holds the training state, the store and the settings; every phase reads `config.json` there when it starts. Games from before the switch stay out of the store. To train on other games as well, pack them into `runs/bubble/strip/store` with `replay.py` before the first command.

A run that starts from random weights still trains a HexNet: nobody has tried a strip network from nothing.

## Kernels

`python/hexstrip.py` defines the residual block of the network twice: a PyTorch reference and fused CUDA kernels for its forward and backward pass (`hexstrip.cu`, compiled when first used by the NVRTC library in PyTorch's own wheel, without a CUDA toolkit). A batch is a strip: boards of one width stacked on each other, so no board is padded to the size of another. On an RTX 3070 Ti a 6-block network trained at up to 4,800 positions a second and a 10-block one at 2,900, with other work on the same machine.
