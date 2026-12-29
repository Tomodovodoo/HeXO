# Training

The learner (`python/dense_learn.py`) trains HexNet on the actors' game shards. Every setting is a field of the dataclasses in `python/dense_config.py`, saved in the run's `config.json`; a flag on the command line overrides it for that process only. Start a run with `python python/bubble.py train`, as in the README. A run whose network is a [strip network](strip-networks.md) trains with `python/strip_live.py` instead, which `bubble.py train` picks by itself; this page describes HexNet's learner.

## A short CPU run

This checks that collection, export and resume work, in a few minutes and without a GPU:

```sh
python python/dense_config.py --run runs/bubble-short --device cpu --blocks 2 --channels 32 --pool-every 2 --batch 32 --window-min-rows 8 --warmup-steps 1 --export-every 1 --validation-rows 16 --validation-quota 16 --games-in-flight 4 --leaf-batch 8 --full-sims 4 --cheap-sims 4 --root-samples 4 --max-plies 16 --shard-games 4
python python/dense_learn.py --run runs/bubble-short --steps 0 --workers 1
python python/dense_selfplay.py --run runs/bubble-short --games 4
python python/dense_learn.py --run runs/bubble-short --steps 1 --workers 1
```

The games hit their placement cap, so their outcomes stay masked and the search values supply the value target. It proves nothing about strength.

## Resume and seeds

A learner resumes from the newest checkpoint under `checkpoints/<variant>/`: raw weights, EMA, optimizer state, step and the settings saved in its manifest, with command-line flags on top. Raw and EMA weights stay as saved, so training continues where it stopped.

A seed is a checkpoint copied in from elsewhere: its manifest names another variant, or records the source checkpoint id as `seed_source`. A seed's raw weights start at its EMA weights, and the new EMA starts equal to them. The EMA is the model that was rated; the raw weights of a strong export sit 50 to 100 Elo below it, so training on from them starts from a weaker point. The optimizer state and the step count carry over. `--initial` on a new variant works the same way when it names a checkpoint directory (its `ema.pt` is loaded); a model file is loaded as given.
## Rows

An actor writes one row per placement. A full-search row (the `full_fraction` of placements, 128 simulations in the live run) carries the improved search policy as its policy target and a value target. A cheap-search row (12 simulations) carries a value target at weight `cheap_value_weight` (0.25) and no policy target; `--cheap-row-fraction f` keeps a hash-chosen share `f` of them, and `f = 0` is KataGo's choice of not training on them at all. Each placement draws its kind independently, so both stones of a turn are full searches in only `full_fraction` squared of turns; the actor flag `--full-turns` lets a turn's second stone repeat its first stone's draw, which keeps the full share and makes every full first stone a pair that `--pair-policy-weight` can use. Rows with an exact label, from a proof or a forced line, are always kept at value weight `proven_value_weight` (2) and their outcome loss is masked.

Actors also store the network's own value prediction for each root, before search. Completed games batch any missing predictions, including trained solver continuation rows. The existing bounded regret sampler prioritizes exact rows whose predictions disagree with their proven result, so these continuations can receive extra value and proof-policy training. Older rows without predictions keep their ordinary sampling weight. The proof pass also uses these predictions to find positions where the network was wrong although the solver knew better.

## Value targets

`--value-target` picks how a finished game labels its rows:

- `outcome`: the hard result.
- `td`: TD(`outcome_lambda`) over the searched root values, started from the outcome.
- `calibrated`: P(side to move wins | search value, plies remaining). The map is a shrunk logistic regression on B-splines of log2(plies remaining) times the search value, refitted from the newest `calibration_games` (4000) finished games at every export. Far from the end it returns the base rate; near the end it returns the outcome. Below 200 finished games it falls back to `outcome`.

Capped games always use TD over root values. `--bootstrap-full-only` restricts every chain to full-search values. `--outcome-weight w` adds a separate value-logit loss against the hard outcome, logged as `outcome_bce` and always reported on validation by plies remaining.

`--deblunder-weight w` softens the earlier value targets of a player who later blundered a proven win, using the proof pass's `deblunder` records: those rows get `w` toward a win. Exact labels take precedence.

## Policy targets

The policy target is the root search's improved policy over every eligible legal move. Unvisited moves receive a mixed value estimate. Three sources add to it:

- `--proof-policy-weight w` mixes the certificate's winning stones into winning rows, `(search + w * proof) / (1 + w)`; with `--proof-policy-missing-only` it only fills rows that have no search policy, such as solver roots and forced-line rows.
- `--pair-policy-weight w` mixes the same turn's second-stone search policy into a first stone's target, `(search + w * second) / (1 + w)`, where it exists. A turn's two stones reach the same position in either order, so the complement the second search found is also a good first stone, and the first-stone prior should rank both stones of a good pair near the top. Cells that only became legal after the first stone are dropped and the rest renormalised. Second stones and rows without both searches keep their targets. `w = 1` gives the played pair equal weight when both searches are sharp. Replay validation's policy metrics then score first stones against the mixed target.
- `--regret-fraction f` draws a share `f` of each batch from the proof pass's regret buffer, positions where the network's value was furthest from a proven result.
- `--future-target masked` adds a three-class occupancy head (empty, own, opponent) at 20 placements ahead, weight `--future-weight` (0.5). The default `legacy` keeps the older occupancy targets at 6 and 20 placements. Switching keeps the shared weights and optimizer state.

At export, held replay validation reports `certified_policy_mass`, the probability assigned to its certified winning stones, and `certified_policy_top1`, whether any stone tied for highest policy belongs to that certificate. These include winning rows with a witness even when their policy training target is empty. `certified_policy_first_*` and `certified_policy_second_*` split the measurements by placements remaining in the turn; each group includes its row count. Source-specific fixed panels report the same fields on their existing full-search rows. They measure recognition of a verified continuation independently of proof-policy weighting, rather than agreement with a changing search target.

Replay validation's policy CE, target entropy, KL and top-1 use the same policy row weights, so CE equals target entropy plus KL even when certificate rows have a smaller loss weight. `policy_top2` is the share of rows where the network's argmax is among the target's two highest-mass moves (ties at the second mass count), so a pair-mixed first stone scores when the network picks either stone of the pair. `policy_argmax_mass` is the mean target probability on the network's argmax. `policy_pair_top1` is the share of first-stone rows trained on a pair target where the network's argmax is one of the two stones the turn played, with its count in `policy_pair_rows`. `policy_first_*` and `policy_second_*` split top-1, top-2 and argmax mass by placements remaining in the turn, with row counts, as the certified metrics do. Certified-move recognition remains an unweighted mean over positions with a winning witness.

## Proof continuations

The CPU proof pass can turn certificates it already finds into additional training rows:

```sh
python python/dense_solve.py --run runs/dense-v1 --continuation-fraction 0.03 --continuation-max-plies 32
```

This is off by default. Each source shard contributes at most `continuation_fraction` times its row count,
with at most one continuation per source game and `continuation_max_plies` placements per line. Games are
visited in a reproducible shuffled order. No extra solver search or network evaluation is requested.
The root certificate must pass the independent checker within `continuation_verify_seconds` (0.1 seconds);
a timeout adds no rows and a rejection stops the proof pass. Covered defender replies, either stone order,
and independently checked attacker alternatives provide varied continuations.

Added rows have exact values, no search policy, and winning stones from the checked strategy. They use the
ordinary learner weights: `proof_policy_weight` is their winning-row policy loss weight, so 1 gives it the
same weight as an ordinary search-policy row. `proven_value_weight` still controls their value loss.
They enter ordinary replay and pacing without priority sampling. Increasing `proof_policy_weight` from
0.25 to 1 also strengthens existing proof-only rows; it needs no additional games or training steps.
With `proof_policy_missing_only` enabled, existing search-policy targets keep their current targets.

Continuations are immutable shards with origin `proof`, named by appending `0` to the source shard name.
Their episode records identify the source shard, game, root ply, certificate hash and source validation key.
That key keeps a source and all its continuations on the same training or validation side. Preset prefix
stones produce no rows. Proof shards do not enter the actor validation panels, actor selection, the restart
buffer or further proof searches. Publication is safe to retry after interruption. Solver status reports
`continuation_games`, `continuation_rows`, `continuation_verified` and `continuation_timeouts`.

## Window and pacing

The replay window follows KataGo: at least `window_min_rows` full-search rows, then it grows by `window_expand_per_row` times the extra rows, tapered by the exponent `window_taper`. Pacing keeps `samples_per_row` presentations per kept row; changing it, or the cheap-row fraction, resets the pacing base at the current row count. Phases are off in a new run. With `--phase-rows N` on the learner and `--phase-follow` on the actors, the two alternate: actors play until N new rows exist, then pause while the learner trains through them, and the evaluator yields while either is busy. That is how the live run shared one GPU; without it, all three compete for the card at once. `learner-status.json` reports the window size, retained rows, pacing backlog and phase state. A shard directory moved out of `shards/` while the learner runs (a quarantine) leaves the window and the validation subsets at their next refresh, and a `shard_vanished` event records it.

Policy surprise weighting follows KataGo too. Actors store `surprise` on every row with a policy target whose root a network evaluation expanded: the KL from the root's raw network prior to the recorded search policy, in nats. Roots expanded by an immediate win or a proof have no prior and store none. With `--surprise-weight w` the learner samples those rows unevenly within each game. The game's rows that store a surprise keep their total sampling weight, one per row, and split it, `1 - w` evenly and `w` in proportion to their KL. KataGo uses 0.5. Cheap rows and rows without a stored surprise keep weight 1, so a window of older shards samples as before, and the pacing count does not change. The weight only changes how often a row is drawn, never its loss weight. It cannot be combined with `regret_fraction`. The learner status reports `surprise_rows`, the training rows that store one. Index files written before the field existed are rebuilt only for shards whose manifest counts `surprise_rows`.

## Progress monitoring

`python python/dense_monitor.py --run runs/dense-v1 --out artifacts/live/training-monitor --baseline`
records a baseline once. Run the same command without `--baseline` for later snapshots. `--commands path`
records the actual service launch arguments; `--note "reason for the change"` adds a checkpoint-bound entry to
`changes.jsonl`. Snapshots include retained checkpoint settings, recent validation, bounded log summaries,
actor shard counts and root comparison credits, league opponents, and existing Six/Pulsatrix reports.
The collector defaults to the learner variant in `config.json`; specify `--variant` when the live learner
overrides it. It performs no model inference or extra evaluation games. Counter resets and session changes
are reported, and their first observations are excluded from work totals. Legacy logs cannot identify every
restart. Malformed log records are counted rather than silently treated as progress.

Validation records entropy-adjusted policy error separately for first and second stones and for positions
before ply 20, plies 20 through 59, and ply 60 onward. Unproven outcome error has the same phase split and
sample counts. Learner logs include the gradient norm before clipping, its clip scale, and weight decay.
These use existing training and validation passes. A changing replay or newest-source panel is not a fixed
comparison; snapshots identify its checkpoint. Lower policy error alone does not demonstrate stronger play.
The run's internal Elo does not establish its strength against an external engine.

## Book, restart and fork starts

`--book-fraction` starts that share of new games from the opening book's off-policy pool, with a random hex symmetry, and `--restart-fraction` from the proof pass's restart buffer. Preset stones produce no rows; search and training start after them. A tactical opening from `openings/tactical/` fixes the value target of the first position after its prefix, so a later blunder cannot contradict the opening's known result.

`--training-start-pool PATH` adds actor-only positions to the same uniform book-start draw, without changing the evaluation opening book or the configured book fraction. The JSON has `schema: "hexo-training-starts-v1"` and `starts`, each containing only `key`, `moves` and a `source` provenance object. `key` is `dense_openings.canonical(moves)[0]`. Starts must be legal, nonempty and nonterminal; duplicate keys have one draw slot, and an existing book start takes precedence. Prefixes at or beyond `max_plies` are excluded. The actor validates changed files once and records their SHA256 and source in `episode.book.training_start`. Their suite is `training-starts`, so their outcomes and lengths do not enter live-book statistics. These positions carry no imported winner, value or policy target. Continuations receive the usual fresh self-play supervision. Omitting the option preserves the existing book draw and digest.

Game forks follow KataGo. `--fork-early-fraction` forks that share of finished games at a placement drawn from an exponential with mean `fork_early_plies` (6). `--fork-anywhere-fraction` forks a share of the rest at a uniform placement of the game. At the fork point the actor draws between `fork_min_choices` (3) and `fork_early_choices` (12) or `fork_anywhere_choices` (36) random legal moves and lets the value head pick the best one for the side that plays it. The game's earlier moves plus that move start the worker's next game, ahead of any book or restart draw. A fork game is an ordinary game from there: no opening placements are sampled, and its prefix and forked move have no rows. Its episode records origin `fork` and `fork` {kind, ply, choices}, `ply` being the forked move's index, and shard manifests count `fork_games`. A validation game, a fork point past the game's end, a forked position at the ply cap, or a draw that includes a winning move gives no fork. Both shares are 0 by default.

## Actor search

Actors search on the hybrid scheduler ([search-scheduler-design.md](search-scheduler-design.md)) unless `--no-hybrid-scheduler` is given: native game graphs that keep up to `HYBRID_GAME_GRAPH` (1024) expanded nodes per game, one model-keyed inference queue, and `hybrid_proof_workers` (12) CPU proof workers that may take `hybrid_proof_budget` (0.1) of each graph owner's time, their proof loops reusing the solver's stamps of earlier certificates (`hybrid_proof_stamps`, on; `--no-hybrid-proof-stamps` turns it off). `hybrid_proof_workers` is the most that serve: every 5 s the actor's `ProofSizer` (python/hybrid_selfplay.py) reads how long inference had a free batch slot and no ready row (starvation) and how long rows waited behind full flights (backlog). Starvation over 20% of the window parks a quarter of the serving workers, down to `hybrid_proof_floor` (2). Only starvation under 5% with backlog for at least half the window, or at least 128 ready rows at its end, wakes one. After a change the count holds for 10 s; a change that reverses the last one within a minute of its hold ending doubles the hold, up to 160 s. Parked workers keep their solver tables, so waking one is cheap. A floor at or above `hybrid_proof_workers` fixes the count. The machine's processor busy share is reported but does not steer. The actor status shows the serving count, its changes, the current hold and the last window under `hybrid_scheduler.proof_workers`. The older per-query solver budgets (`solver_*_nodes`), `pv_check` and `proven_line_rows` belong to the Python-coordinated search of `python/neural_search.py` and are refused unless `hybrid_scheduler` is off. An actor without the tactical solver build runs with no proof workers and logs a warning event.

`hybrid_producers` threads search, by default half as many as the machine has logical processors and at most 16. The games of one network are split over half of them (`hybrid_model_producers`), so that a new network's games start while the last games of the old one finish. With historical games it is a quarter, which leaves room for two opponents. The [threat solver](threat-solver.md) makes these threads the limit. With the six-block [strip network](strip-networks.md), 256 simulations and an RTX 3070 Ti, on a PC busy with other work, an actor made 221 placements a second with 8 threads and 309 with 12, the games split over all of them. Without the solver it made 534 with 8.

All of a position's simulations go to the position itself (`hybrid_views` 1), in slices of 128 (`hybrid_quantum`) in which its halving compares the candidates. A simulation knows the results of nearly all before it, and many end at positions that need no evaluation. PUCT selects below the root (`puct`, `urgency`) and a floor under the Q range (`q_range_floor`) keeps the targets honest ([neural-search.md](neural-search.md)). Actors used to spread the simulations over eight views, the position and positions below it, in slices of 32, without PUCT and without a floor. A `config.json` that names the old values keeps them until the actors get `--hybrid-views 1 --hybrid-quantum 128`; settings it does not name take today's defaults.

A search of 8,192 simulations judged the policy targets of 393 self-play positions of network 565000, each the mean of three searches with 256 simulations. The value given up is how much more the best move is worth than the target's average move, on the scale from -1 to 1. The surprise is the target's cross-entropy with the best move, in nats. In brackets, the difference from the old search with its 95 percent interval:

| Target | Evaluations a search | Value given up | Surprise |
|---|---:|---:|---:|
| The network's policy | | 0.109 | 2.65 |
| Old search | 227 | 0.082 | 2.71 |
| Default search without the floor | 171 | 0.061 | 2.84 (+0.13 ± 0.25) |
| Default search | 171 | 0.062 (-0.019 ± 0.005) | 2.48 (-0.22 ± 0.13) |

Without the floor a target can put nearly all its weight on one move although the moves' values hardly differ, and so rule out the best one. A small network on the CPU played 170 Elo [147, 194] stronger with the default search than with the old one, both drawing root candidates as self-play does (256 simulations, 500 pairs). Alone, the floor changed its strength by -9 ± 20 Elo and 16 candidates instead of 8 by -14 ± 20 (400 pairs). With nearly these settings, [the flat engine](gpu-kernels.md) and network 565000, but before the threat solver, an actor made 241 placements a second on an RTX 3070 Ti, against 128 with the old search.

## Kernels

`--net-kernels fused` on the learner, actors and evaluator selects the Triton kernels described in [gpu-kernels.md](gpu-kernels.md). Checkpoints load in either mode.

## Throughput

Measured on the RTX 3070 Ti with a read-only copy of the run at `reset/195000` (batch 256, `--net-kernels fused`, idle machine):

| | samples/s |
|---|---:|
| learner at 0341850 (three runs) | 746, 785, 808 |
| learner at 267e9ef (two runs) | 1010, 1011 |
| same day as the next row, at df8f8ee (two runs) | 926, 943 |
| channels-last training (two runs) | 1135, 1158 |

A steady export takes 31 s instead of 35 s, so a 2500-step export cycle trains about 960 samples/s instead of 750. Before, the training thread stalled 2.8 s every 30 seconds rebuilding replay priorities, buckets were padded to 16 rows (25% more cells than the rows hold), each batch was read from the worker pipe on the training thread, and the line convolution and pooling took 29% of the GPU step. Two 1500-step runs from the same checkpoint give the same training losses and validation metrics within their noise.

With `--net-kernels fused` the learner trains channels-last: cuDNN no longer converts every convolution's operands to NHWC and back (about a tenth of the GPU step), and the tap gradients of the line convolution are reduced over position tiles of all taps at once (178 ms per ten steps instead of 436). Saved-batch steps run at 1210 to 1218 samples/s against 985 to 989 for main. Two 1500-step runs per arm from the same checkpoint give training losses within the spread of their 20-step logs and the same exported validation metrics within the arms' own run-to-run spread.

A restart reads the shards through an index in `<run>/cache/shards/` (about 2 GB for the live run's 6,071 shards). The first learner start builds it with eight worker processes; later starts reuse it and rebuild only shards whose files changed. On the same copy, launch to the first logged step took 217 and 381 s without the index and 32 to 44 s with it (88 s while it was being built); the first export, which builds the validation sets, took 276 and 292 s without it and 37 to 40 s with it.
