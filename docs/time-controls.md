# Timed matches and bot API

Bubble supports Absolute and Fischer clocks. One allowance covers solving, both stones and the response. A winning first stone ends the game. An unfinished half-turn retains the same clock and earns no increment yet.

## Start the API

Install the API extra alongside the learning dependencies. This feature requires the existing matching native libraries and adds no native ABI.

```sh
python -m pip install -e ".[learning,api]"
python python/timed_api.py --run runs/dense-v1 --checkpoint champion --device cuda --net-kernels fused --port 8790
```

`--model path/to/ema.pt` selects a file. `--device cpu` avoids GPU inference. Without a model or run, Drip, the handwritten engine, plays. Engines load and warm before game clocks start. The service binds to localhost. `GET /models` lists the existing play picker selections. Records go to `artifacts/timed-matches`, selectable with `--out`; run data is read only.

For shared prebuilt libraries, `HEXO_NATIVE_DIR` selects the C++ library directory and `HEXO_TACTICAL_PACKAGE` selects the complete tactical package. The solver still verifies its library and source hashes. An older search ABI cannot validate current search code.

## Pass the clock to Bubble

`POST /bot` accepts ordered history and clock balances, in milliseconds:

```json
{
  "history": [[0, 0]],
  "clock": {"cross_ms": 180000, "circle_ms": 179250, "increment_ms": 2000},
  "time_limit_ms": 30000
}
```

The optional per-turn cap restricts the remaining clock further. The response includes complete `moves`, model identity, work counters, proof status and the selected allowance. Omit `clock` for a fixed move-time request. `/analyze` runs the same search without committing a move to any match.

Chess UCI sends balances and increments with `go wtime ... btime ... winc ... binc ...`. The engine subtracts elapsed time locally while thinking. The host owns the actual clocks and timeout result. Bubble follows those semantics. [UCI specification](https://backscattering.de/chess/uci/).

The Six server honors `go movetime`, reads commands during search and returns a complete legal turn on `stop`. Full clocks use `xtime`, `otime`, `xinc`, `oinc`, or the UCI clock names with white mapped to cross. `isready` remains responsive. Coordinates retain the Six format.

Timed Six search follows the clock by default. `--simulations` adds an optional cap for each complete turn.

```sh
python python/six_engine.py serve --run runs/dense-v1 --device cuda --net-kernels fused
```

```text
position radius 8 moves 0 0
go xtime 180000 otime 179250 xinc 2000 oinc 2000
```

## HTTTX

The service exposes `GET /capabilities.json`, `POST /stateless/v1-alpha/turn` and WebSocket `/bws/v1-alpha/game`. Standard HTTTX allowances are seconds, named `time_limit` for HTTP and `move_time_limit` for WebSocket. The standard has no remaining-clock or increment fields. [HTTTX definitions](https://github.com/hex-tic-tac-toe/htttx-bot-api/tree/37d2385f1016abe8b25798238a7d0c4a17a25dda/definitions).

Capabilities advertise `meta.x-bubble.clock_config: "v1"`. A client that recognizes it sends this configuration before a standard move request:

```json
{
  "type": "config",
  "x-bubble-clock": {
    "version": 1,
    "cross_ms": 180000,
    "circle_ms": 179250,
    "increment_ms": 2000
  }
}
```

```json
{"type":"move_request","side":"o","previous":[],"request_id":1,"move_time_limit":30}
```

Bubble consumes the snapshot once, deducts time since receiving it and continues counting locally. Send a new snapshot before the next request. Send Bubble configuration only to bots that advertise it. These fields use the standard's `x-` convention for custom configuration.

WebSocket sessions retain ordered history. `previous` supplies confirmed moves, including the bot's earlier suggestion. The bot waits for that confirmation before committing its proposed turn. `interrupt` discards the request and rolls back its `previous` moves. Request IDs increase within a connection; abandoned replies cannot change the position. `eval_request` returns an evaluation without a committed turn.

To set an opening, configure `x-bubble-history` with ordered coordinates, then send `setup`. Capabilities advertise `history_config: "v1"`. Standard setup uses the origin board. Stateless reconstruction can change the previous-turn features used by the dense net, so use ordered sessions for comparable dense games.

First-stone wins and final half-turns retain the behavior merged in [#228](https://github.com/Tomodovodoo/HeXO/pull/228) and [#229](https://github.com/Tomodovodoo/HeXO/pull/229). The HTTP adapter also accepts the origin turn and the remainder of a half-turn, returning the actual legal placements.

## Clocked matches and live time

`POST /matches` accepts:

```json
{
  "players": {
    "cross": {
      "kind": "bubble",
      "checkpoint": "champion",
      "search": {"enabled": true, "root_samples": 16},
      "solver": {"enabled": true, "workers": 2},
      "net_kernels": "fused"
    },
    "circle": {"kind": "human"}
  },
  "time_control": {"base_ms": 180000, "increment_ms": 2000}
}
```

Players can be `human`, `bubble`, `drip`, `six` with `command`, or `htttx` with `url`. The HTTP opponent requires a stateless capability and receives a host-allocated limit. Bubble gets full balances. `champion` and `newest` resolve to a model hash before play. On a GPU whole turns compete for a Bubble turn's clock ([below](#a-clocked-turn)). On a CPU, under a cap of fewer than 4,096 simulations or with one of the settings `views`, `pass_simulations`, `root_samples` and `choice`, Bubble searches its stones one after the other on the hybrid scheduler ([search-scheduler-design.md](search-scheduler-design.md)): a native game graph kept across turns, batched inference and time-sliced proofs on CPU workers. `search.enabled: false` plays the network's raw policy instead, one forward per stone; with the solver on, a root proof of at most a quarter of the turn comes first. `search.max_simulations` optionally caps a turn's search; otherwise the clock ends it. `search.choice` is `policy`, the improved policy's best move, or `gumbel`, the winner of the last pass's halving. `views`, `pass_simulations` and `root_samples` shape a search a stone. `puct`, `urgency`, `threat_nodes`, `gumbel_scale`, `q_range_floor`, `round_overlap` and `in_flight` are the settings of the graphs in either search ([neural-search.md](neural-search.md)); `SEARCH` in `timed_engine.py` and `TREE` in `turn_search.py` hold the defaults. `solver.workers` (default 2) sets the proof workers of a search a stone and `solver.budget` (default `PROOF_BUDGET` in `timed_engine.py`) the share of the graph owner's time proof steps may take; both need search and solver on. The same keys work in `timed_match.py --a-settings`. Any other `search` or `solver` key is refused. A saved specification that still holds `search.hybrid_scheduler`, `solver.nodes` or `solver.leaf` loads without them.

Creation returns HTTP 202, a `match_id` and `preparing` state. Poll until `ready`, then start. The initial history defaults to the origin. An optional `history` supplies an opening; `turn_cap_ms` adds a maximum time per turn.

| Route | Action |
| --- | --- |
| `POST /matches/{id}/start` | Start engines and clocks |
| `GET /matches/{id}` | Position, placements remaining, clocks, result and thinking |
| `POST /matches/{id}/place` | Human placement with `q`, `r`, `turn_id`, `revision` |
| `POST /matches/{id}/turn` | Human turn with `pieces`, `turn_id`, `revision` |
| `POST /matches/{id}/pause` | Charge elapsed time and cancel search |
| `POST /matches/{id}/resume` | Resume without increment |
| `POST /matches/{id}/resign` | Resign the supplied `side`, `x` or `o` |
| `GET /matches/{id}/events` | Server-sent events, four updates per second |
| `GET /matches/{id}/notation` | HTTTX export |

The host charges queueing and transport until receipt of a complete legal response. A response at or after its deadline loses on time, including a winning move. Apply increment once after turn completion. Opening placements receive no artificial increments. Pause retains the charged balance and any half-turn, and invalidates the old request.

Events include `cross_ms`, `circle_ms`, `increment_ms`, `running`, request identifiers, state and optional thinking. A UI can interpolate between events with its own monotonic clock. The host decides timeout. On service restart, saved unfinished matches load paused. An explicit resume prepares their engines again.

## The play page

The play page (docs/play.md) uses these clocks for a single game and for tournaments: Turn is `{"mode": "move"}`,
Absolute and Fischer are `{"mode": "game"}` without and with an increment. On the static page the browser session
keeps the same clock and gives Bubble, Drip, Seal and Six (browser) the same allowance; Strix and Shrimp play a
fixed budget and are refused.

## Timed comparisons and records

```sh
python python/timed_match.py --run runs/dense-v1 --a main/132500 --b main/115000 --tc 180+2 --pairs 50 --device cuda --net-kernels fused --out artifacts/timed-matches/132500-v-115000
```

`180` is Absolute and `180+2` is Fischer, in seconds. `--opening file.htttx` supplies a position. Each pair swaps colors. `--b-command` selects a Six opponent; `--b-url` selects an HTTP HTTTX opponent. `--a-settings` and `--b-settings` take a JSON file of `search` and `solver` keys for that Bubble, for example `{"solver": {"enabled": false}}` to play without proofs. One game runs at a time so unrelated inference queues do not consume the competitors' clocks.

Each match saves its specification, append-only events, final JSON and notation. Identities include the model, source revision, settings and native-library hashes. Timeout, illegal reply and engine crash are explicit outcomes. Placement caps are censored. Results stay outside the fixed-simulation league.

When a restored match reloads its engines, it refreshes their identities in the specification and records both the old and new identities in the event log.

Notation records `version`, `utcdatetime`, players, control, winner and `endreason[time]` for timeout. It preserves a one-stone final turn. Its control grammar does not explicitly name units; Bubble uses seconds in text and milliseconds in JSON. Detailed clocks and finish reasons absent from notation remain in JSON. [Notation specification](https://github.com/hex-tic-tac-toe/hexagonal-tic-tac-toe-notation/blob/15bb7877ae020d661497e332adf0810d00d24e3e/README.md).

## A clocked turn

A search a stone gives the first stone its time before it knows the second, and one thread searches for one position. To
fill the GPU's batches that thread has to work on seven other positions as well. `turn_search.py` compares whole turns
instead, all stones of a turn at once.

1. One simulation at the position itself finds the turns that win on the spot, and a position that is lost.
2. The network's best 16 first stones get 48 simulations each. They rank the second stones, so that the pairs can be
   sorted by the policy of both.
3. The best 72 turns get a game graph each, whose root is the position after the turn. Twelve threads search six of
   these graphs each. A graph has 8 evaluations pending while many turns are left and 32 at the end.
4. The better half goes on with about twice the simulations each, by value and, while the values rest on little, by
   policy. The rungs take the same time. The last 4 turns share the rest of the clock, half as much again as a rung.

A turn is worth what the opponent's search after it expects of its best reply. A turn that is proven lost drops out for
the next in line, and one that wins by force ends the search. When every turn that was tried loses, the longest defence
is played. The graphs stay for the game and forget the position at the next turn.

Four more threads ask the [threat solver](threat-solver.md) with far larger budgets than a graph has for a position. For
the position itself it looks for a win by force and for a threat of the opponent's, which a turn then has to meet. After
each turn that goes on to the second rung it looks for a win of the opponent's, with 65,536 nodes and eight times as many
for a finalist. Most answers take a few milliseconds.

## Allocation and interruption

Controls with fractional seconds remain in JSON because notation specifies integer controls.

An external opponent must supply its own move. If it exceeds the allocated response time, the JSON result records `engine_timeout`, or `time` if the game clock expired too. The host never substitutes its legal fallback for an opponent's reply.

The initial normal allowance divides remaining time and expected increments over 20 own turns. Its hard cap allows at most three normal work allowances plus the return reserve and never spends future increment. A searching Bubble turn reserves 20 ms to finalize its root and return the move; other engines reserve 10 ms. Fixed move-time requests use their supplied allowance inside that reserve. These are initial settings, not measured optimal values.

A factorial match of a small network on the CPU measured two of the search defaults at 2,048 simulations a stone (200 pairs): playing the improved policy's best move instead of the last pass's winner is worth 80 Elo [45, 116], and PUCT below the root 39 [4, 75] with 11% fewer evaluations. Leaving out the root's Gumbel draws changed 12 ± 35.

The worker publishes a complete legal candidate before any search and replaces it only with complete legal turns. While whole turns compete these are the best turn so far whenever a rung opens. At the search deadline the searches that run are stopped and count with what they have.

A search a stone gives the first stone 60% of normal time and the second the rest. It publishes each finished root, and for the second stone each progress snapshot of its comparison. At the search deadline the service stops admitting work and the turn waits until the response deadline for the root's final choice; without one it keeps the latest progress candidate or the legal fallback. A persistent worker owns the model and keeps the turn's graphs and proof pool for the next turn while the model and settings agree. The controller can return the newest candidate while the worker drains, and generation IDs discard late results.

On CUDA the worker prepares its inference (the flat engine of [gpu-kernels.md](gpu-kernels.md), or captured graphs for a network that engine does not compute) and plays one 64-simulation turn a stone at a time and one of 4,096 simulations with whole turns before it reports ready, so the first clocked turn does not pay for packed inference start-up. The controller and host enforce the response deadline. This is not a hard real-time operating-system guarantee.

CPU verification covers half-turn accounting, single increments, pause/resume, timeout precedence, restoration, WebSocket rollback and clocks, responsive Six commands, hybrid turn deadlines and a real dense worker using a tiny CPU checkpoint. Training and production evaluation need no restart. Start the new API or restart an existing Six/play adapter to load the new Python code.
