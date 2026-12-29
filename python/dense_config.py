"""Configuration, status and event helpers shared by dense processes.

config.json is written once. CLI overrides apply only to their process.
Run files and launch commands are documented in docs/dense-training.md.
"""
import argparse
from dataclasses import dataclass, asdict, field, fields, replace
import json
import os
from pathlib import Path
import time

from dense_stats import PROTOCOL_DEFAULTS
from legacy.train import write_json

SCHEMA = 'hexo-dense-run-v1'
METRICS_SESSION = str(time.time_ns())


@dataclass(frozen=True)
class ModelSettings:
    blocks: int = 6
    channels: int = 96
    pool_every: int = 3
    line_length: int = 11
    value_hidden: int = 128
    head_channels: int = 32
    aux_heads: bool = True
    block: str = 'pre'  # hexnet.HexNetConfig.block
    line_blocks: str = ''  # hexnet.HexNetConfig.line_blocks


# Expanded nodes a hybrid actor game keeps. Forward self-play never revisits
# positions it has played past, so least-recently-used eviction drops those first;
# at 128 slots 1024 cut peak memory from 10.6 to 7.8 GB and raised placements/s.
HYBRID_GAME_GRAPH = 1024


# Settings of actors and evaluation that a search tree takes by name (neural_search.NeuralSearch).
SEARCH = 'q_range_floor', 'gumbel_scale', 'puct', 'urgency', 'threat_nodes'


def search_options(settings):
    """The SEARCH settings that `settings` has, as a tree's keywords."""
    return {name: getattr(settings, name) for name in SEARCH if hasattr(settings, name)}


def check_search(settings):
    if not 0 <= settings.q_range_floor <= 2:
        raise ValueError('q_range_floor must lie in [0, 2]')
    if any(not 0 <= value < float('inf') for value in search_options(settings).values()):
        raise ValueError(f'{", ".join(SEARCH[1:])} must be finite and nonnegative')


@dataclass(frozen=True)
class ActorSettings:
    games_in_flight: int = 128
    leaf_batch: int = 256
    native_feed: bool = False    # compiled selection, context cache and batch installation
    native_packing: bool = False # native crop packing/output decoding; requires native_feed
    hybrid_scheduler: bool = True # persistent native owners, one model-keyed inference queue; False: neural_search trees
    hybrid_round_barrier: bool = False # explicit root sets, drain only before halving
    # Threads that search, and how many of them split one model's games. 0 chooses (producers): half the logical processors,
    # and half of those threads, so that a new network's games start while the last games of the old one finish. With
    # historical games it is a quarter, which leaves room for two opponents.
    hybrid_producers: int = 0
    hybrid_model_producers: int = 0
    hybrid_quantum: int = 128
    hybrid_views: int = 1
    hybrid_depth: int = 8
    hybrid_proof_workers: int = 12 # most CPU proof workers shared by every producer's live games
    hybrid_proof_floor: int = 2 # fewest serving proof workers when the GPU waits for rows (hybrid_selfplay.ProofSizer); at or above hybrid_proof_workers fixes the count
    hybrid_proof_slice_ms: int = 8
    hybrid_proof_budget: float = .1 # share of each graph owner's time proof steps may take before it stops admitting jobs (docs/search-scheduler-design.md)
    hybrid_proof_stamps: bool = True # proof loops reuse the solver's stamp library of earlier certificates (tactical_proof stamps)
    full_sims: int = 64          # recorded policy targets come from these searches
    cheap_sims: int = 12         # value-only positions; no policy row
    full_fraction: float = .25   # KataGo playout-cap randomization share
    full_turns: bool = False     # a turn's second stone repeats its first stone's full or cheap draw
    search_budget_jitter: float = 0. # uniform fractional band around each full/cheap budget; keeps its mean
    solver_free_fraction: float = 0. # per-game hybrid cohort without threat solver, frontier proofs or certificate reuse
    # Deep-side self-play cohort: in a game drawn with probability deep_fraction (own-model games only), one random
    # side makes every search full, at deep_multiplier times full_sims (same jitter band) with deep_root_samples
    # (0 = root_samples). It plays the attacks the other side misjudges; both sides train.
    deep_fraction: float = 0.
    deep_multiplier: float = 8.
    deep_root_samples: int = 0
    root_samples: int = 16       # Gumbel m
    cheap_root_samples: int = 4  # leave cheap searches enough visits to descend beyond the root
    max_plies: int = 256
    tactics: bool = True         # exact win/must-block classification inside the tree
    search_graph: bool = False   # share transposed turn contexts and proven positions (neural_search graph)
    search_choice: str = 'gumbel'  # final move: Gumbel score or highest improved search policy ('policy')
    q_range_floor: float = .3    # least Q range of the completed-Q rescale, 0 to 2 (neural_search); 0 keeps mctx's
    puct: float = 1.8            # > 0: PUCT with this constant selects below the root (neural_search)
    urgency: float = .7          # PUCT's first-play reduction (neural_search)
    threat_nodes: int = 64       # with tactics, what the threat solver may spend on a new position (neural_search); 0 = no solver
    root_noise: float = 0.       # full searches' noise share of root sampling, [0, 1) (neural_search); 0 = prior
    root_noise_concentration: float = 0.  # 0: uniform noise; > 0: shaped Dirichlet noise of this total concentration
    # Full searches' root sampling temperature (dense_selfplay.root_temperature): root_temperature_early at ply 0,
    # decaying toward root_temperature with a half-life of root_temperature_halflife placements; 1 and 1 = the prior.
    root_temperature_early: float = 1.
    root_temperature: float = 1.
    root_temperature_halflife: float = 38.
    # game_graph > 0: each game's trees are shared game graphs (neural_search.GameGraph) keeping at most that many
    # expanded nodes between searches; 0 keeps one tree per model, pruned on every advance. pv_check (needs a game
    # graph): share of a full search's simulations its principal-variation check takes (neural_search.Recheck).
    # With hybrid_scheduler, 0 takes HYBRID_GAME_GRAPH (graph_nodes).
    game_graph: int = 0
    pv_check: float = 0.
    cache_positions: int = 4096
    shard_games: int = 32
    opening_random_plies: float = 2.  # mean of an exponential; sampled from the search policy
    early_prior_fraction: float = 0.  # chance per early trained placement to play the cached raw prior, not search policy
    early_prior_plies: int = 24        # absolute placement cutoff, also for book/restart/fork games
    # Checkpoint the actor plays (dense_selfplay.resolve): 'champion' (champion.json), 'newest' (newest complete
    # checkpoint of learner.variant) or 'newest_veto' (actor.json: newest unless the evaluator vetoed it).
    model_source: str = 'newest_veto'
    historical_fraction: float = 0.   # share of games in flight against a frozen rated checkpoint
    historical_weighting: str = 'pfsp'  # 'pfsp': weight (1-p)^2, p = champion's expected score; 'uniform'
    historical_pool: int = 8          # distinct historical opponents loaded at once, redrawn per shard
    # Cooperative GPU sharing (dense_selfplay.Yield): workers stop searching while a training learner's
    # samples_per_row is below yield_below * learner.samples_per_row and resume at yield_resume * it.
    yield_below: float = .9       # 0 disables
    yield_resume: float = .975
    yield_check_seconds: float = 30.
    # True: also pause while a learner with phase_rows > 0 is waiting for actors, training or exporting,
    # acknowledging token-held phases after queued GPU work finishes (dense_selfplay.Yield).
    phase_follow: bool = False
    # Solver points inside the search (dense_solver), node budgets; 0 = off. root: forced-win check at each turn
    # start, a proof decides the turn played; finalists: defence check of the k best mid-turn candidates at the last
    # halving boundary, a proven opponent win eliminates the candidate; threat: the opponent's forced win on a
    # flipped turn orders the root samples. solver_async: one awaited worker process instead of in-process queries
    # (identical results).
    solver_root_nodes: int = 0
    solver_finalists: int = 0
    solver_finalist_nodes: int = 0
    solver_threat_nodes: int = 0
    solver_leaf_nodes: int = 0  # opt-in verified forced-win check before evaluating a new leaf; 10 ms per query
    solver_defence: bool = False  # verify certificate-derived turns, admit survivors and bonus them at the root
    solver_defence_candidates: int = 8
    solver_async: bool = True
    # Scheduling of those queries (dense_solver.Schedule). solver_fixed_budgets: every query spends its point's fixed
    # budget and every verdict is awaited (reproducible; evaluation always runs this way). Off: budgets follow the
    # measured slack (solver_slack_fraction of each point's lead time less GUARD_MS, net of queued work), clamped to
    # [solver_min_nodes, solver_cap_nodes]; with solver_gate_weight > 0 forcing material scales them by
    # 1 + weight * g up to solver_gate_cap_nodes; a verdict may cost the loop solver_overrun_fraction of the step
    # time in waits before its game is deferred. solver_workers: foreground worker processes. solver_follow: a side
    # with a proof plays its certificate and every proof labels the rows it decides; solver_deep_nodes (needs
    # solver_follow): background proof of each committed turn, its fixed budget and adaptive minimum, adaptive cap
    # solver_deep_cap_nodes, on one extra idle-priority worker.
    solver_fixed_budgets: bool = True
    solver_workers: int = 1
    solver_slack_fraction: float = .95
    solver_overrun_fraction: float = .05
    solver_min_nodes: int = 32
    solver_cap_nodes: int = 512
    solver_gate_cap_nodes: int = 8192
    solver_gate_weight: float = 0.
    solver_deep_nodes: int = 0
    solver_deep_cap_nodes: int = 65536
    solver_follow: bool = False
    solver_table_mb: int = 32   # adaptive budgets: resident solver table per worker and attacker colour (tactical_proof)
    # End a game at a verified proof (dense_selfplay.SelfPlayGame.adjudicate, reason 'proven'); proven_line_rows also
    # appends the certificate's forced line as search-free rows with exact values.
    adjudicate_proven: bool = False
    proven_line_rows: bool = False
    # Restarts (dense_selfplay.Restarts): a self-play game starts with probability restart_fraction from a position
    # of restarts.json, drawn with probability proportional to regret^(1/restart_temperature); 0 = never.
    # restart_saving_weight multiplies that weight for 'defence' entries with a saving turn: the loser's last turn
    # that could still hold the attack (dense_solve lookback).
    restart_fraction: float = 0.
    restart_temperature: float = 1.
    restart_saving_weight: float = 1.
    book_fraction: float = 0.  # share of all games starting from live off-policy book positions
    training_start_pool: str = ''  # optional actor-only JSON starts, drawn with the existing book_fraction
    # Game forks (dense_selfplay.Forks, KataGo's early and anywhere forks): a finished game forks with probability
    # fork_early_fraction at placement floor(Exp(mean fork_early_plies)), else with probability fork_anywhere_fraction
    # (a second draw) at a uniform placement of the game, into the best of fork_min_choices to fork_early_choices or
    # fork_anywhere_choices random legal moves by the value head; the fork is the worker's next game. 0 = never.
    fork_early_fraction: float = 0.
    fork_anywhere_fraction: float = 0.
    fork_early_plies: float = 6.
    fork_early_choices: int = 12
    fork_anywhere_choices: int = 36
    fork_min_choices: int = 3
    net_kernels: str = 'reference'  # opt-in Triton features, normalization and inference LineConv
    cuda_graphs: bool = False  # reuse bounded CUDA graphs for frozen fused actor models

    @property
    def producers(self):
        """The threads that search and how many of them split one model's games."""
        threads = self.hybrid_producers or min(16, max(2, (os.cpu_count() or 2)//2))
        return threads, self.hybrid_model_producers or max(1, threads//(4 if self.historical_fraction else 2))

    @property
    def graph_nodes(self):
        """Expanded nodes each game graph keeps: game_graph, or HYBRID_GAME_GRAPH for a hybrid actor at 0."""
        return self.game_graph or (HYBRID_GAME_GRAPH if self.hybrid_scheduler else 0)

    def __post_init__(self):
        if not 0 <= self.deep_fraction <= 1 or not 1 <= self.deep_multiplier < float('inf')                 or not 0 <= self.deep_root_samples <= 1024:
            raise ValueError('deep_fraction must lie in [0, 1], deep_multiplier be finite and at least 1, '
                             'deep_root_samples in [0, 1024]')
        if self.deep_fraction:
            center = round(self.full_sims*self.deep_multiplier)  # as SelfPlayGame.plan draws the deep budget
            if max(center+int(center*self.search_budget_jitter), int(self.graph_nodes*self.deep_multiplier)) >= 2**31:
                raise ValueError('deep_multiplier makes the deep search budget or graph cap overflow a native int')
        if self.hybrid_round_barrier and not self.hybrid_scheduler:
            raise ValueError('hybrid_round_barrier requires hybrid_scheduler')
        if not 0 <= self.hybrid_producers <= 16 or not 4 <= self.hybrid_quantum <= 128 or not 1 <= self.hybrid_views <= 64 or not 1 <= self.hybrid_depth <= 32:
            raise ValueError('Invalid hybrid scheduler producer, quantum, view or depth setting')
        if (not 0 <= self.hybrid_proof_workers <= 16 or not 1 <= self.hybrid_proof_floor <= 16
                or not 0 < self.hybrid_proof_slice_ms <= 1000 or not 0 < self.hybrid_proof_budget <= 1):
            raise ValueError('Invalid hybrid proof worker, slice or budget setting')
        if self.hybrid_scheduler and (self.pv_check or self.proven_line_rows or
                any((self.solver_root_nodes,self.solver_finalist_nodes,self.solver_threat_nodes,
                     self.solver_deep_nodes,self.solver_leaf_nodes))):
            raise ValueError('hybrid_scheduler uses frontier slices instead of legacy solver budgets, PV checks or '
                             'certificate line rows; set hybrid_scheduler to false for those')
        producers, share = self.producers
        if not 1 <= share <= producers:
            raise ValueError('hybrid_model_producers must lie between one and hybrid_producers')
        if self.hybrid_scheduler and self.historical_fraction and producers < 2*share:
            raise ValueError('Hybrid historical games require two models of producers within hybrid_producers')
        if self.hybrid_scheduler and (not 1<=self.games_in_flight<=1024 or not 1<=self.leaf_batch<=1024):
            raise ValueError('Hybrid game slots and inference batches must lie in [1, 1024]')
        if self.native_packing and not self.native_feed:
            raise ValueError('native_packing requires native_feed')
        if self.native_feed and self.solver_leaf_nodes:
            raise ValueError('native_feed does not support synchronous per-leaf proof queries')
        if self.search_choice not in ('gumbel', 'policy'):
            raise ValueError('search_choice must be gumbel or policy')
        if not 0 <= self.early_prior_fraction <= 1 or self.early_prior_plies < 0:
            raise ValueError('early_prior_fraction must lie in [0, 1] and early_prior_plies be nonnegative')
        if not 0 <= self.search_budget_jitter < 1:
            raise ValueError('search_budget_jitter must lie in [0, 1)')
        if not 0 <= self.solver_free_fraction <= 1 or self.solver_free_fraction and not self.hybrid_scheduler:
            raise ValueError('solver_free_fraction must lie in [0, 1] and requires hybrid_scheduler')
        check_search(self)
        if not 0 <= self.root_noise < 1:
            raise ValueError('root_noise must lie in [0, 1)')
        if not 0 <= self.root_noise_concentration < float('inf'):
            raise ValueError('root_noise_concentration must be finite and nonnegative')
        if not all(0 < t < float('inf') for t in (self.root_temperature_early, self.root_temperature,
                                                 self.root_temperature_halflife)):
            raise ValueError('root temperatures and their half-life must be finite and positive')
        if self.game_graph < 0 or not 0 <= self.pv_check < .5 or self.pv_check and not self.game_graph:
            raise ValueError('game_graph must be nonnegative and pv_check in [0, 0.5) with a game graph')
        if self.cheap_root_samples < 1 or self.solver_leaf_nodes < 0:
            raise ValueError('cheap_root_samples must be positive and solver_leaf_nodes nonnegative')
        if self.net_kernels not in ('reference', 'fused'):
            raise ValueError('net_kernels must be reference or fused')
        if self.cuda_graphs and self.net_kernels != 'fused':
            raise ValueError('cuda_graphs requires net_kernels=fused')
        if not 0 <= self.restart_fraction <= 1 or not self.restart_temperature > 0:
            raise ValueError('restart_fraction must lie in [0, 1] and restart_temperature must be positive')
        if not 0 < self.restart_saving_weight < float('inf'):
            raise ValueError('restart_saving_weight must be positive and finite')
        if not 0 <= self.book_fraction <= 1 or self.book_fraction+self.restart_fraction > 1:
            raise ValueError('book_fraction and restart_fraction must be nonnegative and sum to at most 1')
        if self.training_start_pool and not self.book_fraction > 0:
            raise ValueError('training_start_pool requires book_fraction > 0')
        if (not 0 <= self.fork_early_fraction <= 1 or not 0 <= self.fork_anywhere_fraction <= 1
                or not self.fork_early_plies > 0
                or not 1 <= self.fork_min_choices <= min(self.fork_early_choices, self.fork_anywhere_choices)):
            raise ValueError('fork fractions must lie in [0, 1], fork_early_plies must be positive and '
                             'fork_min_choices between 1 and both choice limits')


VALUE_TARGETS = ('outcome', 'td', 'calibrated')


@dataclass(frozen=True)
class LearnerSettings:
    variant: str = 'main'
    batch: int = 256
    optimizer: str = 'adamw'
    lr: float = 3e-4
    warmup_steps: int = 300
    weight_decay: float = 1e-2    # decoupled (AdamW), conv and linear weights only
    grad_clip: float = 1.
    ema: float = .999
    samples_per_row: float = 4.   # training presentations per retained row
    # Phased schedule (dense_learn.Phase); 0 = train whenever the pacing allows. > 0: idle (stage 'phase-idle')
    # until the untrained backlog (dense_learn.backlog) reaches phase_rows rows, then train until the pacing limit.
    phase_rows: int = 0
    phase_export: bool = False  # collect enough pacing credit to train through the next checkpoint export
    phase_actors: int = 0       # wait for workers 0..N-1 to acknowledge drained GPU work before a phase
    window_min_rows: int = 100000  # counts full-search rows only
    window_expand_per_row: float = .4
    window_taper: float = .65
    window_capacity: int = 2000000
    recency: float = 0.
    regret_fraction: float = 0.  # share of training batches drawn from the proof restart buffer
    # KataGo's policy surprise weighting (dense_data.ReplayWindow.surprise_weights): this share of each game's
    # full-search sampling weight follows the rows' stored KL from the network prior to the search policy; 0 = off.
    surprise_weight: float = 0.
    # Sampling weight of training rows from sparring shards (manifest identity 'sparring', dense_sparring) relative
    # to every other row; with sparring imitation those rows carry the engine's placements as policy targets.
    sparring_weight: float = 1.
    bootstrap_weight: float = 1.  # weight of TD(lambda) value rows from capped games; 0 = mask
    bootstrap_full_only: bool = False  # True: chain TD(lambda) through full-search root values only
    cheap_value_weight: float = .25    # value weight of cheap-search rows
    # Probability that an ordinary cheap row (no full search, no exact label) enters the training index and the
    # pacing count; decided per row from the run seed (dense_data.ReplayWindow). 1 = every row.
    cheap_row_fraction: float = 1.
    td_lambda: float = .9
    # Value target of finished games (dense_data.value_targets): 'outcome' = the hard outcome; 'td' = TD(outcome_lambda)
    # from the outcome through the root values, KataGo-style; 'calibrated' = P(win | root value, plies remaining)
    # refitted from the newest calibration_games finished games at every export (dense_learn.Learner.calibrate).
    # 'td' and 'calibrated' honour bootstrap_full_only like the capped-game chain.
    value_target: str = 'outcome'
    outcome_lambda: float = .98
    calibration_games: int = 4000
    outcome_weight: float = 0.    # coefficient of an extra value-logit BCE against the hard outcome (finished games, rows without a proof)
    deblunder_weight: float = 0.  # blend earlier losing-owner rows toward a transient proof's win; 0 disables
    short_value_horizon: int = 16
    short_value_target: str = 'future'  # future: one root at horizon; average: exponential future roots and outcome
    value_weight: float = 1.5
    short_value_weight: float = .5
    opponent_policy_weight: float = .15
    future_weight: float = .5
    future_target: str = 'legacy'  # legacy: occupancy BCE at 6/20; masked: empty/own/opponent CE at 20 on empty cells
    proven_value_weight: float = 2.  # value weight of rows the solver proved; their target is the proven value
    proof_policy_weight: float = 0.  # mix (search + weight * proof)/(1 + weight); proof-only rows have this loss weight
    proof_policy_missing_only: bool = False  # use certificate moves only on rows without a search policy
    pair_policy_weight: float = 0.  # first stones mix (search + weight * second stone's search)/(1 + weight)
    validation_fraction: float = .03
    validation_rows: int = 8192   # rows per per-source validation subset (dense_data.ValidationSets limit)
    validation_quota: int = 128   # rows each shard may contribute to a subset (ValidationSets quota)
    export_every: int = 500
    log_every: int = 20           # steps per metrics/learner-<variant>.jsonl line
    # Cap in MB on the learner's CUDA caching allocator (dense_learn.Learner.cap_vram); 0 = unlimited. Reaching it
    # raises out-of-memory instead of spilling into shared system memory (the intended failure on Windows).
    vram_reserved_mb: int = 0

    def __post_init__(self):
        if self.optimizer not in ('adamw', 'muon'):
            raise ValueError(f'optimizer must be adamw or muon, not {self.optimizer!r}')
        if self.value_target not in VALUE_TARGETS:
            raise ValueError(f'value_target must be one of {VALUE_TARGETS}, not {self.value_target!r}')
        if self.future_target not in ('legacy', 'masked'):
            raise ValueError(f'future_target must be legacy or masked, not {self.future_target!r}')
        if self.short_value_target not in ('future', 'average') or (self.short_value_target == 'average' and self.short_value_horizon < 1):
            raise ValueError('short_value_target must be future or average, with a positive averaging horizon')
        if not 0. <= self.deblunder_weight <= 1.:
            raise ValueError('deblunder_weight must be between 0 and 1')
        if '@' in self.variant or '/' in self.variant:
            raise ValueError(f"variant {self.variant!r}: '@' marks a search-settings variant (dense_eval) and '/' a step")
        if not 0 <= self.cheap_row_fraction <= 1:
            raise ValueError(f'cheap_row_fraction must lie in [0, 1], not {self.cheap_row_fraction}')
        if self.phase_rows < 0:
            raise ValueError(f'phase_rows must be 0 (off) or positive, not {self.phase_rows}')
        if self.phase_actors < 0 or self.phase_actors and not (self.phase_rows or self.phase_export):
            raise ValueError('phase_actors must be nonnegative and requires phased training')
        if self.phase_export and min(self.export_every, self.batch, self.samples_per_row) <= 0:
            raise ValueError('phase_export requires positive export_every, batch and samples_per_row')
        if not 0 <= self.proof_policy_weight < float('inf'):
            raise ValueError('proof_policy_weight must be finite and nonnegative')
        if not 0 <= self.pair_policy_weight < float('inf'):
            raise ValueError('pair_policy_weight must be finite and nonnegative')
        if not 0 <= self.regret_fraction <= 1:
            raise ValueError('regret_fraction must lie in [0, 1]')
        if not 0 <= self.surprise_weight <= 1 or self.surprise_weight and self.regret_fraction:
            raise ValueError('surprise_weight must lie in [0, 1] and cannot combine with regret_fraction')
        if not 0 < self.sparring_weight < float('inf') or self.sparring_weight != 1 and self.regret_fraction:
            raise ValueError('sparring_weight must be positive and finite and cannot combine with regret_fraction')


@dataclass(frozen=True)
class EvaluationSettings:
    games: int = 64               # games of each optional comparison (panel top-up, fill), colour-swapped opening pairs
    pool_games: int = 64          # evaluation games in flight; a finished game is replaced at once
    pipeline: bool = False        # use free slots for independent idle comparisons while a session drains
    evidence_share: float = .25   # posterior: most of the pool evidence games may take while a decision is pending
    previous_games: int = 0       # vs the previous rated checkpoint of the variant, only while idle; 0 = never
    sims: int = 64
    root_samples: int = 8
    max_plies: int = 256
    tactics: bool = True
    search_graph: bool = False    # share transposed turn contexts and proven positions (neural_search graph)
    search_choice: str = 'policy'  # final move: highest improved search policy or Gumbel score
    q_range_floor: float = 0.     # least Q range of the completed-Q rescale, 0 to 2 (neural_search); 0 keeps mctx's
    # The root's Gumbel draws (neural_search): 1 samples its candidates, 0 takes the best, which is stronger but plays the
    # same game again whenever two checkpoints meet twice in one opening.
    gumbel_scale: float = 1.
    puct: float = 1.8             # > 0: PUCT with this constant selects below the root (neural_search)
    urgency: float = .7           # PUCT's first-play reduction (neural_search)
    threat_nodes: int = 64        # with tactics, what the threat solver may spend on a new position (neural_search); 0 = no solver
    anchor_every: int = 5         # the champion owes anchor_games more vs Seal per N checkpoints rated during its reign
    anchor_games: int = 100       # champion vs Seal, played before optional work; 0 = never
    anchor_session_games: int = 20  # most Seal anchor games before a pending trial gets its turn
    anchor_on_promotion: bool = True  # every new champion owes anchor_games vs Seal
    seal_ms: int = 100
    external_engine: str = ''    # Six-protocol command for the anchor; empty keeps Seal
    external_name: str = 'seal'  # league id and dashboard label of that anchor
    external_nodes: int = 0      # the external anchor's positions per complete turn (go nodes); 0 plays seal_ms per turn
    probe_games: int = 0         # games of every rated checkpoint against the external anchor, same openings for all
    probe_suite: str = 'standard-v1'  # frozen openings/<suite>.json the probes draw from
    decision: str = 'posterior'   # promotion rule: 'posterior' (dense_eval.Evaluator.verdict) or 'sprt'
    promote_confidence: float = .9  # posterior: P(candidate - champion > sprt_elo0) needed to promote (1 - it rejects)
    matchup_prior_elo: float = 30.  # posterior: prior sd of a pair's deviation from the transitive rating difference
    sprt_min_games: int = 64      # direct games vs the champion before any decision or evidence game
    sprt_elo0: float = 0.         # promotion SPRT bounds on candidate minus champion
    sprt_elo1: float = 25.
    sprt_alpha: float = .05
    sprt_beta: float = .05
    sprt_max_games: int = 200     # 'max-games' does not promote
    opening_suite: str = 'standard-v1'  # 'book' (the live book) or a frozen openings/<suite>.json (dense_openings)
    # Live opening book (dense_openings.Book.refresh), refreshed at every champion change and every
    # book_refresh_hours: book_size settled openings of book_min_plies..book_plies placements, each the shortest
    # plausible, unused prefix of a line sampled at book_temperature from the visit counts of book_sims-simulation
    # searches (0: from the policy). An opening retires once book_min_games colour-swapped pairs put its first-player
    # skew interval wholly beyond +-book_max_skew Elo, or after book_short_min_games decisive games when its P1 win
    # z-score reaches book_short_skew_z and its mean length falls below the book_short_quantile of played openings.
    # Skewed openings are replaced by a child below book_plies. An opening also retires when the
    # champion's policy probability of it is below book_min_prob (off-policy nodes are exempt), or its P2 value
    # head is below book_min_p2_value. Off-policy starts also skip policy-sibling challenges; each refresh otherwise
    # the champion challenges a random
    # book_revisit_fraction of the settled openings with an alternative at the same depth. book_weighting 'uniform'
    # or 'least_played' (weight 1 / (1 + pairs)) chooses how matches draw openings.
    book_plies: int = 5
    book_min_plies: int = 3
    book_temperature: float = 1.5
    book_sims: int = 16
    book_size: int = 512
    book_revisit_fraction: float = .25
    book_refresh_hours: float = 6.
    book_max_skew: float = 50.
    book_min_games: int = 16
    book_short_min_games: int = 6
    book_short_skew_z: float = 2.5
    book_short_quantile: float = .25
    book_min_prob: float = 1e-4
    book_min_p2_value: float = .45  # champion value-head floor, fixed P2 perspective; no upper cutoff
    book_weighting: str = 'uniform'
    opening_book: str = ''        # Book.digest of the live book the games are played under; stamped by the evaluator
    eval_share: float = .12       # ceiling on the evaluator's playing share of wall time (dense_eval.Pacer)
    busy_share: float = 1.        # short-burst playing ceiling while actors or learners are active; 1 disables it
    extra_opponents: int = 2      # panel opponents drawn per rated checkpoint with probability ~ p(1-p), idle only
    idle_rematch: bool = True     # replay decision-relevant comparisons while no checkpoint awaits rating
    idle_fill: bool = True        # after all other work, play fill games until a checkpoint awaits rating
    anchor_target_halfwidth: float = 25.  # include champion-Seal uncertainty in fill until this 95% half-width; 0 = no Seal fill
    fill_top: int = 3             # fill comparisons that most narrow these top checkpoints' 95% rating intervals
    veto_margin: float = -30.     # actor.json skips the newest checkpoint once its Elo interval vs its champion lies below this
    max_expected_score: float = .85  # anchors, panels, evidence and idle pairings: expected score cap; 10/11 = 400 Elo
    rebase_on_promotion: bool = True  # a variant registered against the champion follows a new champion until it starts
    # Solver node budgets of both sides of every evaluation game, as ActorSettings.solver_*; 0 = off.
    solver_root_nodes: int = 0
    solver_finalists: int = 0
    solver_finalist_nodes: int = 0
    solver_threat_nodes: int = 0
    solver_defence: bool = False
    solver_defence_candidates: int = 8
    solver_workers: int = 1      # foreground tactical processes; fixed budgets remain unchanged
    solver_gate_cap_nodes: int = 0  # 0 keeps fixed budgets flat; otherwise gate scales toward this cap at weight 3

    def __post_init__(self):
        if self.search_choice not in ('gumbel', 'policy'):
            raise ValueError('search_choice must be gumbel or policy')
        check_search(self)
        name = self.external_name
        if self.external_engine and (not name or name == 'seal' or name.rpartition('-')[2].isdigit() or
                                     not name[0].isalpha() or
                                     any(not (c.isalnum() or c in '_-') for c in name)):
            raise ValueError('external_name must be a distinct league ID; set --eval-external-name')
        if self.external_nodes < 0 or self.probe_games < 0 or self.probe_games % 2:
            raise ValueError('external_nodes must be nonnegative and probe_games a nonnegative even count')
        if self.probe_games and (not self.external_engine or self.probe_suite in ('', 'book')):
            raise ValueError('probe_games needs an external_engine to probe against and a frozen probe_suite')


@dataclass(frozen=True)
class RunConfig:
    schema: str = SCHEMA
    created_at: float = 0.
    seed: int = 1740
    device: str = 'cuda'
    model: ModelSettings = field(default_factory=ModelSettings)
    actor: ActorSettings = field(default_factory=ActorSettings)
    learner: LearnerSettings = field(default_factory=LearnerSettings)
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)


SECTIONS = dict(model=ModelSettings, actor=ActorSettings, learner=LearnerSettings, evaluation=EvaluationSettings)
# Settings of earlier versions, ignored when a config or a checkpoint manifest is read.
RETIRED = dict(actor=('flat_engine',), evaluation=('round_games', 'model_cache', 'uncertainty_parity'),
               learner=('policy_cache_mb', 'protect_steps', 'replace_interval', 'replace_margin', 'perturb'))
# Settings older configs and manifests store under another name, read as their current one.
RENAMED = dict(actor={'native_'+key: 'hybrid_'+key for key in ('scheduler', 'round_barrier', 'producers', 'model_producers',
               'quantum', 'views', 'depth', 'proof_workers', 'proof_slice_ms', 'proof_budget')})


def append_line(path, record):
    """Append `record` to `path` as one JSON line in a single unbuffered write."""
    with Path(path).open('ab', buffering=0) as stream:
        stream.write((json.dumps(record, allow_nan=False)+'\n').encode())


def log_event(run, source, kind, message, **fields):
    """Append one line to <run>/events.jsonl."""
    append_line(Path(run)/'events.jsonl', dict(time=time.time(), source=source, kind=kind, message=message, **fields))


def append_metrics(run, name, **fields):
    """Append a timestamped record with its process session to the named metrics log."""
    path = Path(run)/'metrics'/f'{name}.jsonl'
    path.parent.mkdir(exist_ok=True)
    append_line(path, dict(time=time.time(), session=METRICS_SESSION, **fields))


def from_dict(data):
    if data.get('schema') != SCHEMA:
        raise ValueError(f'Expected a {SCHEMA} configuration')
    parts = {name: section(name, data[name]) for name in SECTIONS}
    return RunConfig(**{k: v for k, v in data.items() if k not in SECTIONS}, **parts)


def section(name, values):
    """The SECTIONS[name] settings of dict `values`, without its RETIRED keys and with its RENAMED keys current. An
    evaluation that does not name a PROTOCOL setting keeps the value its reports were played at, not today's default."""
    if name == 'evaluation':
        values = PROTOCOL_DEFAULTS | values
    renamed = RENAMED.get(name, {})
    return SECTIONS[name](**{renamed.get(k, k): v for k, v in values.items() if k not in RETIRED.get(name, ())})


LIVE_VARIANT = 'live-variant.json'


def load(run):
    """The run's configuration: config.json, which never changes, under <run>/live-variant.json when present:
    {variant, model}, the learner variant every service follows and its model settings (a grown variant,
    tools/grow_checkpoint.py --adopt)."""
    config = from_dict(json.loads((Path(run)/'config.json').read_text(encoding='utf-8')))
    live = Path(run)/LIVE_VARIANT
    if live.exists():
        data = json.loads(live.read_text(encoding='utf-8'))
        config = replace(config, learner=replace(config.learner, variant=data['variant']),
                         model=replace(config.model, **data.get('model', {})))
    return config


def save(run, config):
    """Write <run>/config.json; an existing configuration is never replaced."""
    path = Path(run)/'config.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f'{path} exists; runs never change configuration in place')
    write_json(path, asdict(config))
    return config


def add_arguments(parser, section, prefix=''):
    """Expose one settings dataclass as --name flags (dest prefix+name); None means "keep the config value"."""
    for item in fields(section):
        kind, dest = type(item.default), prefix+item.name
        if kind is bool:
            parser.add_argument('--'+dest.replace('_', '-'), dest=dest, action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument('--'+dest.replace('_', '-'), dest=dest, type=kind, default=None)


def override(settings, args, prefix=''):
    """Apply non-None parsed flags onto a settings dataclass instance."""
    values = {item.name: getattr(args, prefix+item.name) for item in fields(settings)
              if getattr(args, prefix+item.name, None) is not None}
    return type(settings)(**{**asdict(settings), **values})


def main():
    parser = argparse.ArgumentParser(description='Create a dense run directory with its configuration')
    parser.add_argument('--run', required=True)
    parser.add_argument('--seed', type=int, default=RunConfig.seed)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default=RunConfig.device)
    # actor and evaluation share root_samples/max_plies/tactics, so evaluation flags are --eval-*.
    prefixes = dict(evaluation='eval_')
    for name, cls in SECTIONS.items():
        group = parser.add_argument_group(name)
        add_arguments(group, cls, prefixes.get(name, ''))
    args = parser.parse_args()
    parts = {name: override(cls(), args, prefixes.get(name, '')) for name, cls in SECTIONS.items()}
    config = RunConfig(created_at=time.time(), seed=args.seed, device=args.device, **parts)
    save(args.run, config)
    print(json.dumps(asdict(config), indent=2))


if __name__ == '__main__':
    main()
