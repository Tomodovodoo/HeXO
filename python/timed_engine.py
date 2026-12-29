"""Persistent engine worker and a responsive controller for complete timed turns."""
import multiprocessing as mp
from pathlib import Path
import threading
import time
import json
import hashlib
import subprocess
from urllib.request import Request, urlopen
from urllib.error import URLError

from hexo import Game, library
from time_control import allowance

PROOF_WORKERS = 2   # hybrid timed turns: proof workers of the turn's private loop (solver.workers)
PROOF_BUDGET = 1.   # share of the graph owner's time proof steps may take (solver.budget, ProofLoop owner_budget)


def precise_timer():
    """Request precise Windows waits in this process; the owner must release it."""
    import sys
    if sys.platform != 'win32':
        return None
    import ctypes
    timer = ctypes.WinDLL('winmm')
    if timer.timeBeginPeriod(1):
        raise RuntimeError('Could not request 1 ms native search timers')
    return timer


def proof_settings(solver):
    """The checked proof workers and owner budget of a timed Bubble's `solver` settings."""
    workers, budget = solver.get('workers', PROOF_WORKERS), solver.get('budget', PROOF_BUDGET)
    if type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError('solver.workers must be an integer from 1 to 64')
    if type(budget) not in (int, float) or not 0 < budget <= 1:
        raise ValueError('solver.budget must lie in (0, 1]')
    return workers, float(budget)


READY_ROWS = 24  # queued rows at which a turn's owner stops gathering views and exports a batch
# How Bubble's searches in play select below their root, and what the threat solver spends on a new position (neural_search)
BELOW = dict(puct=1.8, urgency=.7, threat_nodes=64)
# A clocked turn's search a stone (hybrid_turn). Its graph owner runs `views` searches, its root and positions below it,
# each in passes of at most `pass_simulations`; a pass is one Gumbel sequential halving from `root_samples` moves, and
# only the root view's visits are root visits. `choice` plays the improved policy's best move or, with 'gumbel', the last
# pass's winner. TREE holds the graph's own settings (neural_search).
TREE = dict(BELOW, gumbel_scale=1., q_range_floor=0., round_overlap=0, in_flight=0)
STONES = dict(views=8, pass_simulations=64, root_samples=16, choice='policy')
SEARCH = TREE | STONES
WHOLE = 4096    # simulations a turn from which whole turns compete (dense_turn)
SETTINGS = dict(search={'enabled', 'simulations', 'max_simulations', *SEARCH},
                solver={'enabled', 'stamps', 'workers', 'budget'})


def check_settings(search, solver):
    """Raise ValueError unless `search` and `solver` hold only timed Bubble SETTINGS with valid values. Proof
    workers and budget apply only while both search and solver are on."""
    for group, options in (('search', search), ('solver', solver)):
        if not isinstance(options, dict) or options.keys()-SETTINGS[group]:
            raise ValueError(f'Unsupported {group} settings: {options}')
    cap = search.get('max_simulations', search.get('simulations'))
    if cap is not None and (type(cap) is not int or cap <= 0):
        raise ValueError('simulation cap must be a positive integer')
    chosen = SEARCH | search
    if chosen['choice'] not in ('gumbel', 'policy'):
        raise ValueError('search.choice must be gumbel or policy')
    views, passes, overlap = chosen['views'], chosen['pass_simulations'], chosen['round_overlap']
    if type(views) is not int or not 1 <= views <= 64 or type(passes) is not int or not 4 <= passes <= 1 << 20:
        raise ValueError('search.views must lie in [1, 64] and search.pass_simulations in [4, 2^20]')
    if type(overlap) is not int or not 0 <= overlap <= 1024:
        raise ValueError('search.round_overlap must be an integer in [0, 1024]')
    for name in TREE:
        if type(chosen[name]) not in (int, float) or not 0 <= chosen[name] < float('inf'):
            raise ValueError(f'search.{name} must be a finite nonnegative number')
    if search.get('enabled', True) and solver.get('enabled', True):
        proof_settings(solver)
    elif {'workers', 'budget'} & solver.keys():
        raise ValueError('Proof workers and budget apply to searching turns with the solver on')


SAVED_IDS = dict(kind=('native', 'drip'), engine=('native:Native', 'drip:Drip'), id=('native:Native', 'drip:Drip'),
                 name=('Native', 'Drip'), checkpoint=('native', 'drip'), badge=('native', 'drip'))
RETIRED = dict(search=('hybrid_scheduler', 'native_scheduler'), solver=('nodes', 'leaf'))


def saved_ids(record):
    """`record`, JSON read back from a saved match, game or timed-match specification, with Drip's ids and name in
    place of the ones older saved files store for it (SAVED_IDS). Only an object that is Drip's changes: one whose
    kind, engine or id is the older one, or a timed identity whose engine_options are. A Bubble configuration
    loses the search and solver settings older files store and timed play no longer has (RETIRED)."""
    if isinstance(record, list):
        return [saved_ids(value) for value in record]
    if not isinstance(record, dict):
        return record
    options = record.get('engine_options')
    drip = any(record.get(key) == SAVED_IDS[key][0] for key in ('kind', 'engine', 'id')) or (
        isinstance(options, dict) and options.get('kind') == 'native')
    found = {key: saved_ids(value) for key, value in record.items()}
    if drip:
        found.update({key: new for key, (old, new) in SAVED_IDS.items() if found.get(key) == old})
    if found.get('kind') == 'bubble':
        for group, keys in RETIRED.items():
            if isinstance(found.get(group), dict):
                found[group] = {key: value for key, value in found[group].items() if key not in keys}
    return found


class HTTTXEngine:
    """An HTTP opponent using the published per-turn allowance, in seconds."""
    def __init__(self, url):
        self.url = url.rstrip('/')
        with urlopen(self.url+'/capabilities.json', timeout=30) as response:
            self.capabilities = json.load(response)
        versions = self.capabilities.get('stateless', {}).get('versions', {})
        if 'v1-alpha' not in versions:
            raise ValueError('Opponent does not offer the stateless HTTTX API')
        self.root = versions['v1-alpha'].get('api_root', 'stateless/v1-alpha')
        self.request_id = 0

    def turn(self, game, ms):
        from bot_api import _coord
        self.request_id += 1
        body = dict(board=dict(to_move=('x', 'o')[game.player],
                               cells=[dict(q=q, r=r, p=('x', 'o')[side]) for q, r, side in game.cells]),
                    time_limit=ms/1000, request_id=self.request_id)
        request = Request(self.url+'/'+self.root.strip('/')+'/turn', data=json.dumps(body).encode(),
                          headers={'Content-Type': 'application/json'})
        try:
            with urlopen(request, timeout=max(.001, ms/1000)) as response:
                result = json.loads(response.read(1_048_577))
        except URLError as error:
            if isinstance(error.reason, TimeoutError) or getattr(error, 'code', None) == 408:
                raise TimeoutError(str(error)) from error
            raise
        if self.capabilities['stateless']['versions']['v1-alpha'].get('request_id') and result.get('request_id') != self.request_id:
            raise ValueError('Opponent returned a different request_id')
        return [list(_coord(cell)) for cell in result['move']['pieces']]

    def close(self):
        pass


def legal_turn(history, moves=None):
    """Validate a complete turn, or construct one without inference."""
    game = Game(history)
    side, chosen = game.player, []
    try:
        if game.winner >= 0:
            raise ValueError('Game has finished')
        if moves is None:
            while game.player == side and game.winner < 0:
                action = game.turns(width=4)[0]['moves'][0]
                game.play(*action)
                chosen.append(list(action))
        else:
            for action in moves:
                if len(action) != 2 or any(type(v) is not int for v in action):
                    raise ValueError('Placements require two integer coordinates')
                if game.player != side or game.winner >= 0:
                    raise ValueError('Placement after turn completion')
                game.play(*action)
                chosen.append(list(action))
            if game.winner < 0 and game.player == side:
                raise ValueError('Incomplete turn')
        return chosen
    finally:
        game.close()


def complete_candidate(history, prefix):
    game = Game(history)
    side, moves = game.player, []
    try:
        for action in prefix:
            if game.winner >= 0 or game.player != side:
                break
            game.play(*action)
            moves.append(list(action))
        while game.winner < 0 and game.player == side:
            action = game.turns(width=4)[0]['moves'][0]
            game.play(*action)
            moves.append(list(action))
        return moves
    finally:
        game.close()


def dense_turn(player, history, limits, cancel, publish=lambda result: None):
    """One complete timed Bubble turn: the raw policy (`policy_turn`) when search is off, else a search of whole turns
    (`whole_turn`) where `turns_compete`, else one a stone (`hybrid_turn`)."""
    turn = (policy_turn if not player.options['search'] else
            whole_turn if turns_compete(player, limits) else hybrid_turn)
    return turn(player, history, limits, cancel, publish)


def turns_compete(player, limits):
    """Whether whole turns compete for the time: on a GPU, with room for WHOLE simulations and no settings for a search
    a stone (STONES)."""
    cap = limits.get('simulations')
    return player.evaluator.cuda and (cap is None or cap >= WHOLE) and not limits.keys() & STONES.keys()


def whole_turn(player, history, limits, cancel, publish=lambda result: None):
    """A clocked turn in which complete turns compete for the time (turn_search.TurnSearch). Its graphs stay on
    `player._whole_turn` for the game while the settings (TREE) agree. A position whose search finds no turn, such as a
    lost one, gets what is left of the clock from `hybrid_turn`, which plays the longest defence."""
    from turn_search import TurnSearch
    started = time.monotonic()
    turn_deadline = limits.get('hard_deadline', started + max(0, limits['hard_ms'])/1000)
    normal = min(turn_deadline-limits['reserve_ms']/1000,
                 limits.get('search_deadline', started + limits['normal_ms']/1000))
    game = Game(history)
    side, remaining = game.player, game.remaining
    game.close()
    result = dict(moves=legal_turn(history), backend='dense', checkpoint=player.checkpoint,
                  model_sha256=player.model_sha256, player=side, win_probability=None, suggestions=[], winning_line=[],
                  threat=None, proof_status='UNKNOWN', solver_status='off', settings=dict(player.options),
                  completed=0, scheduler_completed=0, evaluated=0, solver_nodes=0, stones=[], root_searches=[])

    def stopped():
        return cancel.is_set() or time.monotonic() >= normal

    def emit(moves, complete=False, **updates):
        result.update(updates, moves=legal_turn(history, moves), turn_complete=complete,
                      elapsed_ms=(time.monotonic()-started)*1000)
        publish(dict(result))
    emit(result['moves'])
    settings = {name: limits[name] for name in TREE if name in limits}
    kept = getattr(player, '_whole_turn', None)
    if kept is None or kept[0] != settings:
        if kept is not None:
            kept[1].close()
        kept = player._whole_turn = settings, TurnSearch(player.evaluator, player.model_sha256, history,
                                                         cache=player.cache, **settings)

    def show(race):
        turn = race.best() or race.turns[0]
        emit(turn.stones, win_probability=(turn.value+1)/2)
    found = kept[1].search(history, side, remaining, end=normal, simulations=limits.get('simulations'),
                           stopped=lambda race: stopped(), publish=show)
    result.update(completed=found.spent, scheduler_completed=found.spent, evaluated=found.evaluated)
    if found.stones is None:
        if stopped():
            result.update(stop_reason='stop' if cancel.is_set() else 'deadline')
            return result
        rest = limits | dict(hard_deadline=turn_deadline, search_deadline=normal)
        return hybrid_turn(player, history, rest, cancel, publish)
    best = {}
    for turn in sorted((t for t in found.turns if t.simulations), key=lambda t: (-t.rung, -t.value)):
        best.setdefault(tuple(turn.stones[0]), (turn.value+1)/2)
    emit(complete_candidate(history, found.stones), complete=True, win_probability=(found.value+1)/2,
         proof_status='PROVEN_WIN' if found.exact_winner == side else 'UNKNOWN',
         suggestions=[dict(move=list(stone), probability=p) for stone, p in list(best.items())[:5]],
         stop_reason='stop' if cancel.is_set() else 'deadline' if stopped() else 'budget')
    return result


def policy_turn(player, history, limits, cancel, publish=lambda result: None):
    """A clocked turn of the network's raw policy, one forward per stone. With the solver on, a root proof bounded
    by a quarter of the search time comes first and a verified win plays its certificate. Publishes only complete
    legal turns."""
    import numpy as np
    from tactical_proof import MAX_NODES
    started = time.monotonic()
    hard = started + max(0, limits['hard_ms']-limits['reserve_ms'])/1000
    game = Game(history)
    side = game.player
    result = dict(moves=legal_turn(history), backend='dense', checkpoint=player.checkpoint,
                  model_sha256=player.model_sha256, player=side, win_probability=None, suggestions=[],
                  winning_line=[], threat=None, proof_status='UNKNOWN', solver_status='off',
                  settings=dict(player.options), completed=0, evaluated=0, solver_nodes=0)
    def stopped():
        return cancel.is_set() or time.monotonic() >= hard
    def emit(moves, **updates):
        result.update(updates, moves=legal_turn(history, moves), elapsed_ms=(time.monotonic()-started)*1000)
        publish(dict(result))
    try:
        emit(result['moves'])
        ms = int(min(60000, limits['normal_ms']*.25, (hard-time.monotonic())*1000))
        proven = False
        if player.options['solver'] and ms >= 1 and not cancel.is_set():
            proof = player.prover.history(history, ms=ms, nodes=MAX_NODES)
            result.update(solver_status=proof['status'], solver_nodes=proof.get('nodes_used', 0))
            proven = not stopped() and proof['status'] == 'PROVEN_WIN' and proof.get('native_verified')
            if proven:
                moves = complete_candidate(history, proof['moves'])
                emit(moves, proof_status='PROVEN_WIN', win_probability=1.,
                     winning_line=[[q, r, side] for q, r in moves])
        selected = []
        while not proven and game.player == side and game.winner < 0 and not stopped():
            prediction = player.evaluator.evaluate([[cell[:2] for cell in game.cells]])[0]
            result['evaluated'] += 1
            if stopped():
                break
            actions = prediction['actions']
            policy = np.exp(prediction['logits']-prediction['logits'].max())
            policy /= policy.sum()
            action = actions[policy.argmax()].tolist()
            if not selected:
                result['suggestions'] = [dict(move=actions[i].tolist(), probability=float(policy[i]))
                                         for i in np.argsort(-policy)[:5]]
                result['win_probability'] = (float(prediction['q'][0])+1)/2
            game.play(*action)
            selected.append(action)
            emit(complete_candidate(history, selected))
        result['stop_reason'] = 'stop' if cancel.is_set() else 'deadline' if stopped() else 'budget'
        return result
    finally:
        game.close()


def graph_key(player, limits):
    """What a later turn must share with a turn of `limits` to go on with its graph and proof pool."""
    limits = SEARCH | limits
    return (player.model_sha256, player.options['solver'], bool(getattr(player.prover, 'stamps', False)),
            limits.get('proof_workers', PROOF_WORKERS), limits.get('proof_budget', PROOF_BUDGET),
            limits['views'], limits['pass_simulations'], *(limits[name] for name in TREE))


def hybrid_turn(player, history, limits, cancel, publish=lambda result: None):
    """A clocked hybrid turn: native graph owner, batched inference and concurrent proof slices, with SEARCH for the
    search settings `limits` leaves out. The graph and its proof pool stay on `player._timed_hybrid` for the next turn
    while `graph_key` agrees."""
    started = time.monotonic()
    limits = SEARCH | limits
    import numpy as np
    from neural_search import GameGraph
    from hybrid_scheduler import SearchPool, InferenceService
    turn_deadline = limits.get('hard_deadline', started + max(0, limits['hard_ms'])/1000)
    hard = limits.get('response_deadline', turn_deadline)
    normal = min(turn_deadline-limits['reserve_ms']/1000,
                 limits.get('search_deadline', started + limits['normal_ms']/1000))
    workers, budget = limits.get('proof_workers', PROOF_WORKERS), limits.get('proof_budget', PROOF_BUDGET)
    game = Game(history)
    side, remaining = game.player, game.remaining
    result = dict(moves=legal_turn(history), backend='dense', checkpoint=player.checkpoint,
                  model_sha256=player.model_sha256, player=side, win_probability=None,
                  suggestions=[], winning_line=[], threat=None,
                  proof_status='UNKNOWN', solver_status='concurrent' if player.options['solver'] else 'off',
                  settings=dict(player.options) | dict(simulations=limits.get('simulations'), solver_slice_ms=8,
                      search_choice=limits['choice'],
                      proof_workers=workers, proof_budget=budget),
                  completed=0, scheduler_completed=0, evaluated=0, solver_nodes=0, stones=[], root_searches=[])
    service = None
    def stopped():
        return cancel.is_set() or time.monotonic() >= normal
    def emit(moves, candidate=None, complete=False):
        output = result if candidate is None else candidate
        if service is not None:
            output['evaluated'] = service.stats()['launched_rows']
        output.update(moves=legal_turn(history, moves), elapsed_ms=(time.monotonic()-started)*1000,
                      turn_complete=complete)
        if complete:
            output.setdefault('stop_reason',
                'stop' if cancel.is_set() else 'deadline' if time.monotonic() >= normal else 'budget')
        publish(dict(output, stones=list(output['stones']),
                     root_searches=[dict(root) for root in output['root_searches']]))
    def read_choice(found, current):
        if (found['producer'], found['game'], found['model'], found['token'], found['history']) != (0, 0, 0, token+1, current):
            raise ValueError('Hybrid turn completion does not match the current position')
        edges = np.asarray(found['edges'], np.float64)
        winner = found['exact_winner']
        value = (1. if winner == side else -1.) if winner >= 0 else float(edges[:, 5] @ edges[:, 4])
        probability = (value+1)/2
        action = found['action']
        # The improved policy weighs every visit of the position, the pass's winner its last comparison.
        if winner < 0 and limits['choice'] == 'policy' and edges[:, 5].sum() > 0:
            action = edges[np.argmax(edges[:, 5]), :2].astype(np.int64).tolist()
        witness = found.get('winning_turn', [])
        if witness:
            if winner != side or witness[0] != action:
                raise ValueError('Winning turn does not match the exact root action')
            legal_turn(current, witness)
        elif winner == side and game.remaining == 2:
            raise ValueError('Winning root has no complete turn witness')
        row = dict(history=current, move=action, win_probability=probability,
                   selection='verified_proof' if winner >= 0 else limits['choice'],
                   exact_winner=winner, completed=found['root_completed'],
                   scheduler_completed=found['completed'],
                   root_completed=found['root_completed'], context=found['context'])
        row['position_edge_visits'] = int(edges[:, 6].sum())
        chosen = np.flatnonzero((edges[:, :2] == action).all(1))
        if len(chosen) != 1:
            raise ValueError('Hybrid choice is not a unique legal root action')
        row.update(move_edge_visits=int(edges[chosen[0], 6]),
                   move_comparison_credits=int(edges[chosen[0], 7]),
                   root_comparison_credits=int(edges[:, 7].sum()),
                   policy_choice_unvisited=bool(winner < 0 and not edges[chosen[0], 6]),
                   policy_prior_rank=int((edges[:, 2] > edges[chosen[0], 2]).sum()+1)
                   if found.get('network_value') is not None else None)
        row['source'] = ('verified_proof' if winner >= 0 else 'completed_comparisons'
                         if found['root_completed'] else 'position_search'
                         if row['position_edge_visits'] else 'uncredited_estimate')
        return edges, winner, probability, action, witness, row
    try:
        emit(result['moves'])
        if stopped():
            result['stop_reason'] = 'stop' if cancel.is_set() else 'deadline'
            return result
        views, passes = limits['views'], limits['pass_simulations']
        key = graph_key(player, limits)
        kept = getattr(player, '_timed_hybrid', None)
        if kept is not None and kept[2] != key:
            player.set_history(history)
            kept = None
        if kept is None:
            graph = GameGraph(player.evaluator, player.model_sha256, history, seed=1740,
                              cache=player.cache, tactics=True, round_barrier=True,
                              **{name: limits[name] for name in TREE})
            pool = None
            try:
                pool = SearchPool([graph], quantum=passes, views=views, depth=8, work=1, seed=1740)
                if player.options['solver']:
                    pool.enable_proofs(player.tactical_package, workers=workers, queue=8*workers,
                                       slice_ms=8, stamps=bool(getattr(player.prover, 'stamps', False)),
                                       owner_budget=budget)
            except BaseException:
                if pool is not None:
                    pool.close()
                graph.close()
                raise
            kept = player._timed_hybrid = graph, pool, key
        _, pool, _ = kept
        # The preceding service stopped the pool. Re-arm its retained graph only
        # while detached, before a new service takes exclusive ownership.
        pool.retarget(0, history, work=1)
        before = pool.proofs.stats() if pool.proofs is not None else None
        # The views' leaves split into batches of about READY_ROWS, several in flight, so the GPU runs one batch
        # while the producer installs another (Play turns at 1 s, quiet GPU: 3.3k -> 3.7k evaluations/s).
        service = InferenceService([pool], [player.evaluator], batch_size=128, quantum=min(128, max(64, passes)),
                                   pending=4, flights=3, ready_rows=READY_ROWS, interleave_feedback=True, progress=True)
        service.start(continuous=True)
        # Inference collection may wait for a whole CPU/GPU batch. Keep it off
        # the turn thread so a ready root choice can be published immediately.
        service.launch()
        selected, token = [], 0
        first_choices = []
        first_end = started + limits['normal_ms']*.6/1000
        while game.player == side and game.winner < 0 and not stopped():
            first = remaining == 2 and not selected
            end = min(normal, first_end) if first else normal
            ms = max(0., (min(hard, end)-time.monotonic())*1000)
            cap = limits.get('simulations')
            work = 0 if cap is None else max(0, cap-result['scheduler_completed'])
            if first and work:
                work = max(1, int(work*.6))
            if ms <= 0 or cap is not None and not work:
                break
            current = [list(cell[:2]) for cell in game.cells]
            root_search = dict(history=current, token=token+1, allowance_ms=ms,
                               queued_ms=(time.monotonic()-started)*1000)
            result['root_searches'].append(root_search)
            service.retarget(0, 0, current, expected=token, work=work, ms=ms,
                             samples=limits['root_samples'], views=views)
            found = progress_candidate = None
            progress_sequence = 0
            progress_context = None
            while True:
                found = service.event()
                if found is not None:
                    break
                if selected and game.remaining == 1:
                    frame = service.progress(0, 0, token=token+1, after=progress_sequence)
                    if frame is not None:
                        edges, winner, probability, action, witness, row = read_choice(frame, current)
                        if frame['kind'] != 'progress' or frame['snapshot_sequence'] <= progress_sequence:
                            raise ValueError('Hybrid progress sequence did not advance')
                        if progress_context is not None and frame['context'] != progress_context:
                            raise ValueError('Hybrid progress context changed within one root')
                        progress_sequence, progress_context = frame['snapshot_sequence'], frame['context']
                        row.update(source='search_progress', snapshot_sequence=progress_sequence)
                        progress_candidate = dict(result, stones=result['stones']+[row],
                            completed=result['completed']+frame['root_completed'],
                            scheduler_completed=result['scheduler_completed']+frame['completed'])
                        if winner == side:
                            progress_candidate.update(win_probability=1., proof_status='PROVEN_WIN')
                        root_search.update(snapshot_sequence=progress_sequence,
                                           progress_received_ms=(time.monotonic()-started)*1000)
                        emit(selected+[action], progress_candidate)
                if stopped():
                    # Stop admission, then receive the writer's final choice.
                    # Response time is separate from search time; no graph is
                    # inspected here and no new forward is launched.
                    service.cancel()
                    while time.monotonic() < hard:
                        found = service.event()
                        if found is not None:
                            break
                        time.sleep(.0001)
                    if found is None:
                        finals = service.close(completions=True)
                        if len(finals) > 1:
                            raise ValueError('Multiple final completions for one hybrid turn root')
                        found = finals[0] if finals else None
                    break
                service.wait(max(0., min(1., (normal-time.monotonic())*1000)))
            if found is None:
                root_search['error'] = 'no_completion'
                if progress_candidate is not None:
                    result = progress_candidate
                break
            root_search['received_ms'] = (time.monotonic()-started)*1000
            if (found['producer'], found['game'], found['model'], found['token'], found['history']) != (0, 0, 0, token+1, current):
                raise ValueError('Hybrid turn completion does not match the current position')
            for key in ('result_build_ms', 'result_ready_elapsed_ms', 'publish_delay_ms', 'event_queue_ms'):
                if key in found:
                    root_search[key] = found[key]
            if 'error' in found:
                root_search['error'] = found['error']
                if found['error'] in ('deadline', 'cancelled'):
                    result['stop_reason'] = 'deadline' if found['error'] == 'deadline' else 'stop'
                    if progress_candidate is not None:
                        progress_candidate['stop_reason'] = result['stop_reason']
                        result = progress_candidate
                    break
                raise ValueError(f"Hybrid turn search failed: {found['error']}")
            if progress_context is not None and found['context'] != progress_context:
                raise ValueError('Hybrid final context differs from its progress')
            root_search.update(elapsed_ms=found.get('elapsed_ms'),
                               issued=found.get('issued'), completed=found['root_completed'])
            if found['exact_winner'] < 0 and not found['root_completed']:
                # Same-position evidence can improve the move without adding
                # current-root comparison credit. Keep its provenance explicit.
                root_search['error'] = 'no_completed_comparison'
                if progress_candidate is not None:
                    result = progress_candidate
                    break
            edges, winner, probability, action, witness, row = read_choice(found, current)
            token += 1
            result['completed'] += found['root_completed']
            result['scheduler_completed'] += found['completed']
            if not selected:
                first_choices = [edges[i, :2].astype(np.int64).tolist()
                                 for i in np.argsort(-edges[:, 5]) if edges[i, 5] > 0]
                result['win_probability'] = probability
                result['proof_status'] = ('PROVEN_WIN' if winner == side else 'PROVEN_LOSS') if winner >= 0 else 'UNKNOWN'
                result['suggestions'] = [dict(move=edges[i, :2].astype(np.int64).tolist(), probability=float(edges[i, 5]))
                                         for i in np.argsort(-edges[:, 5])[:5]]
            elif winner == side:
                # One winning same-player continuation proves the original root;
                # a losing chosen continuation does not cover its alternatives.
                result.update(win_probability=1., proof_status='PROVEN_WIN')
            if (remaining == 2 and len(selected) == 1 and winner >= 0 and winner != side
                    and result['stones'][0]['exact_winner'] < 0 and cap is None
                    and not cancel.is_set() and normal-time.monotonic() > 2*limits['reserve_ms']/1000):
                # The first stone is still provisional. Its now-losing child
                # refutes that move, not every alternative at the original root.
                # Revisit the retained graph, whose edge now carries the loss,
                # without restarting the complete-turn clock or work counters.
                rejected = result['stones']+[row]
                result.setdefault('rejected_turns', []).append(dict(moves=selected+[action], stones=rejected))
                result['stones'] = []
                selected = []
                game.close()
                game = Game(history)
                rejected_first = {tuple(turn['moves'][0]) for turn in result['rejected_turns']}
                alternative = next((move for move in first_choices+[list(move) for move in game.legal_moves()]
                                    if tuple(move) not in rejected_first), None)
                if alternative is None:
                    result['stones'] = rejected
                    emit(result['rejected_turns'][-1]['moves'], complete=True)
                    break
                result['moves'] = complete_candidate(history, [alternative])
                result['win_probability'] = None
                result['repair_fallback'] = list(result['moves'])
                emit(result['moves'])
                first_end = time.monotonic() + max(0, normal-time.monotonic())*.6
                continue
            result['stones'].append(row)
            game.play(*action)
            selected.append(action)
            if witness:
                for second in witness[1:]:
                    result['stones'].append(dict(history=[list(cell[:2]) for cell in game.cells],
                        move=second, win_probability=1., exact_winner=side, completed=0,
                        scheduler_completed=0, root_completed=0, context=None, source='proof_witness'))
                    game.play(*second)
                    selected.append(second)
                result['winning_turn'] = list(selected)
                emit(selected, complete=True)
                break
            emit(complete_candidate(history, selected), complete=game.player != side or game.winner >= 0)
        result['stop_reason'] = result.get('stop_reason',
            'stop' if cancel.is_set() else 'deadline' if time.monotonic() >= normal else 'budget')
    finally:
        try:
            if service is not None:
                service.close()
                result['inference'] = service.stats()
                result['evaluated'] = result['inference']['launched_rows']
                if pool.proofs is not None:
                    after = pool.proofs.stats()
                    result['proof_work'] = {key: after[key]-before[key] for key in
                        ('submitted', 'finished', 'installed', 'unknown', 'fresh_nodes', 'missing_fresh', 'worker_service_ms')}
                    result['solver_nodes'] = result['proof_work']['fresh_nodes']
        finally:
            game.close()
    result['elapsed_ms'] = (time.monotonic()-started)*1000
    return result


def _worker(connection, cancellation, config):
    """Own the model and its mutable tree in one spawned process."""
    player = timer = None
    try:
        kind = config.get('kind', 'bubble')
        if kind == 'bubble':
            search, solver = config.get('search', {}), config.get('solver', {})
            if search.get('enabled', True):
                timer = precise_timer()
            import torch
            from dense_player import DensePlayer
            torch.set_num_threads(2)
            run = Path(config.get('run', '.'))
            model = config.get('model')
            if not model and config.get('checkpoint'):
                checkpoint = config['checkpoint']
                if checkpoint == 'champion':
                    import json
                    checkpoint = json.loads((run/'champion.json').read_text(encoding='utf-8'))['checkpoint']
                elif checkpoint == 'newest':
                    checkpoint = max((p.parent for p in (run/'checkpoints').glob('*/*/ema.pt')),
                                     key=lambda p: int(p.name)).relative_to(run/'checkpoints').as_posix()
                model = run/'checkpoints'/checkpoint/'ema.pt'
            player = DensePlayer(run, config.get('device', 'cpu'), model=model,
                                 tactical_package=Path(config['tactical_package']) if config.get('tactical_package') else None,
                                 net_kernels=config.get('net_kernels', 'fused'))
            if player.prover is not None:
                player.prover.stamps = bool(solver.get('stamps', False))
            options = dict(search=search.get('enabled', True), solver=solver.get('enabled', player.prover is not None))
            if 'simulations' in search:
                options['simulations'] = search['simulations']
            player.configure(options)
            player.evaluator.evaluate([[(0, 0)]])
            identity = dict(checkpoint=player.checkpoint, model_sha256=player.model_sha256)
            if player.evaluator.graph is not None:
                started = time.monotonic()
                prepared = player.evaluator.graph.prepare((24, (24, 32), (32, 24), 32,
                    (24, 40), (40, 24), (32, 40), (40, 32), 40), cancelled=cancellation.is_set)
                identity['capture_preparation'] = dict(captures=prepared,
                    milliseconds=(time.monotonic()-started)*1000,
                    incremental_bytes=player.evaluator.graph.incremental_reserved_bytes,
                    budget_exhausted=player.evaluator.graph.budget_exhausted)
            elif hasattr(player.evaluator.model, 'launch'):
                started = time.monotonic()
                player.evaluator.model.engine.prepare(player.evaluator.model)
                identity['kernel_preparation'] = dict(milliseconds=(time.monotonic()-started)*1000)
            search_limits = {name: value for name, value in search.items() if name in SEARCH}
            search_limits['simulations'] = search.get('max_simulations', search.get('simulations'))
            search_limits['proof_workers'], search_limits['proof_budget'] = proof_settings(solver)
            if player.options['search'] and player.evaluator.cuda:
                # CUDA capture alone does not initialize packed inference,
                # its launcher thread or the proof pool. Exercise that path
                # before accepting short clocks, then discard its searches.
                started = time.monotonic()
                prepared = hybrid_turn(player, [[0, 0]], allowance(movetime=1000) |
                    search_limits | dict(simulations=64), cancellation)
                if turns_compete(player, search_limits):
                    prepared = whole_turn(player, [[0, 0]], allowance(movetime=1000) |
                        search_limits | dict(simulations=WHOLE), cancellation)
                player.set_history()
                identity['scheduler_preparation'] = dict(milliseconds=(time.monotonic()-started)*1000,
                    completed=prepared['completed'], evaluated=prepared['evaluated'])
        elif kind == 'six':
            from six_engine import SixEngine
            player = SixEngine(config['command'], cancel=cancellation, mirrored=config.get('mirrored', False),
                               cwd=config.get('cwd'), path=config.get('path', ()), startup=120)
            identity = dict(checkpoint='six', command=config['command'])
        elif kind == 'seal':
            from legacy.arena import Seal
            player = Seal(config.get('library'))
            identity = dict(checkpoint='seal')
        elif kind == 'htttx':
            player = HTTTXEngine(config['url'])
            identity = dict(checkpoint='htttx', url=config['url'], capabilities=player.capabilities,
                            clock_allocation='host')
        elif kind == 'drip':
            identity = dict(checkpoint='drip')
        else:
            raise ValueError(f'Unsupported engine kind {kind}')
        try:
            revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                cwd=Path(__file__).resolve().parents[1], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            revision = None
        identity.update(source_revision=revision, engine_options=config,
                        native_sha256=hashlib.sha256(library.read_bytes()).hexdigest())
        if kind == 'bubble':
            gumbel = library.with_name(library.name.replace('hexo', 'hexo_gumbel'))
            identity['gumbel_sha256'] = hashlib.sha256(gumbel.read_bytes()).hexdigest()
            identity['tactical_build_hash'] = player.prover.metadata['binary_sha256'] if player.prover else None
        connection.send(('ready', identity))
        while True:
            request = connection.recv()
            if request is None:
                break
            if request[0] == 'reset':
                if kind == 'bubble':
                    player.set_history(request[1])
                connection.send(('reset', None))
                continue
            generation, history, limits = request
            def publish(result):
                connection.send((generation, 'progress', result))
            try:
                if cancellation.is_set():
                    result = dict(moves=legal_turn(history))
                elif kind == 'bubble':
                    result = dense_turn(player, history, limits | search_limits, cancellation, publish)
                else:
                    game = Game(history)
                    try:
                        budget = max(1, int(min(limits['normal_ms'], config.get('max_ms', limits['normal_ms']))))
                        if kind == 'six':
                            result = dict(moves=player(game, budget, nodes=config.get('nodes'), clock=limits.get('clock')),
                                          nodes=player.info.get('nodes'))
                        elif kind == 'seal':
                            result = dict(moves=player(game, budget))
                        elif kind == 'htttx':
                            result = dict(moves=player.turn(game, budget))
                        else:
                            result = game.search(ms=budget, width=config.get('width', 16),
                                                 depth=config.get('depth', 12))
                    finally:
                        game.close()
                connection.send((generation, 'done', result))
            except Exception as error:
                reason = ('timeout' if isinstance(error, TimeoutError) else
                          'illegal' if kind in ('six', 'htttx') and isinstance(error, (ValueError, KeyError, TypeError))
                          else 'crash')
                connection.send((generation, 'error', dict(reason=reason, message=str(error))))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as error:
        try:
            connection.send(('error', str(error)))
        except (EOFError, BrokenPipeError):
            pass
    finally:
        try:
            if player and config.get('kind') != 'seal':
                player.close()
        finally:
            if timer is not None:
                timer.timeEndPeriod(1)
            connection.close()


class TimedEngine:
    """Return a completed legal candidate by the controller deadline, including on stop."""
    def __init__(self, config, *, startup_timeout=120):
        if config.get('kind', 'bubble') == 'bubble':
            check_settings(config.get('search', {}), config.get('solver', {}))
        self.external = config.get('kind') in ('six', 'htttx')
        self.config = dict(config)
        context = mp.get_context('spawn')
        self.connection, child = context.Pipe()
        self.cancellation = context.Event()
        self.lock = threading.Lock()
        self.generation = 0
        self.busy = False
        self.timer = None
        self.process = context.Process(target=_worker, args=(child, self.cancellation, self.config), daemon=True)
        self.process.start()
        child.close()
        try:
            self.timer = precise_timer()
            if not self.connection.poll(startup_timeout):
                raise TimeoutError('Engine initialization timed out')
            status, identity = self.connection.recv()
            if status != 'ready':
                raise RuntimeError(identity)
            self.identity = identity
            self.checkpoint = identity['checkpoint']
            self.model_sha256 = identity.get('model_sha256', '')
        except BaseException:
            self.close()
            raise

    def set_history(self, history=()):
        pass  # Each request carries the complete confirmed history.

    def wait_idle(self, timeout=5):
        """Drain a cancelled turn before another engine takes the shared hardware."""
        started = time.monotonic()
        deadline = started + timeout
        if not self.lock.acquire(timeout=max(0, timeout)):
            raise TimeoutError('Engine controller did not become idle')
        try:
            cancelled = self.busy
            if cancelled:
                self.cancellation.set()
            while self.busy:
                left = deadline-time.monotonic()
                if left <= 0:
                    raise TimeoutError('Engine worker did not stop after its turn')
                if self.connection.poll(min(.01, left)):
                    ident, status, result = self.connection.recv()
                    if ident != self.generation:
                        continue
                    if status in ('done', 'error'):
                        self.busy = False
                    # The turn this call cancelled may end in the cancellation's own error; the engine is idle.
                    if status == 'error' and not (cancelled and result['message'] == 'engine request cancelled'):
                        raise RuntimeError(result['message'])
                elif not self.process.is_alive():
                    raise RuntimeError('Engine worker exited')
            return (time.monotonic()-started)*1000
        finally:
            self.lock.release()

    def reset(self, history=(), timeout=5):
        """Start a benchmark game with empty Bubble search and prediction caches."""
        self.wait_idle(timeout)
        with self.lock:
            self.connection.send(('reset', history))
            if not self.connection.poll(timeout):
                raise TimeoutError('Engine game reset timed out')
            if self.connection.recv() != ('reset', None):
                raise RuntimeError('Engine game reset failed')

    def turn(self, game, milliseconds=None, *, clock=None, cancel=None, publish=None):
        history = [list(cell[:2]) for cell in game.cells]
        started = time.monotonic()
        hybrid_clocked = (self.config.get('kind', 'bubble') == 'bubble' and
                          self.config.get('search', {}).get('enabled', True))
        # Leave time to finalize a graph root and transfer its immutable result,
        # in addition to delivering the turn through the controller.
        limits = allowance(clock, game.player, milliseconds, reserve_ms=20 if hybrid_clocked else 10)
        if clock and self.config.get('kind') == 'six':
            # A clock-aware external engine owns its allocation, bounded by the host's remaining clock.
            remaining = clock['cross_ms' if game.player == 0 else 'circle_ms']
            limits['hard_ms'] = remaining if milliseconds is None else min(remaining, milliseconds)
            limits['clock'] = dict(clock)
        # Search stops before the reserve. Listen during finalization, leaving
        # three milliseconds to validate and deliver the selected turn.
        response_ms = limits['hard_ms']-min(3., limits['reserve_ms'])
        deadline = started + max(0, response_ms)/1000
        best = dict(moves=legal_turn(history), backend='timed', checkpoint=self.checkpoint,
                    model_sha256=self.model_sha256, stop_reason='deadline', elapsed_ms=0,
                    allowance=limits)
        if not self.lock.acquire(timeout=max(0, deadline-time.monotonic())):
            if self.external:
                raise TimeoutError('Opponent worker is busy')
            best.update(stop_reason='busy', elapsed_ms=(time.monotonic()-started)*1000)
            return best
        try:
            def drain():
                while self.connection.poll():
                    message = self.connection.recv()
                    if len(message) == 3 and message[1] in ('done', 'error'):
                        self.busy = False
            drain()
            while self.busy and time.monotonic() < deadline:
                if cancel is not None and cancel.is_set():
                    break
                if not self.process.is_alive():
                    raise RuntimeError('Engine worker exited')
                self.connection.poll(min(.005, max(0, deadline-time.monotonic())))
                drain()
            if self.busy or time.monotonic() >= deadline:
                if self.external:
                    raise TimeoutError('Opponent did not return a move within its allowance')
                best.update(stop_reason='busy' if self.busy else 'deadline',
                            elapsed_ms=(time.monotonic()-started)*1000)
                return best
            if not self.process.is_alive():
                raise RuntimeError('Engine worker exited')
            self.cancellation.clear()
            self.generation += 1
            generation = self.generation
            # Dispatch/fallback time consumes the worker's allowance too.
            elapsed = (time.monotonic()-started)*1000
            worker_limits = limits | dict(hard_ms=max(0, limits['hard_ms']-elapsed),
                                         normal_ms=max(0, limits['normal_ms']-elapsed))
            if hybrid_clocked:
                # Monotonic time is shared by local processes. Queue/IPC delay
                # consumes the turn instead of restarting its clock on receipt.
                worker_limits.update(hard_deadline=started+limits['hard_ms']/1000,
                                     response_deadline=deadline,
                                     search_deadline=started+limits['normal_ms']/1000)
            self.connection.send((generation, history, worker_limits))
            self.busy = True
            complete = False
            try:
                while time.monotonic() < deadline:
                    if cancel is not None and cancel.is_set():
                        best['stop_reason'] = 'stop'
                        break
                    # Windows pipe waits can round a short timeout to a much
                    # coarser timer tick. Python's sleep uses a precise timer.
                    if not self.connection.poll():
                        if not self.process.is_alive():
                            raise RuntimeError('Engine worker exited')
                        time.sleep(min(.001, max(0, deadline-time.monotonic())))
                        continue
                    ident, status, result = self.connection.recv()
                    if ident != generation:
                        continue
                    if status in ('done', 'error'):
                        self.busy = False
                    if status == 'error':
                        error = {'timeout': TimeoutError, 'illegal': ValueError}.get(result['reason'], RuntimeError)
                        raise error(result['message'])
                    result['moves'] = legal_turn(history, result['moves'])
                    best.update(result)
                    if publish:
                        publish(dict(best))
                    if status == 'done' or (hybrid_clocked and result.get('turn_complete')
                            and deadline-time.monotonic() <= limits['reserve_ms']/1000):
                        # Both stones are selected. Resource drainage can take
                        # longer and remains owned by the worker/wait_idle().
                        complete = True
                        best['stop_reason'] = result.get('stop_reason', 'budget')
                        break
            finally:
                if self.busy:
                    self.cancellation.set()
            best['elapsed_ms'] = (time.monotonic()-started)*1000
            best['allowance'] = limits
            if self.external and not complete and (cancel is None or not cancel.is_set()):
                raise TimeoutError('Opponent did not return a move within its allowance')
            return best
        finally:
            self.lock.release()

    def close(self):
        try:
            self.cancellation.set()
            if self.process.is_alive():
                try:
                    self.connection.send(None)
                except (BrokenPipeError, OSError):
                    pass
                self.process.join(.2)
                if self.process.is_alive():
                    self.process.terminate()
                    self.process.join(2)
            self.connection.close()
        finally:
            if self.timer is not None:
                self.timer.timeEndPeriod(1)
                self.timer = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
