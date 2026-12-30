"""A search of whole turns, for a clock or a large number of simulations.

Complete turns, of two stones or the one that is left, compete. Each has a search graph of its own, whose root is the
position after the turn, and several threads search these graphs at once, so that one game fills the GPU's batches. The
better half of the turns goes on with about twice the simulations each, until a few finalists share what is left. A turn
is worth what the opponent's search after it expects from its best reply.

First comes one look at the position itself, which finds the turns that win on the spot, then a short search after each of
the network's best first stones. That ranks the second stones and gives the turns their first values.

Beside all this the threat solver looks further than it does within the graphs: for a win by force of the side to move, for
a threat that its turn has to meet, and after each turn that goes on for a win of the opponent's."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import math
import os
import threading
import time

import numpy as np

THREADS = min(12, os.cpu_count() or 1)    # search pools of a game; each has a thread
GRAPHS = 6       # graphs of a pool: threads x graphs turns can be searched at the same time
SLICE = 2048     # simulations of the longest sequential halving within a turn's search
FIRST = 16       # first stones whose second stones a short search ranks
LOOK = 48        # simulations of that search
LEAST = 48       # simulations a turn gets before it may drop out
FINALISTS = 4    # turns that are searched to the end
WAIT = 8, 128    # evaluations of one search that may be pending, the more the fewer searches run
ROWS = 512       # pending evaluations of all of them that this is to reach, for full batches
BATCH = 256      # positions of one launch of an engine that takes any number
LIMIT = 8192     # expanded nodes a graph keeps from rung to rung; it forgets them for the next turn
CACHE = 1024     # evaluations a pool keeps for positions that come back
SOLVERS = 6      # threads that ask the threat solver
NODES = 1 << 16  # its nodes for the position after a turn that has reached the second rung
DEEPER = 8       # times as many for one further up, and for the position itself
TREE = dict(puct=1.8, urgency=.7, threat_nodes=64, gumbel_scale=0., q_range_floor=0., round_barrier=True, in_flight=WAIT[0])


class Turn:
    """A complete turn in the running: its `value` for the mover, the last rung it entered and what it cost."""

    def __init__(self, stones, weight, value):
        self.stones, self.weight, self.value, self.weight_log = stones, weight, value, 0.
        self.slot, self.rung, self.running, self.simulations, self.asked = None, -1, False, 0, 0
        self.studied = 0        # nodes the threat solver has spent on it, or infinity if it has seen everything
        self.distance = None    # placements until its proven loss


def ladder(count, finalists):
    """How many turns enter each rung: all, then half as many each time, down to the finalists."""
    sizes = [count]
    while sizes[-1] > finalists:
        sizes.append(max(finalists, (sizes[-1]+1)//2))
    return sizes


class TurnSearch:
    """The graphs and threads one game searches its turns with. They stay from turn to turn until close()."""

    def __init__(self, evaluator, version, history, *, cache=None, threads=THREADS, graphs=GRAPHS, finalists=FINALISTS,
                 first=FIRST, look=LOOK, least=LEAST, prior=1., rows=ROWS, wait=WAIT[1], slice=SLICE, nodes=NODES,
                 seed=1740, **tree):
        from hybrid_scheduler import SearchPool
        from neural_search import GameGraph
        self.evaluator, self.pools, self.graphs = evaluator, [], []
        self.solvers = ThreadPoolExecutor(SOLVERS, 'threats') if nodes and (TREE | tree)['threat_nodes'] else None
        self.finalists, self.first, self.look, self.least, self.prior = finalists, first, look, least, prior
        self.rows, self.wait, self.nodes = rows, wait, nodes
        self.rate = None    # simulations a millisecond of all threads in the last turn that took long enough to tell
        try:
            for thread in range(threads):
                mine = [GameGraph(evaluator, version, history, seed=seed+thread*graphs+i, cache=cache, tactics=True,
                                  limit=LIMIT, **TREE | tree) for i in range(graphs)]
                self.graphs += mine
                self.pools.append(SearchPool(mine, quantum=slice, views=1, depth=8, work=1, cache=CACHE,
                                             seed=seed+thread))
        except BaseException:
            self.close()
            raise
        self.slots = [(p, g) for g in range(graphs) for p in range(threads)]    # neighbours in rank on other threads

    def close(self):
        if self.solvers is not None:
            self.solvers.shutdown(cancel_futures=True)
        for pool in self.pools:
            pool.close()
        for graph in self.graphs:
            graph.close()
        self.pools, self.graphs = [], []

    def search(self, history, side, remaining, *, end=None, simulations=None, stopped=lambda race: False,
               publish=lambda race: None):
        """The best turn for `side`, which has `remaining` stones to place after `history`, until time.monotonic() is
        `end` and within about `simulations` in all, whichever comes first of those that are given. `stopped(race)`, asked
        all the time, ends the search early; `publish(race)` is called when the turns are ranked and when a rung opens.
        Returns the finished Race with what it cost: `stones` is None when the time was too short or the position is lost."""
        from hybrid_scheduler import InferenceService
        history = [list(map(int, cell)) for cell in history]
        for pool in self.pools:
            pool.retarget(0, history, work=1)    # the service of the last turn stopped it
        batch = self.evaluator.max_batch if getattr(self.evaluator, 'flat', None) is None else BATCH
        service = InferenceService(self.pools, [self.evaluator], batch_size=batch, quantum=64, pending=4, flights=3)
        race = Race(self, service, history, side, remaining, end, simulations, stopped, publish)
        try:
            service.start(continuous=True)
            service.launch()
            race.run()
        finally:
            for answer in race.studies:
                answer.cancel()
            service.close()
        stats = service.stats()
        race.evaluated, race.batches = stats['launched_rows'], stats['batches']
        return race


class Race:
    """One search of a TurnSearch: its `turns`, its clock and its simulations (`spent` so far), and the searches that run.
    The best turn is `stones`, worth `value` to the side to move. `exact_winner` is that side when the turn wins for sure,
    `plies` placements from the start, and the other one when the position is lost, else -1."""

    def __init__(self, search, service, history, side, remaining, end, simulations, stopped, publish):
        self.search, self.service, self.history, self.side, self.remaining = search, service, history, side, remaining
        self.end, self.budget = math.inf if end is None else end, math.inf if simulations is None else simulations
        self.stopped, self.publish = stopped, publish
        self.tokens = dict.fromkeys(search.slots, 0)
        self.turns, self.sizes, self.racing, self.lost, self.spent, self.promised = [], [], [], [], 0, 0
        self.studies, self.asked, self.keep = [], [], ()    # what the threat solver is asked, and the cells that stop a threat
        self.open, self.lock = [], threading.Lock()         # the questions that no thread has started on
        self.leaving, self.closed = {}, False    # turns out of the race that are still searched, by slot
        self.stones, self.value, self.exact_winner, self.plies = None, None, -1, 0
        self.began, self.before = time.monotonic(), 0

    def over(self):
        return (self.exact_winner == self.side or self.closed or self.stopped(self) or self.spent >= self.budget or
                time.monotonic() >= self.end)

    def pace(self):
        """Simulations a millisecond: those of this search once it has gone on for a while, before that of the last."""
        ms, done = (time.monotonic()-self.began)*1000, self.spent-self.before
        return self.search.rate if self.search.rate and (ms < 20 or done < 2000) else max(done, 1)/max(ms, .1)

    def left(self):
        """The simulations there is still room for."""
        return max(0, min(self.budget-self.spent-self.promised, (self.end-time.monotonic())*1000*self.pace()))

    def ask(self, slot, stones, samples, work=0, ms=0., others=0, fresh=True):
        """Has the graph at `slot` search the position after `stones`, with `work` simulations or for `ms` milliseconds.
        `others` is how many searches run beside this one: the fewer, the more of its evaluations may be pending. A
        `fresh` search forgets what the graph holds."""
        self.promised += work
        pending = max(WAIT[0], min(self.search.wait, self.search.rows//others)) if others else WAIT[0]
        self.service.retarget(*slot, self.history+stones, expected=self.tokens[slot], work=work, ms=ms, samples=samples,
                              views=1, in_flight=pending, keep=1 if fresh else None)

    def study(self, turn, nodes):
        """Has another thread ask the threat solver whether the opponent wins by force after `turn`, or without a turn
        whether this side does, or the opponent should it pass."""
        if self.search.solvers is not None:
            self.asked.append(turn)
            with self.lock:
                self.open.append((turn, nodes))
            self.studies.append(self.search.solvers.submit(self.solve))

    def solve(self):
        """On a thread of the solver's: (answer, turn, nodes) of the most important question, the one about the position
        itself, else about the turn that has come furthest and is worth most by now."""
        from neural_search import threats
        with self.lock:
            question = max(self.open, key=lambda q: (math.inf, 0) if q[0] is None else (q[0].rung, q[0].value))
            self.open.remove(question)
        turn, nodes = question
        if turn is not None and turn not in self.racing:    # refuted meanwhile
            return None, turn, nodes
        stones, other = (turn.stones, 0) if turn is not None else ([], nodes//8)
        return threats(self.history+stones, nodes, other, other), turn, nodes

    def heed(self):
        """Takes the answers of the threat solver that have come. True when one changes the race."""
        changed = False
        for study in [study for study in self.studies if study.done()]:
            self.studies.remove(study)
            answer, turn, nodes = study.result()
            self.asked.remove(turn)
            if answer is None:
                continue
            if turn is None and answer.winner == self.side:
                self.win(answer.turn, answer.plies)
                return True
            if turn is None and answer.refuted:
                self.keep, changed = set(map(tuple, answer.keep)), True
                for other in [other for other in self.racing if not self.holds(other)]:
                    self.refute(other, answer.refuted)
            elif turn is not None and answer.winner == 1-self.side:
                self.refute(turn, len(turn.stones)+answer.plies)
                changed = True
            elif turn is not None:
                turn.studied = nodes if answer.nodes >= nodes else math.inf    # with nodes left it has seen everything
                self.look_deeper(turn)
        return changed

    def look_deeper(self, turn):
        """Asks about a turn that has got on in the race, unless all is said or an answer is on its way."""
        nodes = self.search.nodes*(DEEPER if turn.rung > 1 or turn.rung == len(self.sizes)-1 else 1)
        if turn in self.racing and turn.studied < nodes and turn not in self.asked:
            self.study(turn, nodes)

    def holds(self, turn):
        """Whether the turn does anything against the threat, if there is one."""
        return not self.keep or any(tuple(stone) in self.keep for stone in turn.stones)

    def refute(self, turn, distance):
        """Takes a turn that loses by force out of the race. The next in line gets its graph."""
        if turn not in self.racing:
            return
        self.racing.remove(turn)
        self.lost.append(turn)
        turn.value, turn.distance = -1., distance
        self.entered[turn.rung] -= 1
        if turn.running:    # its graph is free once the search is done
            turn.running, self.leaving[turn.slot] = False, turn
            self.running[turn.rung] -= 1
        else:
            self.free.append(turn.slot)
            self.enter()

    def answers(self):
        """[(slot, event)] of the searches that finish next, or [] when the threat solver has news before; None once the
        search is over."""
        while not self.over():
            wait = min(20., max(0., self.end-time.monotonic())*1000)
            found = []
            while self.service.wait(wait) and (event := self.service.event()) is not None:
                slot, wait = (event['producer'], event['game']), 0.
                self.tokens[slot] = event['token']
                self.spent += event.get('completed', 0)
                found.append((slot, event))
            if self.heed() or found:
                return found
        return None

    def worth(self, event, mover):
        """What a finished search says its position, with `mover` to move, is worth to the side that chooses its turn: the
        reply that the improved policy expects."""
        if event['exact_winner'] >= 0:
            return 1. if event['exact_winner'] == self.side else -1.
        value = float(event['edges'][:, 5] @ event['edges'][:, 3])
        return value if mover == self.side else -value

    def win(self, stones, plies):
        self.stones, self.value = [list(map(int, s)) for s in stones][:self.remaining], 1.
        self.exact_winner, self.plies = self.side, plies

    def run(self):
        self.study(None, self.search.nodes*DEEPER)
        if not self.look() or not self.turns:
            return
        if len(self.turns) == 1:
            self.stones, self.value = self.turns[0].stones, self.turns[0].value
            return
        self.publish(self)
        self.began, self.before, self.promised = time.monotonic(), self.spent, 0
        self.compete()
        ms = (time.monotonic()-self.began)*1000
        if ms >= 50:
            self.search.rate = (self.spent-self.before)/ms

    def look(self):
        """Ranks the turns. False when nothing is left to search: one wins at once, all lose or the time is up."""
        self.ask(self.search.slots[0], [], 1, work=1)
        while not (found := self.answers()):
            if found is None:
                return False
        if self.exact_winner == self.side or 'error' in found[0][1]:
            return False
        root = found[0][1]
        self.value, self.exact_winner = self.worth(root, self.side), root['exact_winner']
        if root['exact_winner'] >= 0:
            if root['exact_winner'] == self.side:
                self.win(root['winning_turn'] or [root['action']], root['proof_plies'])
            return False
        edges = root['edges'][root['edges'][:, 8] > 0]
        edges = edges[np.argsort(-edges[:, 2])]
        prior = np.exp(edges[:, 2]-edges[0, 2])
        prior /= prior.sum()
        stones = edges[:, :2].astype(int).tolist()
        if self.remaining == 1:
            self.turns = [Turn([stone], p, self.value) for stone, p in zip(stones, prior)]
            return True
        likely = max(4, int(np.searchsorted(np.cumsum(prior), .995))+1)
        waiting, after = {}, {}
        count = min(self.search.first, likely, len(stones), len(self.search.slots))
        for i, slot in enumerate(self.search.slots[:count]):
            self.ask(slot, [stones[i]], 8, work=self.search.look, others=count)
            waiting[slot] = i
        while waiting:
            found = self.answers()
            if found is None or self.exact_winner == self.side:
                return False
            for slot, event in found:
                i = waiting.pop(slot)
                if event.get('exact_winner') == self.side:
                    self.win([stones[i], *(event['winning_turn'] or [event['action']])], event['proof_plies']+1)
                    return False
                if event.get('exact_winner', 0) < 0:
                    after[i] = event
        if not after:
            return False
        # The first stones' improved policy, as a search that found these values has it, times that of the second ones.
        values = np.array([self.worth(event, self.side) for event in after.values()])
        score = np.log(prior[list(after)])+(values-values.min())/max(np.ptp(values), 1e-8)*(50+self.search.look)*.1
        first = np.exp(score-score.max())
        first /= first.sum()
        turns = {}
        for p, (i, event) in zip(first, after.items()):
            for edge in event['edges'][(event['edges'][:, 8] > 0) & (event['edges'][:, 5] > 1e-5)]:
                second, weight, value = edge[:2].astype(int).tolist(), p*edge[5], float(edge[3])
                same = turns.get(frozenset(map(tuple, (stones[i], second))))
                if same is None:
                    turns[frozenset(map(tuple, (stones[i], second)))] = Turn([stones[i], second], weight, value)
                else:    # placed in the other order
                    same.weight, same.value = same.weight+weight, (same.value+value)/2
        self.turns = sorted(turns.values(), key=lambda turn: -turn.weight)
        return True

    def compete(self):
        """Lets the turns climb the ladder, and chooses among those that got furthest."""
        turns = [turn for turn in self.turns if self.holds(turn)] or self.turns
        count, finalists = min(len(turns), len(self.search.slots)), self.search.finalists
        while count > finalists and self.left()/(len(ladder(count, finalists))+.5)/count < self.search.least:
            count -= 1
        self.sizes, self.work = ladder(count, finalists), {}
        self.entered, self.running = [0]*len(self.sizes), [0]*len(self.sizes)    # turns that reached a rung, are on it
        self.backlog, self.free = iter(turns), list(self.search.slots)
        for _ in range(count):
            self.enter()
        while any(self.running):
            found = self.answers()
            if self.exact_winner == self.side:
                return
            for slot, event in self.last_words() if found is None else found:
                self.settle(slot, event)
                if self.exact_winner == self.side:
                    return
            if found is None:
                break
            self.rank()
            for rank, turn in enumerate(self.racing[:max(self.sizes[1:], default=0)]):
                if not turn.running and turn.rung+1 < len(self.sizes) and self.admits(turn.rung+1, rank):
                    self.climb(turn)
        # What the threat solver still says about the best turn may take the time that is left, if any.
        while None in self.asked or self.best() in self.asked:
            if not wait(self.studies, max(0., min(1., self.end-time.monotonic())), FIRST_COMPLETED).done:
                break
            self.heed()
            if self.exact_winner == self.side:
                return
        # When every turn that was tried loses, the longest defence.
        chosen = self.best() or max(self.lost, key=lambda turn: turn.distance, default=None)
        if chosen is not None:
            self.stones, self.value = chosen.stones, chosen.value

    def enter(self):
        """Starts the next turn in line if a graph is free for it."""
        turn = next(filter(self.holds, self.backlog), None) if self.free and not self.over() else None
        if turn is not None:
            turn.slot, turn.weight_log = self.free.pop(0), float(np.log(turn.weight))
            self.racing.append(turn)
            self.climb(turn)

    def rank(self):
        """Puts the best turns first. As in a sequential halving, a turn's prior counts for less the more simulations the
        values rest on."""
        values = [turn.value for turn in self.racing]
        low, spread = min(values, default=0.), max(np.ptp(values), 1e-8) if values else 1.
        scale = (50+max((turn.simulations for turn in self.racing), default=0))*.1/spread
        self.racing.sort(key=lambda turn: -(self.search.prior*turn.weight_log+scale*(turn.value-low)))

    def admits(self, rung, rank):
        """Whether a rung takes the turn that is now the `rank`-th best, from 0. While others are still on the rungs
        below, no more of its places are given away than the share of the turns that have come through."""
        if rank >= self.sizes[rung]:
            return False
        below = sum(self.running[:rung])
        return not below or self.entered[rung] < self.sizes[rung]*(1-below/self.sizes[rung-1])

    def climb(self, turn):
        """Starts the turn's search on the next rung. The last rung goes on to the end and is planned to cost half as much
        again as each of the others."""
        rung, last, work, ms = turn.rung+1, len(self.sizes)-1, 0, 0.
        if rung < last:
            if rung not in self.work:
                self.work[rung] = max(self.search.least, int(self.left()/(last-rung+1.5)/self.sizes[rung]))
                if rung:
                    self.publish(self)
            work = self.work[rung]
        else:
            if self.budget < math.inf:
                work = int((self.budget-self.spent-self.promised)/max(1, self.sizes[last]-self.entered[last]))
            if self.end < math.inf:
                ms = (self.end-time.monotonic())*1000
            if self.budget < math.inf and work < 8 or self.end < math.inf and ms < 2:
                return
        samples = 8 if turn.simulations < 256 else 16 if turn.simulations < 1536 else 24
        self.ask(turn.slot, turn.stones, samples, work, ms, self.sizes[rung], fresh=not rung)
        turn.rung, turn.running, turn.asked = rung, True, work
        self.entered[rung] += 1
        self.running[rung] += 1
        if rung:
            self.look_deeper(turn)

    def settle(self, slot, event):
        """Takes the result of a turn's search."""
        turn = self.leaving.pop(slot, None)
        if turn is not None:
            self.promised -= turn.asked
            self.free.append(slot)
            self.enter()
            return
        turn = next((turn for turn in self.racing if turn.running and turn.slot == slot), None)
        if turn is None:
            return
        turn.running = False
        self.running[turn.rung] -= 1
        self.promised -= turn.asked
        if 'error' in event:
            return
        turn.simulations += event['completed']
        turn.value = self.worth(event, 1-self.side)
        if event['exact_winner'] == self.side:
            self.win(turn.stones, event['proof_plies']+len(turn.stones))
        elif event['exact_winner'] >= 0:
            self.refute(turn, len(turn.stones)+event['proof_plies'])

    def last_words(self):
        """The results of the searches that the end interrupts."""
        self.closed = True
        self.service.cancel()
        events = [event for event in self.service.close(completions=True) or () if 'edges' in event]
        self.spent += sum(event['completed'] for event in events)
        return [((event['producer'], event['game']), event) for event in events]

    def best(self):
        """The turn of highest value among those that finished the highest rung, None before any did."""
        done = [(turn.rung-turn.running, turn) for turn in self.racing if turn.simulations]
        highest = max((rung for rung, _ in done), default=None)
        return max((turn for rung, turn in done if rung == highest), key=lambda turn: turn.value, default=None)
