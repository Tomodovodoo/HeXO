"""Learner of hexnet2: packed replay stores (replay.py), strip batches, Muon, cosine cycles and averaged weights.

One process, one GPU. A background thread samples and renders each step's positions; the step runs them as a few strips
of equal width, accumulates their gradients and updates once. Every batch is a function of the seed and the step, so a
resumed run continues with the batches it would have seen.

    python strip_learn.py init RUN --source CHECKPOINT --store STORE [--channels 160 --blocks 16]
    python strip_learn.py train RUN [--cycles N]

RUN/config.json holds Settings; edit it between cycles. A cycle warms up, follows a cosine to `floor` and exports the
averaged weights to RUN/checkpoints/<step>.pt, which hexnet.load_model reads. replay.py may append
games to the store at any time; the next cycle sees them.

`init` also saves the network it started from as RUN/teacher.pt. Parts with a `teacher` weight learn its policy instead
of a stored search, and its value beside the result: dense targets for any position, which carry a network over to smaller
boards and keep what it knows while few good searches are at hand. Of several files RUN/teacher*.pt the mean judgement
counts. Teachers see the position in another symmetry than the student, whose best answer is then their mean over the
symmetries. On 300 searched positions that mean was closer to the searches than a single view, by 0.02 nats, and single
values differed between symmetries by 0.03.
"""
import argparse
import contextlib
from dataclasses import asdict, dataclass, field
import fnmatch
import functools
import json
import math
import os
from pathlib import Path
import queue
import threading
import time

import numpy as np
import torch
from torch.nn import functional as F

import hexnet2
from hexnet2 import MAPS, POLICIES, VALUES
from hexstrip import CROP, LEGAL, OPPONENT, OWN, Layout, Strip
import replay

LINE = 128    # replay's code bit of the six that ended the game


@dataclass
class Part:
    """A share of every batch: trainable positions of the sources matching `source`, those with the policy of a full search
    (True), with that of a quick one ('quick'), without any (False) or all (None). `policy`, `placed`, `teacher` and `value`
    scale the losses against the search policy, the stone that was played, the teacher and the values for its rows;
    `surprise` is the part of the sampling weight that follows the search's surprise instead of being uniform. `newest`
    limits the part to the positions stored last; 0 takes all.

    A Gumbel search plays a sample of its policy, so the stones of a stronger player teach like one-hot searches: noisy,
    but there are as many positions with nothing else to learn a policy from."""
    source: str
    share: float
    searched: bool | str | None = True
    policy: float = 1.
    placed: float = 0.
    value: float = 1.
    teacher: float = 0.
    surprise: float = 0.
    newest: int = 0

    @property
    def weights(self):
        """Of its rows in an Item."""
        return self.policy, self.value, self.teacher, self.placed

    def rows(self, store, held_out, validation=False):
        """Its training positions, ascending, or the held-out ones of the same period."""
        def pick(validation):
            return np.sort(np.concatenate([np.zeros(0, np.int64)]+[
                store.rows(s, policy=self.searched, validation=validation, fraction=held_out)
                for s in store.meta['sources'] if fnmatch.fnmatchcase(s, self.source)]))
        rows = pick(False)
        if not len(rows):
            raise ValueError(f'No positions for {self}; the store has {store.meta["sources"]}')
        first = rows[-self.newest] if 0 < self.newest < len(rows) else 0
        rows = pick(True) if validation else rows
        return rows[np.searchsorted(rows, first):]


@dataclass
class Settings:
    store: str
    parts: list = field(default_factory=lambda: [asdict(Part('*', 1.))])
    batch: int = 512
    steps: int = 10000            # of one cycle
    until: float = 0.             # or the time.time() at which this cycle ends: its rate then follows the clock
    warmup: int = 500
    lr: float = 1e-3              # peak rate of Muon's matrices
    vector_lr: float = 5e-4       # peak rate of everything else (AdamW)
    floor: float = .02            # rate at the end of a cycle over its peak
    weight_decay: float = .02
    clip: float = 4.              # of the global gradient norm
    ema: float = .999
    turned: float = .5            # share of the boards drawn in any symmetry: three times as many views as the evaluators'
    max_cells: int = 200000       # of one strip: bounds the memory of its activations
    min_cells: int = 80000        # boards of one width with fewer share a wider strip: a step launches fewer kernels
    held_out: float = .02         # share of games kept for validation
    validation: int = 4096        # held-out positions per part
    check: int = 2000             # steps between validations within a cycle; the averages of each stay in RUN/averages
    seed: int = 1
    plain: bool = False           # train only what a HexNet has: hexnet2.revert then gives one with the same outputs
    # Loss weights per position.
    policy: float = 1.
    partner: float = .15
    reply: float = .15
    soft: float = 8.              # KataGo's; its gradients are far smaller than those of the policy
    optimistic: float = 1.
    value: float = 1.
    own: float = .75              # share of the position's own search value in the value's target, where it was searched
    bootstrap: float = .7         # share of the long average in the rest of it; what remains is the result (see objective)
    averages: float = .4          # each of the three temporal value averages
    doubt: float = 2.
    occupancy: float = .5         # per position the cell losses of four maps, summed over empty cells and divided by 100
    line: float = .5
    teacher_value: float = 1.


# Data

class Epochs:
    """Endless rows of one part: every epoch visits each row floor(w) or ceil(w) times, w its weight over the mean."""

    def __init__(self, store, part, held_out, seed):
        self.rows = part.rows(store, held_out)
        weight = np.ones(len(self.rows))
        surprise = np.asarray(store.surprise[self.rows], np.float64)
        known = np.isfinite(surprise)
        if part.surprise and surprise[known].sum() > 0:    # rows without one count as average
            weight[known] += part.surprise*((surprise[known]/surprise[known].mean()).clip(max=8)-1)
        self.edges = weight.cumsum()*(len(weight)/weight.sum())
        self.seed, self.current = seed, None

    def epoch(self, k):
        if self.current is None or self.current[0] != k:
            rng = np.random.default_rng((*self.seed, k))
            picks = np.searchsorted(self.edges, np.arange(len(self.rows))+rng.random()*.999999).clip(max=len(self.rows)-1)
            self.current = k, self.rows[rng.permutation(picks)]
        return self.current[1]

    def take(self, start, n):
        out = [self.rows[:0]]
        while n:
            k, at = divmod(start, len(self.rows))
            out.append(self.epoch(k)[at:at+n])
            start, n = start+len(out[-1]), n-len(out[-1])
        return np.concatenate(out)


@dataclass
class Item:
    """The positions of one step, or some to validate on: strips for the network and, for those with a teacher weight,
    strips for the teacher. weights [positions, 4]: of the search policy, the values, the teacher and the placement."""
    boards: list
    lessons: list
    weights: np.ndarray


def symmetries(store, rows, rng, turned=0.):
    """[2, positions]: a tight symmetry, as evaluators use, for the board of every position and, independently, for its lesson.
    A share `turned` of the boards takes any of the twelve instead, unless that makes the longer side half as long again."""
    out = np.stack([store.tighten(rows, k) for k in rng.integers(0, 12, (2, len(rows)))])
    if turned:
        other, longer = rng.integers(0, 12, len(rows)), lambda k: store.sides(rows, k).max(1)
        out[0] = np.where((rng.random(len(rows)) < turned) & (longer(other) <= 1.5*longer(out[0])), other, out[0])
    return out


def render(store, rows, symmetry, weights, margin, lesson_margin, max_cells, min_cells=12000):
    taught = np.flatnonzero(weights[:, 2])
    cells = dict(max_cells=max_cells, min_cells=min_cells)
    lessons = store.render(rows[taught], symmetry[1, taught], margin=lesson_margin, **cells) if len(taught) else []
    for b in lessons:
        b.index = taught[b.index]
    return Item(store.render(rows, symmetry[0], margin=margin, **cells), lessons, weights)


class Feed:
    """The Items of steps first, first+1, ... from a background thread."""

    def __init__(self, store, s, margins, first=0, depth=4):
        self.store, self.s, self.margins, parts = store, s, margins, [Part(**p) for p in s.parts]
        self.epochs = [Epochs(store, p, s.held_out, (s.seed, i)) for i, p in enumerate(parts)]
        share = np.cumsum([0]+[p.share for p in parts])/sum(p.share for p in parts)
        self.counts = np.diff(np.round(share*s.batch).astype(int))
        self.weights = np.repeat([p.weights for p in parts], self.counts, 0).astype(np.float32)
        self.queue, self.stop = queue.Queue(depth), threading.Event()
        self.thread = threading.Thread(target=self._run, args=(first,), daemon=True)
        self.thread.start()

    def batch(self, step):
        rows = np.concatenate([e.take(step*n, n) for e, n in zip(self.epochs, self.counts.tolist())])
        symmetry = symmetries(self.store, rows, np.random.default_rng((self.s.seed, 1 << 20, step)), self.s.turned)
        weights = self.weights.copy()
        weights[:, 0] *= self.store.trust[rows]
        return render(self.store, rows, symmetry, weights, *self.margins, self.s.max_cells, self.s.min_cells)

    def _run(self, step):
        try:
            while not self.stop.is_set():
                self._put(self.batch(step))
                step += 1
        except BaseException as error:    # noqa: BLE001 - raised again in the consumer
            self._put(error)

    def _put(self, item):
        while not self.stop.is_set():
            with contextlib.suppress(queue.Full):
                return self.queue.put(item, timeout=.2)

    def __next__(self):
        item = self.queue.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        self.stop.set()
        self.thread.join()


def mover(device):
    """numpy array -> tensor on `device`."""
    cuda = torch.device(device).type == 'cuda'

    def move(array):
        tensor = torch.from_numpy(np.ascontiguousarray(array))
        return tensor.pin_memory().to(device, non_blocking=True) if cuda else tensor
    return move


class Batch:
    """One strip of positions and targets on the training device; `guide` is teach()'s result."""

    def __init__(self, boards, weights, device, guide=None):
        move, t = mover(device), boards.targets
        self.samples = len(t)
        codes = move(boards.codes)
        self.strip = Strip(Layout(boards.heights, boards.width, device), codes, move(t['cells'].astype(np.float32)))
        self.when = move(boards.when)
        self.entry_cell, self.entry_prob, self.entry_head = move(boards.entry_cell), move(boards.entry_prob), move(boards.entry_head)
        self.far, self.weight, self.known = move(t['far']), move(t['weight']), move(t['known'])
        self.value, self.value_weight = move(t['value']), move(t['value_weight'])
        self.far_cells, self.remaining = move(t['far_cells']), move(t['remaining'])
        self.policy_scale, self.value_scale, self.taught, self.placed = (move(weights[boards.index, k]) for k in range(4))
        self.lesson = None if guide is None else guide(self.strip, boards)


def cell_softmax(logits, strip, far, far_cells):
    """The policy of each board, fp32: probabilities of its legal cells [N] and of all legal cells outside together
    [samples], whose logit is `far` where there are any."""
    sample, logits = strip.layout.sample, logits.float().masked_fill((strip.codes & LEGAL).eq(0), -math.inf)
    far = far.float().masked_fill(far_cells.eq(0), -math.inf)
    top = torch.maximum(far, strip.layout.total(logits, 'max'))
    inside, outside = (logits-top[sample]).exp(), (far-top).exp()
    total = outside+strip.layout.total(inside)
    return inside/total[sample], outside/total


@functools.lru_cache(None)
def turns():
    """[12, 12, 2, 2]: (x, y) of a cell under symmetry i times turns()[i, j] is its (x, y) under symmetry j."""
    m = replay.symmetries().reshape(12, 2, 2)
    return np.rint(np.linalg.inv(m)).astype(np.int64)[:, None] @ m


@torch.no_grad()
def teach(teachers, item, device):
    """The teachers' mean judgement of the positions of an Item: a function (strip, boards) -> (its probabilities on the cells of
    the Boards drawn in a strip [N], its mass on legal cells outside them [samples], its value [samples]). The lessons may
    show a position in another symmetry and with another margin than the boards."""
    if not item.lessons:
        return None
    move, size, begin, cells = mover(device), len(item.weights), 0, []
    place = np.zeros((size, 7), np.int64)    # of a position's lesson: symmetry, x, y, width, height, stride, first cell
    outside, value = (torch.zeros(size, device=device) for _ in range(2))
    for b in item.lessons:
        t, index = b.targets, move(b.index)
        strip = Strip(Layout(b.heights, b.width, device), move(b.codes), move(t['cells'].astype(np.float32)))
        far_cells, views = move(t['far_cells']), []
        for teacher in teachers:
            out = teacher.heads(strip, policy_only=True)
            views.append((*cell_softmax(out['spatial'][:, 0], strip, out['far'][:, 0], far_cells), out['value'][:, 0].float().sigmoid()))
        inside, far, value[index] = (sum(v)/len(views) for v in zip(*views))
        cells.append(inside)
        outside[index] = far/far_cells.clamp_min(1)
        rows = b.heights-1    # without the padding
        place[b.index] = np.stack((b.symmetry, t['x'], t['y'], t['cells']//rows, rows, np.full(len(t), b.width),
                                   begin+(np.cumsum(b.heights)-b.heights)*b.width), 1)
        begin += len(b.codes)
    cells = torch.cat(cells)

    def lesson(strip, boards):
        layout, t, at, index = strip.layout, boards.targets, place[boards.index], move(boards.index)
        turn = turns()[boards.symmetry, at[:, 0]]
        corner = (np.stack((t['x'], t['y']), 1)[:, None] @ turn)[:, 0]-at[:, 1:3]    # the board's first cell on the lesson's
        p = torch.arange(len(strip), device=device)
        x, y, xx, xy, yx, yy, width, height, stride, first = move(
            np.concatenate((corner, turn.reshape(-1, 4), at[:, 3:]), 1).astype(np.int32))[layout.sample].unbind(1)
        column, row = p % layout.width, layout.rows[p//layout.width, 3]
        x, y = x+column*xx+row*yx, y+column*xy+row*yy
        drawn = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        inside = torch.where(drawn, cells[torch.where(drawn, first+y*stride+x, 0)], outside[index][layout.sample])
        inside = torch.where((strip.codes & LEGAL).ne(0) & (stride > 0), inside, 0)
        return inside, (1-layout.total(inside)).clamp_min(0), value[index]
    return lesson


# Losses

def objective(out, b, s):
    """(the summed loss of a batch, {name: (sum, weight)} of its unweighted parts)."""
    strip, sample, total = b.strip, b.strip.layout.sample, b.strip.layout.total
    spatial, codes = out['spatial'].float(), strip.codes
    n = len(POLICIES)

    # Policies: a softmax per position over its legal cells on the board and one entry for all legal cells outside.
    logits = spatial[:, :n].masked_fill((codes & LEGAL).eq(0)[:, None], -math.inf)
    far = out['far'].float().masked_fill(b.far_cells.eq(0)[:, None], -math.inf)
    top = torch.maximum(far.detach(), total(logits.detach(), 'max')).clamp_min(-1e9)
    normaliser = top+((far-top).exp()+total((logits-top[sample]).exp())).log()
    heads = len(replay.HEADS)
    owner, head = b.entry_head//heads, b.entry_head % heads
    gathered = torch.zeros(b.samples*heads, device=spatial.device).index_add(0, b.entry_head, spatial[b.entry_cell, head]*b.entry_prob)
    outside = torch.where(b.far > 0, far[:, :heads].clamp_min(-1e9), 0)*b.far
    entropy = normaliser[:, :heads]-gathered.view(-1, heads)-outside    # cross entropies [samples, HEADS]

    def against_search(column, prob, rest):
        """Cross entropies of another policy with one on the entries of the search's policy and on the cells outside."""
        inside = torch.zeros_like(rest).index_add(0, owner, spatial[b.entry_cell, column]*prob)
        return normaliser[:, column]-inside-torch.where(rest > 0, far[:, column].clamp_min(-1e9), 0)*rest
    searched, beyond = torch.where(head == 0, b.entry_prob, 0), b.far[:, 0]
    mass = (beyond**.25).index_add(0, owner, searched**.25).clamp_min(1e-9)
    soft = against_search(POLICIES.index('soft'), searched**.25/mass[owner], beyond**.25/mass)
    optimistic = against_search(POLICIES.index('optimistic'), searched, beyond)
    own = b.weight[:, 0]*b.policy_scale

    def against_placement(column):
        """Cross entropies of a policy with the stone that was played, one of the cells outside if it is not drawn."""
        played = b.when == 1
        logit = total(torch.where(played, spatial[:, column], 0))
        return normaliser[:, column]-torch.where(total(played.float()) > 0, logit, far[:, column].clamp_min(-1e9))

    # The divergences of the policy, the soft one and the value from the teacher's, softened as the stored searches are.
    lessons = {}
    if b.lesson is not None:
        target, rest, judged = b.lesson
        lessons['teacher_value'] = (F.binary_cross_entropy_with_logits(out['value'][:, 0].float(), judged, reduction='none')
                                    - torch.special.entr(judged)-torch.special.entr(1-judged)), b.taught, s.teacher_value
        rest = torch.where(b.far_cells > 0, rest, 0)
        for name, column in (('teacher', 0), ('teacher_soft', POLICIES.index('soft'))):
            if column:
                target, rest = (torch.where(v < 1e-4, 0, v)**.25 for v in (target, rest))
                mass = (rest+total(target)).clamp_min(1e-9)
                target, rest = target/mass[sample], rest/mass
            cross = normaliser[:, column]-total(spatial[:, column]*target)-torch.where(rest > 0, far[:, column].clamp_min(-1e9), 0)*rest
            lessons[name] = cross-torch.special.entr(rest)-total(torch.special.entr(target)), b.taught, s.soft if column else s.policy

    # Values. Results are few and noisy: a value head trained on 1,800 games judged others equally well with either target at
    # its best, but overtraining on results alone cost it twice as much (0.063 against 0.026-0.038 nats). The search value of
    # the position itself says most: it predicts results better than the network by 0.02 nats in our games and 0.05 in Six's.
    # Trained on the long average and the result alone, the value went a third further from it, and 40 Elo were lost.
    values, doubt = out['value'].float().split((4, 1), 1)
    result, long = b.value[:, 0], b.value[:, VALUES.index('long')]
    result = torch.where(b.value_weight[:, VALUES.index('long')] > .3, torch.lerp(result, long, s.bootstrap), result)
    searched, finished = b.value_weight[:, 1] > .99, b.value_weight[:, 0]    # positions beside the games have no result
    result = torch.where(searched, torch.lerp(b.value[:, 1], result, (1-s.own)*finished), result)
    value = F.binary_cross_entropy_with_logits(values, torch.cat((result[:, None], b.value[:, 1:]), 1), reduction='none')
    value_weight = torch.cat((torch.maximum(finished, searched.float())[:, None], b.value_weight[:, 1:]), 1)*b.value_scale[:, None]
    # The error to expect of the shortest average, and from it KataGo's optimistic policy: that of the positions whose
    # next search values beat the prediction by more than about 1.5 expected errors.
    excess, doubt = b.value[:, 1]-values[:, 1].detach().sigmoid(), F.softplus(doubt[:, 0])
    error = F.huber_loss(doubt, excess**2, reduction='none', delta=.4)
    hope = ((excess/(doubt.detach()+1e-3).sqrt()-1.5)*3).sigmoid()*b.value_weight[:, 1]

    # Where stones will stand, on cells empty now; the cells of the six that ended the game, on all cells.
    when, left = b.when.int(), b.remaining[sample]
    mine = (when <= left) | ((when-left-1) % 4 >= 2)    # my remaining stones, then two of the opponent, two of mine, ...
    empty = ((codes & (OWN | OPPONENT | CROP)) == CROP).float()
    maps = spatial[:, n:]
    target = torch.stack([(when > 0) & (when <= h) & (mine if k == 0 else ~mine) for h in (6, 20) for k in (0, 1)], 1).float()
    cells = F.binary_cross_entropy_with_logits(maps[:, :4], target, reduction='none')*empty[:, None]
    occupancy = total(cells)/100
    horizon = b.known[:, [0, 0, 1, 1]]
    winner = b.known[:, 2]
    line = ((codes & LINE) > 0)[:, None] & torch.stack((winner > 0, winner < 0), 1)[sample]
    inside = strip.mask[:, None].float()
    lines = F.binary_cross_entropy_with_logits(maps[:, 4:], line.float(), reduction='none')*inside
    lines = total(lines)/100

    parts = dict(policy=(entropy[:, 0], own, s.policy), partner=(entropy[:, 1], b.weight[:, 1], s.partner),
                 reply=(entropy[:, 2], b.weight[:, 2], s.reply), soft=(soft, own, s.soft),
                 optimistic=(optimistic, own*hope, s.optimistic),
                 placed=(against_placement(0), b.placed, s.policy),
                 placed_optimistic=(against_placement(POLICIES.index('optimistic')), b.placed*hope, s.optimistic),
                 value=(value[:, 0], value_weight[:, 0], s.value), averages=(value[:, 1:], value_weight[:, 1:], s.averages),
                 doubt=(error, value_weight[:, 1], s.doubt),
                 occupancy=(occupancy, horizon, s.occupancy), line=(lines, winner.abs()[:, None].expand(-1, 2), s.line))
    parts |= lessons
    loss, stats = 0., {}
    for name, (losses, weight, scale) in parts.items():
        summed = (losses*weight).sum()
        loss = loss+scale*summed
        stats[name] = summed.detach(), weight.sum()
    return loss, stats


# Optimiser

def orthogonalise(x, steps=5):
    """The nearest semi-orthogonal matrix of each [k, m, n] matrix, roughly: Newton-Schulz iterations with Muon's
    coefficients leave the singular values between about 0.7 and 1.2."""
    wide = x.shape[1] <= x.shape[2]
    x = x if wide else x.mT
    x = x/x.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12)
    for _ in range(steps):
        gram = x @ x.mT
        x = 3.4445*x+(-4.7750*gram+2.0315*gram @ gram) @ x
    return x if wide else x.mT


class Muon:
    """Muon with Nesterov momentum on the convolution, attention, pooling and hidden matrices, AdamW on the rest. An
    orthogonal update is scaled to a root mean square of 0.2*lr per element, so both rates have the same meaning."""

    def __init__(self, model, momentum=.95):
        named = {name: p for name, p in model.named_parameters() if p.requires_grad}
        self.matrices = {}
        for name, p in named.items():
            if (name.split('.')[-1] in ('conv1', 'conv2', 'query', 'key', 'value', 'out')
                    or name.endswith(('pool.weight', 'hidden.weight'))):
                self.matrices.setdefault(tuple(p.flatten(1).shape), []).append((name, p))
        chosen = {name for group in self.matrices.values() for name, _ in group}
        rest = [p for name, p in named.items() if name not in chosen]
        self.momentum = momentum
        self.buffers = {shape: torch.zeros(len(group), *shape, device=group[0][1].device) for shape, group in self.matrices.items()}
        self.vectors = torch.optim.AdamW([dict(params=[p for p in rest if p.ndim > 1], decay=True),
                                          dict(params=[p for p in rest if p.ndim < 2], decay=False)],
                                         betas=(.9, .98), fused=rest[0].is_cuda)

    @torch.no_grad()
    def step(self, lr, vector_lr, weight_decay):
        for shape, group in self.matrices.items():
            grad, buffer = torch.stack([p.grad.flatten(1) for _, p in group]), self.buffers[shape]
            buffer.mul_(self.momentum).add_(grad)
            update = orthogonalise(grad.add_(buffer, alpha=self.momentum))
            parameters = [p for _, p in group]
            torch._foreach_mul_(parameters, 1-lr*weight_decay)
            torch._foreach_add_(parameters, [u.view_as(p) for u, p in zip(update, parameters)], alpha=-.2*lr*math.sqrt(max(shape)))
        for group in self.vectors.param_groups:
            group['lr'], group['weight_decay'] = vector_lr, weight_decay if group['decay'] else 0.
        self.vectors.step()
        # The fused AdamW leaves the version counters as they are, by which hexstrip.kept knows that its packed weights are old.
        torch.autograd.graph.increment_version([p for group in self.vectors.param_groups for p in group['params']])

    def state_dict(self):
        return dict(buffers={f'{m}x{n}': b for (m, n), b in self.buffers.items()}, vectors=self.vectors.state_dict())

    def load_state_dict(self, state):
        for (m, n), buffer in self.buffers.items():
            buffer.copy_(state['buffers'][f'{m}x{n}'])
        self.vectors.load_state_dict(state['vectors'])


def rate(step, over, s):
    """Learning rate over its peak at `step` of a cycle of which the share `over` is done: a cosine to `floor` after a linear
    warm-up."""
    return min(1, (step+1)/s.warmup)*(s.floor+(1-s.floor)*.5*(1+math.cos(math.pi*over)))


# Runs

class Learner:
    def __init__(self, run, device='cuda'):
        self.run, self.device = Path(run), torch.device(device)
        self.s = Settings(**json.loads((self.run/'config.json').read_text()))
        state = torch.load(self.run/'state.pt', map_location='cpu', weights_only=True)
        kernels = 'fused' if self.device.type == 'cuda' else 'reference'
        self.model = hexnet2.from_checkpoint(state['model'], self.device, kernels)
        if self.s.plain:
            hexnet2.plain(self.model)
        self.average = hexnet2.from_checkpoint(state['average'], self.device, kernels).requires_grad_(False)
        self.teachers = [hexnet2.from_checkpoint(torch.load(file, map_location='cpu', weights_only=True), self.device,
                                                 kernels).requires_grad_(False).eval()
                         for file in sorted(self.run.glob('teacher*.pt')) if any(p.get('teacher') for p in self.s.parts)]
        self.margins = self.model.config.margin, (self.teachers or [self.model])[0].config.margin    # that of all teachers
        self.optimiser, self.at = Muon(self.model), state['step']
        self.begin, self.over = state['begin'], state.get('over', 0.)    # of the current cycle: its first step, the share done
        if self.device.type == 'cuda':
            self._reserve()
        if state['optimiser']:
            self.optimiser.load_state_dict(state['optimiser'])

    def _reserve(self):
        """Have the allocator cache a block for the largest strip's activations wherever a backward pass keeps one. Otherwise
        every strip larger than the ones before adds new blocks, until the GPU pages memory and training slows tenfold."""
        torch.cuda.set_per_process_memory_fraction(.65)    # beyond it the allocator frees what it caches
        c = self.model.config
        blocks = [torch.empty((self.s.max_cells, c.channels), dtype=torch.bfloat16, device=self.device) for _ in range(3*c.blocks+8)]
        del blocks

    def save(self):
        """The whole training state, replaced atomically."""
        from hexnet import save_file
        save_file(self.run/'state.pt', dict(step=self.at, begin=self.begin, over=self.over, model=hexnet2.checkpoint(self.model),
                                            average=hexnet2.checkpoint(self.average), optimiser=self.optimiser.state_dict()))

    def log(self, **values):
        with open(self.run/'log.jsonl', 'a', encoding='utf-8') as file:
            file.write(json.dumps(dict(step=self.at, time=round(time.time()), **values))+'\n')
        print(json.dumps(dict(step=self.at, **values)), flush=True)

    def batches(self, item):
        guide = teach(self.teachers, item, self.device)
        for boards in item.boards:
            yield Batch(boards, item.weights, self.device, guide)

    def step(self, item, lr):
        """One update from an Item; returns the gradient norm and the summed statistics."""
        totals = {}
        for p in self.model.parameters():
            p.grad = None
        for b in self.batches(item):
            loss, stats = objective(self.model.heads(b.strip), b, self.s)
            (loss/self.s.batch).backward()
            for name, (total, weight) in stats.items():
                a = totals.setdefault(name, [0., 0.])
                a[0], a[1] = a[0]+total, a[1]+weight
        for p in self.model.parameters():    # a head without targets in this batch
            if p.grad is None and p.requires_grad:
                p.grad = torch.zeros_like(p)
        norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.s.clip))
        if math.isfinite(norm):
            self.optimiser.step(self.s.lr*lr, self.s.vector_lr*lr, self.s.weight_decay)
            with torch.no_grad():
                decay = min(self.s.ema, (self.at+1)/(self.at+10))
                torch._foreach_lerp_(list(self.average.parameters()), list(self.model.parameters()), 1-decay)
        self.at += 1
        return norm, totals

    def advance(self, seconds):
        """Count a step that took `seconds` towards the current cycle."""
        if self.s.until:    # what was left of the cycle shrinks as the time left does
            left = max(0., self.s.until-time.time())
            self.over += (1-self.over)*seconds/(left+seconds)
        else:
            self.over = (self.at-self.begin)/self.s.steps
        if self.over > 1-1e-9:
            self.over = 1.

    def train(self, steps=None, log_every=50, save_every=500, stop=lambda: False):
        """Finish the current cycle, or `steps` steps of it. The end of a cycle exports and validates the averaged weights,
        and the next step begins another one, whose length may differ. The log of a new run begins with the source's losses."""
        s, store = self.s, replay.Store(self.s.store)
        feed, last = Feed(store, s, self.margins, self.at), math.inf if steps is None else self.at+steps
        try:
            if self.at == 0:
                self.log(validation=self.validate(store))
            seen, skipped, waited, sums, t = 0, 0, 0., {}, time.time()
            while self.over < 1 and self.at < last and not stop():
                w = time.time()
                item = next(feed)
                waited += time.time()-w
                scale = rate(self.at-self.begin, self.over, s)
                norm, totals = self.step(item, scale)
                self.advance(time.time()-w)
                seen, skipped = seen+s.batch, skipped+(not math.isfinite(norm))
                for name, (total, weight) in totals.items():
                    a = sums.setdefault(name, [0., 0.])
                    a[0], a[1] = a[0]+total, a[1]+weight
                if self.at % log_every == 0 or self.over == 1 or self.at == last:
                    self.log(lr=s.lr*scale, over=round(self.over, 4), norm=round(norm, 3), skipped=skipped,
                             **{k: round(float(a)/max(float(b), 1e-9), 4) for k, (a, b) in sums.items()},
                             rate=round(seen/(time.time()-t)), waiting=round(waited/(time.time()-t), 3))
                    if skipped > log_every//5:
                        raise FloatingPointError(f'{skipped} updates since the last log had no finite gradient')
                    seen, skipped, waited, sums, t = 0, 0, 0., {}, time.time()
                if self.at % save_every == 0:
                    self.save()
                if (self.at-self.begin) % s.check == 0 and self.over < 1:
                    self.export('averages', store)
        finally:
            feed.close()
        if self.over == 1:
            self.export('checkpoints', store)
            self.begin, self.over = self.at, 0.
        self.save()

    def export(self, folder, store):
        """Write the averaged weights to RUN/folder/<step>.pt and log how they do on held-out games."""
        (self.run/folder).mkdir(exist_ok=True)
        hexnet2.save_model(self.run/folder/f'{self.at}.pt', self.average)
        self.log(validation=self.validate(store))

    @torch.no_grad()
    def validate(self, store, model=None):
        """{part: metrics} of the averaged weights on a fixed sample of each part's held-out games."""
        out, s = {}, self.s
        model = (model or self.average).eval()    # drops weights packed before the last update
        for i, part in enumerate(Part(**p) for p in s.parts):
            rows = part.rows(store, s.held_out, validation=True)
            rng = np.random.default_rng((s.seed, 1 << 21, i))
            rows = np.sort(rng.permutation(rows)[:s.validation])
            sums = {}
            for k in range(0, len(rows), s.batch):
                part_rows = rows[k:k+s.batch]
                weights = np.repeat(np.array([[1, 1, len(self.teachers) > 0, part.placed > 0]], np.float32), len(part_rows), 0)
                item = render(store, part_rows, symmetries(store, part_rows, rng), weights, *self.margins, s.max_cells, s.min_cells)
                for b in self.batches(item):
                    heads = model.heads(b.strip)
                    for name, (total, weight) in {**objective(heads, b, s)[1], **quality(heads, b)}.items():
                        a = sums.setdefault(name, [0., 0.])
                        a[0], a[1] = a[0]+float(total), a[1]+float(weight)
            out[f'{i}:{part.source}'] = dict(rows=len(rows), **{k: round(a/b, 4) for k, (a, b) in sums.items() if b})
        return out


def quality(out, b):
    """Validation only: the entropy of the search policies, which their cross entropy cannot go below, the teacher's cross
    entropy with them, agreement on the best move, squared value errors."""
    heads = len(replay.HEADS)
    entropy = torch.zeros(b.samples*heads, device=b.far.device).index_add(0, b.entry_head, torch.special.entr(b.entry_prob))
    entropy = entropy.view(-1, heads)[:, 0]+torch.special.entr(b.far[:, 0])
    has = b.weight[:, 0]
    logits = out['spatial'][:, 0].float().masked_fill((b.strip.codes & LEGAL).eq(0), -math.inf)
    best = b.strip.layout.total(logits, 'max')
    first = b.entry_head % heads == 0
    prob = torch.where(first, b.entry_prob, 0)
    owner = b.entry_head//heads
    most = torch.zeros(b.samples, device=logits.device).index_reduce(0, owner, prob, 'amax')
    hit = first & (prob == most[owner]) & (prob > 0) & (logits[b.entry_cell] >= best[owner])
    agree = torch.zeros(b.samples, device=logits.device).index_add(0, owner, hit.float()).clamp_max(1)
    p = out['value'].float().sigmoid()
    lesson = {}
    if b.lesson is not None:
        inside, rest = (v.clamp_min(1e-9).log() for v in b.lesson[:2])
        cross = -torch.zeros(b.samples, device=logits.device).index_add(0, owner, prob*inside[b.entry_cell])-b.far[:, 0]*rest
        lesson = dict(teacher_policy=((cross*has).sum(), has.sum()))
    return lesson | dict(target_entropy=((entropy*has).sum(), has.sum()), best_move=((agree*has).sum(), has.sum()),
                value_error=(((p[:, 0]-b.value[:, 0])**2*b.value_weight[:, 0]).sum(), b.value_weight[:, 0].sum()),
                search_error=(((p[:, 0]-b.value[:, 1])**2*b.value_weight[:, 1]).sum(), b.value_weight[:, 1].sum()),
                middle_error=(((p[:, 2]-b.value[:, 2])**2*b.value_weight[:, 2]).sum(), b.value_weight[:, 2].sum()))


def initialise(run, source, settings, channels, blocks, pools=(), attention=(), margin=5, seed=0):
    """Create a run whose network is `source` (a HexNet or HexNet2 checkpoint), grown to the given size and margin."""
    from hexnet import load_model, save_file
    run = Path(run)
    model = load_model(source)
    model = teacher = model if isinstance(model, hexnet2.HexNet2) else hexnet2.convert(model)
    if (channels, blocks, margin) != (model.config.channels, model.config.blocks, model.config.margin) or pools or attention:
        store, rng = replay.Store(settings.store), np.random.default_rng(seed)
        rows = np.unique(np.concatenate([Part(**p).rows(store, settings.held_out) for p in settings.parts]))
        rows = rng.choice(rows, 64, replace=False)
        boards = max(store.render(rows, store.tighten(rows, rng.integers(0, 12, 64)), margin=margin, max_cells=16000),
                     key=lambda b: len(b.codes))
        strip = Strip(Layout(boards.heights, boards.width), torch.from_numpy(boards.codes))
        model = hexnet2.grow(model, strip, channels, blocks, pools, attention, margin=margin, seed=seed)
    run.mkdir(parents=True)
    (run/'config.json').write_text(json.dumps(asdict(settings), indent=1), encoding='utf-8')
    hexnet2.save_model(run/'teacher.pt', teacher)
    data = hexnet2.checkpoint(model)
    save_file(run/'state.pt', dict(step=0, begin=0, over=0., model=data, average=data, optimiser=None))
    return model


def main():
    p = argparse.ArgumentParser(description='Train a hexnet2 network from a packed replay store.')
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('init')
    q.add_argument('run'), q.add_argument('--source', required=True), q.add_argument('--store', required=True)
    q.add_argument('--channels', type=int, default=160), q.add_argument('--blocks', type=int, default=16)
    q.add_argument('--pools', default='', help='blocks to pool besides those of the source, comma-separated')
    q.add_argument('--attention', default='', help='blocks to follow with attention to the stones')
    q.add_argument('--margin', type=int, default=5, help='cells drawn around the stones')
    q.add_argument('--set', action='append', default=[], metavar='NAME=JSON', help='override a setting')
    q = sub.add_parser('train')
    q.add_argument('run'), q.add_argument('--cycles', type=int, default=1), q.add_argument('--steps', type=int)
    q.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.command == 'init':
        overrides = {k: json.loads(v) for k, v in (x.split('=', 1) for x in args.set)}
        pools, attention = ([int(i) for i in names.split(',') if i] for names in (args.pools, args.attention))
        model = initialise(args.run, args.source, Settings(args.store, **overrides), args.channels, args.blocks, pools, attention,
                           args.margin)
        print(json.dumps(dict(asdict(model.config), parameters=sum(p.numel() for p in model.parameters()))))
        return
    for _ in range(args.cycles):
        Learner(args.run, args.device).train(args.steps, stop=lambda: (Path(args.run)/'stop').exists())


if __name__ == '__main__':
    main()
