"""What teacher networks say of the positions of a store, kept for strip_learn.

Every teacher reads a position in the four orientations that evaluators choose from. The lesson is the mean of all these
judgements: the chance of winning, the probabilities of the 64 likeliest moves and that of all legal cells outside the
teachers' boards together. One orientation alone differs from its network's mean by 0.03 nats and by 0.02 in the chance of
winning, noise that a student would have to average out again in every step. A six-block network came closer to its teacher
in 2,500 steps with such lessons than in 6,500 with a new orientation at every step, and the steps take a quarter less time.

    python strip_lessons.py RUN [--positions N]

judges N more positions, drawn from the parts of RUN/config.json with a teacher weight in proportion to their shares, by
the networks RUN/teacher*.pt. It adds files of arrays to RUN/lessons: rows of the store, cell [n, 64, 2] (q, r), prob
[n, 64], far [n], value [n].
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import functools
import json
from pathlib import Path
import time

import numpy as np
import torch

import hexnet2
from hexstrip import CROP, LEGAL, Layout, Strip
import replay

VIEWS, KEPT = 4, 64


class Lessons:
    """The lessons of a run for the positions of its store."""

    def __init__(self, run, store):
        files = [np.load(file) for file in sorted((Path(run)/'lessons').glob('*.npz'))]
        join = lambda name, empty: np.concatenate([f[name] for f in files]) if files else empty
        rows = join('rows', np.zeros(0, np.int64))
        self.cell, self.prob = join('cell', np.zeros((0, KEPT, 2), np.int16)), join('prob', np.zeros((0, KEPT), np.float16))
        self.far, self.value = join('far', np.zeros(0, np.float32)), join('value', np.zeros(0, np.float32))
        self.at, self.symmetries = np.full(store.meta['count']['ply'], -1, np.int32), store.symmetries
        self.at[rows] = np.arange(len(rows))

    def has(self, rows):
        return self.at[rows] >= 0

    def attach(self, boards, rows):
        """Set boards.lesson: the cells [n, 64] of replay.Boards with their probabilities, 0 for those without a lesson or
        a place on the board, the probability of all legal cells outside it, the value."""
        at, t = self.at[rows[boards.index]], boards.targets
        cell, m = self.cell[at].astype(np.int64), self.symmetries[boards.symmetry][:, None]
        x = cell[..., 0]*m[..., 0]+cell[..., 1]*m[..., 2]-t['x'][:, None]
        y = cell[..., 0]*m[..., 1]+cell[..., 1]*m[..., 3]-t['y'][:, None]
        inside = (x >= 0) & (x < boards.width) & (y >= 0) & (y < boards.heights[:, None])
        place = np.where(inside, ((np.cumsum(boards.heights)-boards.heights)[:, None]+y)*boards.width+x, 0)
        drawn = inside & (boards.codes[place] & LEGAL > 0)
        prob = self.prob[at]*(at >= 0)[:, None].astype(np.float32)
        rest = (self.far[at]+(prob*~drawn).sum(1))*(t['far_cells'] > 0)
        prob = prob*drawn
        total = np.maximum(prob.sum(1)+rest, 1e-9)    # the moves that were not kept go without
        boards.lesson = tuple(np.ascontiguousarray(v) for v in (
            np.where(drawn, place, 0), (prob/total[:, None]).astype(np.float32), (rest/total).astype(np.float32), self.value[at]))


def mover(device):
    """numpy array -> tensor on `device`."""
    cuda = torch.device(device).type == 'cuda'

    def move(array):
        tensor = torch.from_numpy(np.ascontiguousarray(array))
        return tensor.pin_memory().to(device, non_blocking=True) if cuda else tensor
    return move


def orientations(store, rows):
    """[4, positions]: the symmetries evaluators may draw them with, repeated where there are fewer."""
    return np.sort(np.stack([store.tighten(rows, np.full(len(rows), k)) for k in range(12)]), 0)[::12//VIEWS]


def draw(store, rows, margin, near=False):
    """The Boards of ascending `rows` in every orientation."""
    return [store.render(rows, s, margin=margin, near=near, max_cells=160000, min_cells=60000) for s in orientations(store, rows)]


@torch.inference_mode()
def judge(teachers, views, device):
    """The arrays of a lesson file, but `rows`, for positions drawn by `draw`."""
    move, first = mover(device), views[0]
    strips = [Strip(Layout(b.heights, b.width, device), move(b.codes), move(b.targets['cells'].astype(np.float32))) for b in first]
    sums = [(0, 0, 0) for _ in first]
    for view in views:
        say = teach(teachers, view, device)
        sums = [tuple(a+x/len(views) for a, x in zip(total, say(strip, b))) for total, strip, b in zip(sums, strips, first)]
    n = sum(len(b.index) for b in first)
    out = dict(cell=np.zeros((n, KEPT, 2), np.int16), prob=np.empty((n, KEPT), np.float16), far=np.empty(n, np.float32), value=np.empty(n, np.float32))
    back = np.rint(np.linalg.inv(replay.symmetries().reshape(12, 2, 2))).astype(np.int64)
    for b, (inside, far, value) in zip(first, sums):
        size, begin = b.heights*b.width, (np.cumsum(b.heights)-b.heights)*b.width
        at = torch.arange(max(KEPT, size.max()), device=device)
        boards = torch.where(at < move(size)[:, None], inside[(move(begin)[:, None]+at).clamp_max(len(inside)-1)], 0)
        prob, cell = (v.cpu().numpy() for v in boards.topk(KEPT, 1))
        xy = np.stack((cell % b.width+b.targets['x'][:, None], cell//b.width+b.targets['y'][:, None]), 2)
        out['cell'][b.index], out['prob'][b.index] = xy @ back[b.symmetry], prob
        out['far'][b.index], out['value'][b.index] = far.cpu().numpy(), value.cpu().numpy()
    return out


@functools.lru_cache(None)
def turns():
    """[12, 12, 2, 2]: (x, y) of a cell under symmetry i times turns()[i, j] is its (x, y) under symmetry j."""
    m = replay.symmetries().reshape(12, 2, 2)
    return np.rint(np.linalg.inv(m)).astype(np.int64)[:, None] @ m


def teach(teachers, view, device):
    """The teachers' mean judgement of positions drawn as `view`, a list of Boards: a function (strip, boards) -> (its
    probabilities on the cells of the same positions drawn as `boards` in `strip` [N], its mass on legal cells outside them
    [samples], its value [samples]). The boards may have another symmetry and margin than the view."""
    from strip_learn import cell_softmax
    move, begin, cells, seen = mover(device), 0, [], []
    size = sum(len(b.index) for b in view)
    place = np.zeros((size, 6), np.int64)    # of a position in the view: symmetry, x, y, rows, stride, first cell
    outside, value = (torch.zeros(size, device=device) for _ in range(2))
    for b in view:
        t, index = b.targets, move(b.index)
        strip = Strip(Layout(b.heights, b.width, device), move(b.codes), move(t['cells'].astype(np.float32)))
        far_cells, views = move(t['far_cells']), []
        for teacher in teachers:
            out = teacher.heads(strip, policy_only=True)
            views.append((*cell_softmax(out['spatial'][:, 0], strip, out['far'][:, 0], far_cells), out['value'][:, 0].float().sigmoid()))
        inside, far, value[index] = (sum(v)/len(views) for v in zip(*views))
        cells.append(inside), seen.append(strip.codes & CROP > 0)
        outside[index] = far/far_cells.clamp_min(1)
        place[b.index] = np.stack((b.symmetry, t['x'], t['y'], b.heights, np.full(len(t), b.width), begin+(np.cumsum(b.heights)-b.heights)*b.width), 1)
        begin += len(b.codes)
    cells, seen = torch.cat(cells), torch.cat(seen)

    def say(strip, boards):
        layout, t, at, index = strip.layout, boards.targets, place[boards.index], move(boards.index)
        turn = turns()[boards.symmetry, at[:, 0]]
        corner = (np.stack((t['x'], t['y']), 1)[:, None] @ turn)[:, 0]-at[:, 1:3]    # the board's first cell in the view
        p = torch.arange(len(strip), device=device)
        x, y, xx, xy, yx, yy, height, stride, first = move(
            np.concatenate((corner, turn.reshape(-1, 4), at[:, 3:]), 1).astype(np.int32))[layout.sample].unbind(1)
        column, row = p % layout.width, layout.rows[p//layout.width, 3]
        x, y = x+column*xx+row*yx, y+column*xy+row*yy
        drawn = (x >= 0) & (x < stride) & (y >= 0) & (y < height)
        cell = torch.where(drawn, first+y*stride+x, 0)
        inside = torch.where(drawn & seen[cell], cells[cell], outside[index][layout.sample])
        inside = torch.where((strip.codes & LEGAL).ne(0), inside, 0)
        return inside, (1-layout.total(inside)).clamp_min(0), value[index]
    return say


def main():
    from strip_learn import Part, Settings
    p = argparse.ArgumentParser(description='Judge positions of a run\'s store by its teachers.')
    p.add_argument('run', type=Path), p.add_argument('--positions', type=int, default=700000), p.add_argument('--device', default='cuda')
    args = p.parse_args()
    s = Settings(**json.loads((args.run/'config.json').read_text()))
    store, kernels = replay.Store(s.store), 'fused' if args.device == 'cuda' else 'reference'
    teachers = [hexnet2.from_checkpoint(torch.load(file, map_location='cpu', weights_only=True), args.device, kernels).requires_grad_(False).eval()
                for file in sorted(args.run.glob('teacher*.pt'))]
    lessons, rng, rows = Lessons(args.run, store), np.random.default_rng(time.time_ns()), []
    parts = [part for part in (Part(**p) for p in s.parts) if part.teacher]
    for part in parts:
        new = np.concatenate([part.rows(store, s.held_out, held) for held in (False, True)])
        rows.append(rng.permutation(new[~lessons.has(new)])[:round(args.positions*part.share/sum(q.share for q in parts))])
    rows = rng.permutation(np.unique(np.concatenate(rows)))
    (args.run/'lessons').mkdir(exist_ok=True)
    began, kept = time.time(), []

    def write():
        np.savez(args.run/'lessons'/f'{time.time_ns()}.npz', **{k: np.concatenate([a[k] for a in kept]) for k in kept[0]})
        kept.clear()
    chunks, ahead = [np.sort(c) for c in np.array_split(rows, max(1, len(rows)//2048))], 8
    with ThreadPoolExecutor(6) as pool:
        drawing = lambda chunk: pool.submit(draw, store, chunk, teachers[0].config.margin, teachers[0].config.near)
        drawn = [drawing(chunk) for chunk in chunks[:ahead]]
        for i, chunk in enumerate(chunks):
            drawn += [drawing(c) for c in chunks[i+ahead:i+ahead+1]]
            kept.append(dict(rows=chunk, **judge(teachers, drawn[i].result(), args.device)))
            drawn[i] = None
            if len(kept) == 24:
                write()
                print(f'{i+1} of {len(chunks)} parts, {round(time.time()-began)} s', flush=True)
    if kept:
        write()
    print(json.dumps(dict(positions=len(rows), seconds=round(time.time()-began))))


if __name__ == '__main__':
    main()
