"""Packed replay store of hexnet2 training: games of dense shards in a few flat arrays, rendered by src/replay.cpp.

A store is a folder with meta.json and one raw little-endian file per array of ARRAYS. Unlike the learner's window over
shards it keeps every search policy as its few largest entries with their cells, so a batch needs no legal lists, no
shard files and no worker processes: 512 positions with all their targets render in a few milliseconds.

Targets per position (Target, filled in by hxr_render):
  policy    the position's own search policy, corrected when a proof refutes or decides it (add_shard); never mixed
            with the partner stone's
  partner   for the first stone of a turn, the policy or placement of the second
  reply     the policies or placements of the opponent's next turn, half of the mass each
  value     the result, or the proven result; three temporal averages of the search values from this ply on
  when      the placement that fills each empty cell, from which every occupancy horizon follows; the winning six
"""
import argparse
import ctypes as C
from dataclasses import dataclass
import functools
import json
import os
from pathlib import Path
import time

import numpy as np

SCHEMA = 'hexo-replay-v1'
ARRAYS = dict(    # name: (dtype, trailing shape, what one element belongs to)
    start=('<i8', (), 'game'), winner=('i1', (), 'game'), key=('<u8', (), 'game'), source=('<i2', (), 'game'),
    moves=('<i2', (2,), 'ply'), root=('<f4', (), 'ply'), flags=('u1', (), 'ply'), sims=('<i2', (), 'ply'),
    surprise=('<f4', (), 'ply'), trust=('<f4', (), 'ply'), offset=('<i8', (), 'ply'),
    cell=('<i2', (2,), 'entry'), prob=('<f4', (), 'entry'))
FENCES = ('start', 'offset')    # one element more than their owners
ROW, FULL, WON, LOST, QUICK = 1, 2, 4, 8, 16    # ply flags: trainable, full search, proven result for the side to move, a
                                                # policy of a quick search
HEADS = ('policy', 'partner', 'reply')
HORIZONS = (1., 12., 36.)    # mean look-ahead of the temporal value averages in placements; 1 is the position's own search
REQUEST = np.dtype([('ply', '<i8'), ('game', '<i4'), ('symmetry', '<i4')])
SIZE = np.dtype([('height', '<i4'), ('width', '<i4'), ('entries', '<i4', 3)])
TARGET = np.dtype([('far', '<f4', 3), ('weight', '<f4', 3), ('value', '<f4', 4), ('value_weight', '<f4', 4), ('known', '<f4', 3),
                   ('far_cells', '<i4'), ('remaining', '<i4'), ('cells', '<i4'), ('x', '<i4'), ('y', '<i4')])


class _Store(C.Structure):
    _fields_ = [(k, C.c_void_p) for k in ('start', 'winner', 'moves', 'root', 'flags', 'offset', 'cell', 'prob')]


@functools.lru_cache(None)
def native():
    from hexo import library
    lib = C.CDLL(str(library.with_name(library.name.replace('hexo', 'hexo_replay'))))
    lib.hxr_sparse.restype = C.c_int64
    lib.hxr_sparse.argtypes = [C.c_void_p]*4+[C.c_int, C.c_void_p, C.c_void_p, C.c_float, C.c_int, C.c_int64]+[C.c_void_p]*3
    lib.hxr_tighten.restype, lib.hxr_tighten.argtypes = None, [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p]
    lib.hxr_measure.restype, lib.hxr_measure.argtypes = None, [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_void_p]
    lib.hxr_render.restype, lib.hxr_render.argtypes = None, [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_int]+[C.c_void_p]*9
    lib.hxr_settled.restype, lib.hxr_settled.argtypes = None, [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_void_p]
    if lib.hxr_request_bytes() != REQUEST.itemsize or lib.hxr_target_bytes() != TARGET.itemsize:
        raise RuntimeError('hexo_replay was built from another version of src/replay.cpp')
    return lib


def symmetries():
    import hexcrop
    return hexcrop.SYMMETRIES.astype(np.int32).reshape(12, 4).copy()    # rows (m00, m01, m10, m11) of (q, r) @ m


class Writer:
    """Appends games to a store folder, new or existing. They become visible to new readers when close() replaces
    meta.json; what a writer that never closed left behind is cut off by the next one."""

    def __init__(self, folder, threshold=1e-4, limit=128):
        self.folder, self.threshold, self.limit = Path(folder), threshold, limit
        self.count, self.sources, self.log = dict(game=0, ply=0, entry=0), [], dict(shards=0, rows=0, policies=0, mismatched=0)
        self.shards = {}    # names of the shards of every source that import_run brought
        existing = (self.folder/'meta.json').exists()
        if existing:
            meta = json.loads((self.folder/'meta.json').read_text(encoding='utf-8'))
            self.count, self.sources, self.log, self.shards = meta['count'], meta['sources'], meta['built'], meta.get('shards', {})
        self.folder.mkdir(parents=True, exist_ok=True)
        self.files = {k: open(self.folder/f'{k}.bin', 'r+b' if existing else 'wb') for k in ARRAYS}
        if existing:
            for name, (kind, shape, owner) in ARRAYS.items():
                size = (self.count[owner]+(name in FENCES))*np.dtype(kind).itemsize*int(np.prod(shape))
                if self.files[name].seek(0, os.SEEK_END) != size:
                    self.files[name].truncate(size)
                self.files[name].seek(size)
        else:
            self._write('start', [0]), self._write('offset', [0])

    def _write(self, name, values):
        kind, shape, _ = ARRAYS[name]
        values = np.asarray(values)
        out = values.astype(kind)
        if out.dtype.kind == 'i' and not np.array_equal(out, values):
            raise ValueError(f'{name} does not fit in {kind}')
        out.reshape(-1, *shape).tofile(self.files[name])

    def add(self, source, *, start, winner, key, moves, root, flags, sims, surprise, trust, offset, cell, prob):
        """Games with plies start[g]..start[g+1] and policy entries offset[p]..offset[p+1], all counted from 0."""
        if source not in self.sources:
            self.sources.append(source)
        self._write('source', np.full(len(winner), self.sources.index(source)))
        self._write('start', start[1:]+self.count['ply']), self._write('offset', offset[1:]+self.count['entry'])
        for name, values in dict(winner=winner, key=key, moves=moves, root=root, flags=flags, sims=sims, surprise=surprise,
                                 trust=trust, cell=cell, prob=prob).items():
            self._write(name, values)
        self.count['game'] += len(winner)
        self.count['ply'] += len(moves)
        self.count['entry'] += len(prob)

    def close(self):
        for file in self.files.values():
            file.close()
        meta = dict(schema=SCHEMA, count=self.count, sources=self.sources, threshold=self.threshold, limit=self.limit,
                    built=self.log, created=time.time(), shards=self.shards)
        pending = self.folder/'meta.json.tmp'
        pending.write_text(json.dumps(meta, indent=1), encoding='utf-8')
        os.replace(pending, self.folder/'meta.json')


def add_shard(writer, source, index, probabilities, bad=()):
    """Append a shard: `index` as from dense_data.shard_index, `probabilities` its flat policies or None, `bad` rows whose
    saved search must not be used (they lose their policy, value and row flag).

    A policy is changed in two cases. A proven win with a certificate gives half its mass to the certificate's
    placements. A first stone whose partner position was proven lost loses the mass of the stone that was played, and
    `trust` keeps the share that survives."""
    game, ply, proven = index['game'], index['ply'].astype(np.int64), index['proven'].astype(int)
    start, moves = index['start'].astype(np.int64), index['moves']
    at = start[game]+ply    # the ply of every row
    order = np.argsort(at, kind='stable')
    fixed = np.where(proven != 0, proven, index['known_result'])
    side = index['side'][game]
    trained = (side < 0) | ((ply+1)//2 % 2 == side)
    good = np.ones(len(game), bool)
    good[np.asarray(bad, np.int64)] = False
    flags, root = np.zeros(len(moves), np.uint8), index['roots'].astype(np.float32)
    flags[at] = (trained & good & (ply > 0))*ROW+(fixed > 0)*WON+(fixed < 0)*LOST
    flags[index['searched'].astype(bool)] |= FULL
    root[at[~good]] = np.nan
    trust, surprise = np.ones(len(moves), np.float32), np.full(len(moves), np.nan, np.float32)
    surprise[at] = index.get('surprise', np.nan)    # older index files lack it
    sims = np.zeros(len(moves), np.int64)
    for i, search in index.get('search', {}).items():
        sims[at[i]] = min(int(search.get('requested_sims') or 0), 32767)
    sizes = np.diff(index['offsets'])*good
    rows = [int(i) for i in order if sizes[i] > 0 and trained[i] and ply[i] > 0] if probabilities is not None else []
    entries = sparse(moves, start, game[rows], ply[rows], index['offsets'], probabilities, rows, writer.threshold, writer.limit) if rows else {}
    writer.log['mismatched'] += sum(v is None for v in entries.values())
    for i in order[(proven[order] > 0) & trained[order] & good[order]]:
        action = index['proof_action'].get(int(i))
        if action:
            action = np.asarray(action, np.int64).reshape(-1, 2)
            entries[int(i)] = merge(entries.get(int(i)), action, np.full(len(action), 1/len(action)))
    following = index['following']
    refuted = (index['remaining'] == 2) & (following >= 0) & (fixed >= 0)
    refuted[refuted] &= (proven[following[refuted]] < 0) & (index['remaining'][following[refuted]] == 1)
    for i in np.flatnonzero(refuted):
        if entries.get(int(i)) is not None:
            cells, p = entries[int(i)]
            keep = (cells != moves[at[i]]).any(1)
            left = float(p[keep].sum())
            entries[int(i)] = (cells[keep], p[keep]/left) if left > 1e-3 else None
            trust[at[i]] = 1. if fixed[i] > 0 else left
    kept = [(at[i], *entries[int(i)]) for i in order if entries.get(int(i)) is not None]
    size = np.zeros(len(moves), np.int64)
    size[[p for p, _, _ in kept]] = [len(p) for _, _, p in kept]
    writer.add(source, start=start, winner=index['winner'], key=index['holdout'], moves=moves, root=root, flags=flags, sims=sims,
               surprise=surprise, trust=trust, offset=np.concatenate(([0], size.cumsum())),
               cell=np.concatenate([c for _, c, _ in kept]) if kept else np.zeros((0, 2)),
               prob=np.concatenate([p for _, _, p in kept]) if kept else np.zeros(0))
    writer.log['shards'] += 1
    writer.log['rows'] += int((flags & ROW > 0).sum())
    writer.log['policies'] += len(kept)


def merge(policy, cells, prob, share=.5):
    """(cells, probabilities) with `share` of the mass on `cells`; all of it without a policy."""
    if policy is None:
        return cells, prob
    total = {}
    for cell, p in [*zip(policy[0].tolist(), policy[1]*(1-share)), *zip(cells.tolist(), prob*share)]:
        total[tuple(cell)] = total.get(tuple(cell), 0.)+float(p)
    return np.array(list(total), np.int64), np.array(list(total.values()))


def sparse(moves, start, game, ply, offsets, probabilities, rows, threshold, limit):
    """{row: (cells [k, 2], probabilities [k]) or None when its policy does not match the legal list}."""
    moves, start = np.ascontiguousarray(moves, np.int16), np.ascontiguousarray(start, np.int64)
    game, ply = np.ascontiguousarray(game, np.int32), np.ascontiguousarray(ply, np.int32)
    flat = np.concatenate([probabilities[offsets[i]:offsets[i+1]] for i in rows]).astype(np.float32)
    part = np.concatenate(([0], np.cumsum([offsets[i+1]-offsets[i] for i in rows]))).astype(np.int64)
    capacity = limit*len(rows)
    kept, cells, out = np.empty(len(rows), np.int32), np.empty((capacity, 2), np.int16), np.empty(capacity, np.float32)
    total = native().hxr_sparse(start.ctypes.data, moves.ctypes.data, game.ctypes.data, ply.ctypes.data, len(rows), part.ctypes.data,
                                flat.ctypes.data, threshold, limit, capacity, kept.ctypes.data, cells.ctypes.data, out.ctypes.data)
    assert total == kept.clip(0).sum()
    ends = kept.clip(0).cumsum()
    return {i: (cells[e-k:e].astype(np.int64), out[e-k:e]) if k > 0 else None for i, k, e in zip(rows, kept.tolist(), ends.tolist())}


def load_index(path):
    """A shard index file as dense_data.shard_index returns it, without looking at the shard."""
    from dense_data import _unpack
    with np.load(path) as data:
        return {k: _unpack(k, data[k]) for k in data.files if k not in ('stamp', 'files')}


def import_run(writer, source, run, names=None, policies=None, report=lambda text: None):
    """Append the shards of a dense run directory that the store does not have yet, in name order: all of <run>/shards, or
    `names`. Shard files are read when `policies` is None; otherwise only the index cache and the first policy file found
    under <run>/cache/policies/<v>, v in `policies` (shards without one keep their games). <run>/quarantine names rows not
    to use."""
    from dense_data import index_dir, load_policies, shard_dirs, shard_index
    run, known = Path(run), writer.shards.setdefault(source, [])
    for k, name in enumerate(sorted(set(names or (p.name for p in shard_dirs(run)))-set(known))):
        if policies is None:
            index = shard_index(run/'shards'/name, index_dir(run))
            _, probabilities = load_policies(run/'shards'/name, len(index['game']))
        else:
            index = load_index(index_dir(run)/f'{name}.npz')
            file = next((f for v in policies if (f := run/'cache'/'policies'/v/f'{name}.f32').exists()), None)
            probabilities = None if file is None else np.fromfile(file, np.float32)
            if probabilities is not None and len(probabilities) != index['offsets'][-1]:
                raise ValueError(f'{file} does not match its shard index')
        file = run/'quarantine'/f'{name}.json'
        add_shard(writer, source, index, probabilities, json.loads(file.read_text())['rows'] if file.exists() else ())
        known.append(name)
        if k % 200 == 199:
            report(f'{source}: {k+1} shards, {writer.count}')


def import_six(writer, source, files):
    """Append games of Six's own self-play tool: JSON lines of moves, winner ('X' placed first, 'O' or null) and rows
    {at, value, policy [[q, r, p], ...], kl} for the fully searched placements, values for the side to move. A changed tool
    also writes `quick`, the rows of the other searches, and `proven`, [at, 1 or -1] where its solver knew the result.
    Positions that branch off a game carry the `key` of that game, so that both are held out or neither is."""
    from dense_data import holdout_key
    for file in files:
        games = [g for line in Path(file).read_text(encoding='utf-8').splitlines() if line.endswith('}') and (g := json.loads(line))['radius'] == 8]
        if not games:
            continue
        start = np.cumsum([0]+[len(g['moves']) for g in games])
        plies = int(start[-1])
        root, surprise, flags = (np.full(plies, v, d) for v, d in ((np.nan, np.float32), (np.nan, np.float32), (0, np.uint8)))
        entries = [[] for _ in range(plies)]
        for g, first in zip(games, start.tolist()):
            flags[first+max(1, g['opening']):first+len(g['moves'])] = ROW
            for name, kind in (('rows', FULL), ('quick', QUICK)):
                for row in g.get(name, ()):
                    at = first+row['at']
                    root[at], surprise[at], entries[at] = row['value'], row.get('kl', np.nan), row['policy']
                    flags[at] |= kind
            for at, result in g.get('proven', ()):
                root[first+at] = result
                flags[first+at] |= WON if result > 0 else LOST
        flat = np.array([e for row in entries for e in row], np.float64).reshape(-1, 3)
        size = np.array([len(row) for row in entries])
        total = np.add.reduceat(flat[:, 2], (size.cumsum()-size)[size > 0]) if len(flat) else np.zeros(0)
        writer.add(source, start=start, winner=[{'X': 0, 'O': 1}.get(g['winner'], -1) for g in games],
                   key=np.array([g['key'] if 'key' in g else holdout_key(dict(moves=g['moves'])) for g in games], np.uint64), moves=[m for g in games for m in g['moves']],
                   root=root, flags=flags, sims=np.select([flags & FULL > 0, flags & QUICK > 0], [200, 32]), surprise=surprise, trust=np.ones(plies, np.float32),
                   offset=np.concatenate(([0], size.cumsum())), cell=flat[:, :2], prob=flat[:, 2]/np.repeat(total, size[size > 0]))
        writer.log['shards'] += 1
        writer.log['rows'] += int((flags & ROW > 0).sum())
        writer.log['policies'] += int((size > 0).sum())


class Store:
    """Read access to a store folder; arrays are memory-mapped attributes named as in ARRAYS."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder/'meta.json').read_text(encoding='utf-8'))
        if self.meta['schema'] != SCHEMA:
            raise ValueError(f'{folder} is not a {SCHEMA} store')
        for name, (kind, shape, owner) in ARRAYS.items():
            n = self.meta['count'][owner]+(name in FENCES)    # a writer may have appended more since
            array = np.memmap(self.folder/f'{name}.bin', kind, 'r', shape=(n, *shape)) if n else np.zeros((0, *shape), kind)
            setattr(self, name, array)
        self.pointers = _Store(*(getattr(self, k).ctypes.data for k, _ in _Store._fields_))
        self.symmetries = symmetries()

    def games(self, ply):
        return np.searchsorted(self.start, ply, side='right').astype(np.int32)-1

    def rows(self, source=None, *, policy=None, validation=None, fraction=.02, widest=96):
        """Trainable plies, ascending: of one source, with (True) or without (False) a policy or with one of a quick search
        ('quick'), and in or outside the share `fraction` of games held out by their key. Positions whose stones span more
        than `widest` cells are left out."""
        keep = (self.flags & ROW) > 0
        if policy is not None:
            has, quick = np.diff(self.offset) > 0, (self.flags & QUICK) > 0
            keep &= has & quick if policy == 'quick' else has & ~quick if policy else ~has
        game = np.ones(len(self.winner), bool)
        if source is not None:
            game &= self.source == self.meta['sources'].index(source)
        if validation is not None:
            game &= (self.key < np.uint64(int(fraction*2**64))) == validation
        keep &= np.repeat(game, np.diff(self.start))
        return np.flatnonzero(keep & (self.span <= widest))

    @functools.cached_property
    def span(self):
        """[plies] the largest extent of the stones over q, r and q+r before each ply; meaningless at ply 0 of a game."""
        game = np.repeat(np.arange(len(self.winner), dtype=np.int64), np.diff(self.start))*2**17    # separates the games
        out, (q, r) = np.zeros(len(game), np.int32), np.asarray(self.moves, np.int64).T
        for v in (q, r, q+r):
            extent = np.maximum.accumulate(game+v)+np.maximum.accumulate(game-v)-2*game+1
            np.maximum(out[1:], extent[:-1], out=out[1:], casting='same_kind')
        return out

    def _requests(self, ply, symmetry):
        requests = np.empty(len(ply), REQUEST)
        requests['ply'], requests['game'], requests['symmetry'] = ply, self.games(ply), symmetry
        return requests

    def settled(self, ply, nodes=64):
        """[plies] 1 where the threat solver sees at once that the side to move wins by force before that ply, -1 where it loses,
        else 0. `nodes` is the budget of a search that has as many `threat_nodes` (Tree::allowance in gumbel.cpp)."""
        ply, out = np.ascontiguousarray(ply, np.int64), np.empty(len(ply), np.int8)
        game, budget = self.games(ply), np.array([2*nodes, nodes, nodes], np.uint32)
        native().hxr_settled(C.addressof(self.pointers), ply.ctypes.data, game.ctypes.data, len(ply), budget.ctypes.data, out.ctypes.data)
        return out

    def tighten(self, ply, symmetry):
        """For the position before every ply one of the symmetries evaluators may draw it with, those that make the longer side
        of its box shortest: usually four of the twelve. Numbers 0-11 in `symmetry` choose which."""
        requests = self._requests(ply, symmetry)
        native().hxr_tighten(C.addressof(self.pointers), requests.ctypes.data, len(ply), self.symmetries.ctypes.data)
        return requests['symmetry']

    def render(self, ply, symmetry, *, margin=5, near=False, max_cells=120000, min_cells=12000, step=4, horizons=HORIZONS):
        """The positions before placements `ply` as Boards of equal width each: the padding column included, a multiple of
        `step`. They show the box of the stones and `margin` cells around it, with `near` only the cells within `margin` steps of
        a stone. A width with fewer than `min_cells` cells joins the next one, and more than `max_cells` split."""
        lib, n = native(), len(ply)
        requests, sizes = self._requests(ply, symmetry), np.empty(n, SIZE)
        store, table = C.addressof(self.pointers), self.symmetries.ctypes.data
        lib.hxr_measure(store, requests.ctypes.data, n, table, margin, sizes.ctypes.data)
        stride = -(-(sizes['width']+1)//step)*step
        widths = np.unique(stride)
        for narrow, wide in zip(widths, widths[1:]):
            if ((sizes['height']+1)*(stride == narrow)).sum()*narrow < min_cells:
                stride[stride == narrow] = wide
        order = np.argsort(stride, kind='stable')
        requests, sizes, stride = requests[order], sizes[order], stride[order].astype(np.int32)
        cells = (sizes['height']+1).astype(np.int64)*stride
        first = np.concatenate(([0], cells.cumsum()))
        entry = np.concatenate(([0], sizes['entries'].reshape(-1).cumsum())).astype(np.int64)
        codes, when = np.empty(first[-1], np.uint8), np.empty(first[-1], np.uint8)
        entry_cell, entry_prob, targets = np.empty(entry[-1], np.int64), np.empty(entry[-1], np.float32), np.empty(n, TARGET)
        decay = np.array([1-1/h for h in horizons], np.float32)
        lib.hxr_render(store, requests.ctypes.data, n, table, margin, near, first.ctypes.data, stride.ctypes.data, entry.ctypes.data,
                       decay.ctypes.data, codes.ctypes.data, when.ctypes.data, entry_cell.ctypes.data, entry_prob.ctypes.data,
                       targets.ctypes.data)
        out, a = [], 0
        while a < n:
            b = a+1
            while b < n and stride[b] == stride[a] and first[b+1]-first[a] <= max_cells:
                b += 1
            e = slice(entry[3*a], entry[3*b])
            out.append(Boards(order[a:b], sizes['height'][a:b]+1, int(stride[a]), codes[first[a]:first[b]], when[first[a]:first[b]],
                              entry_cell[e]-first[a], entry_prob[e], np.repeat(np.arange(3*(b-a)), sizes['entries'][a:b].reshape(-1)),
                              targets[a:b], requests['symmetry'][a:b]))
            a = b
        return out


@dataclass
class Boards:
    """Rendered positions of one strip (hexstrip.Layout(heights, width))."""
    index: np.ndarray         # [samples] positions in the request
    heights: np.ndarray       # [samples] rows, padding row included
    width: int
    codes: np.ndarray         # uint8 [N] hexstrip cell codes; bit 128 marks the winning six
    when: np.ndarray          # uint8 [N] placements until the cell is filled, 0 never
    entry_cell: np.ndarray    # int64 [entries] cell of each policy entry
    entry_prob: np.ndarray    # float32 [entries]
    entry_head: np.ndarray    # int64 [entries] sample*3 + index into HEADS
    targets: np.ndarray       # TARGET [samples]
    symmetry: np.ndarray      # [samples] that each is drawn with


def main():
    p = argparse.ArgumentParser(description='Pack games into a replay store, a new one or more of an existing one.')
    p.add_argument('store')
    p.add_argument('part', nargs='+', help='name=RUN: every shard of a dense run that the store does not have yet; '
                                           'name=RUN@LIST: only those named in file LIST; name=FOLDER/games*.jsonl: games of '
                                           'Six\'s self-play tool')
    p.add_argument('--cached', metavar='VARIANTS', help='read the index and these policy caches (grown,post,...) of runs whose '
                                                        'shards are not readable')
    args = p.parse_args()
    writer, t = Writer(args.store), time.time()
    for part in args.part:
        name, origin = part.split('=', 1)
        if origin.endswith('.jsonl'):
            import_six(writer, name, sorted(Path(origin).parent.glob(Path(origin).name)))
            continue
        run, _, names = origin.partition('@')
        import_run(writer, name, run, Path(names).read_text().split() if names else None,
                   args.cached.split(',') if args.cached else None, lambda text: print(f'{time.time()-t:.0f}s {text}', flush=True))
    writer.close()
    print(json.dumps(dict(writer.count, **writer.log, seconds=round(time.time()-t))))


if __name__ == '__main__':
    main()
