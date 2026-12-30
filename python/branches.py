"""Positions beside the games of a run, which its actors searched by themselves (dense_selfplay.Branches).

A game shows where strong play leads. Its searches ask the network mostly about other positions: after mistakes, and in
lines that they drop again. No game goes there, so a network that learns from games alone judges them worst, above all
where one side already wins by force.

The actors write those of a shard to RUN/branches/<shard>.npz. gather() appends the ones whose games a replay store has to
the folder `branches` of that store, and Branches gives them to the learner like the store's own positions: each is that of a
game before placement `ply` with the stones of its own `way` after it. It has a search value and mostly a policy, but no
result and no next moves.
"""
import json
import os
from pathlib import Path

import numpy as np

import replay

FOLDER = 'branches'
# One value a row, one more than rows for the offsets, or one an entry.
ARRAYS = dict(ply=('<i8', (), 'row'), way=('<i8', (), 'fence'), stone=('<i2', (2,), 'stone'), sims=('<i2', (), 'row'),
              value=('<f4', (), 'row'), proven=('i1', (), 'row'), span=('<i2', (), 'row'), offset=('<i8', (), 'fence'),
              cell=('<i2', (2,), 'entry'), prob=('<f4', (), 'entry'))


def write(path, items):
    """Save the branches of a shard: (game, ply, way, sims, value, proven, cells, probabilities) each. `game` numbers the
    shard's games. The value and `proven`, 1 for a win and -1 for a loss, are those of the side to move."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True)
    column = lambda k, kind: np.array([item[k] for item in items], kind)
    joined = lambda k, shape: np.concatenate([np.zeros(shape), *(np.reshape(item[k], (-1, *shape[1:])) for item in items)])
    np.savez_compressed(path, game=column(0, '<i4'), ply=column(1, '<i4'), way=np.cumsum([0]+[len(item[2]) for item in items]),
                        stone=joined(2, (0, 2)).astype('<i2'), sims=column(3, '<i2'), value=column(4, '<f4'),
                        proven=column(5, 'i1'), offset=np.cumsum([0]+[len(item[7]) for item in items]),
                        cell=joined(6, (0, 2)).astype('<i2'), prob=joined(7, (0,)).astype('<f4'))


def extent(stones):
    """The largest extent of the stones over q, r and q+r, as Store.span has it."""
    return 1+max(np.ptp(v) for v in (*stones.T, stones.sum(1)))


def gather(store, run, skip=False):
    """Append the branches of the shards that `store` has of `run` and has not looked at before, or have it `skip` them for
    good; returns how many positions with a policy the store's folder then holds."""
    from dense_data import index_dir
    folder, run = Path(store.folder)/FOLDER, Path(run)
    names, sources = store.meta['shards'].get('games', []), store.meta['sources']
    meta = folder/'meta.json'
    count = json.loads(meta.read_text()) if meta.exists() else None
    mine = np.flatnonzero(np.asarray(store.source) == sources.index('games')) if 'games' in sources else np.zeros(0, int)

    def games(name):
        with np.load(index_dir(run)/f'{name}.npz') as index:
            return len(index['winner'])
    if count is None:    # older shards have none, and their games may be missing in the store
        first = len(names) if skip else next((k for k, name in enumerate(names) if (run/FOLDER/f'{name}.npz').exists()), len(names))
        if first == len(names) and not skip:
            return 0
        folder.mkdir(exist_ok=True)
        count = dict(shard=first, game=len(mine)-sum(map(games, names[first:])), row=0, stone=0, entry=0, policies=0)
    files = {}
    for name, (kind, shape, owner) in ARRAYS.items():
        file = files[name] = open(folder/f'{name}.bin', 'r+b' if (folder/f'{name}.bin').exists() else 'w+b')
        size = (count['row']+1 if owner == 'fence' else count[owner])*np.dtype(kind).itemsize*int(np.prod(shape))
        if owner == 'fence' and not count['row']:
            file.write(bytes(8))
        if file.seek(0, os.SEEK_END) != size:    # what a run that was cut off left behind
            file.truncate(size)
            file.seek(size)
    for name in names[count['shard']:]:
        size = games(name)
        if (run/FOLDER/f'{name}.npz').exists():
            with np.load(run/FOLDER/f'{name}.npz') as data:
                new = {k: data[k] for k in data.files}
            owner = mine[count['game']+new['game']]
            start = np.asarray(store.start)[owner]
            new['ply'] = start+new['ply']
            new['span'] = [extent(np.concatenate((store.moves[a:b], new['stone'][c:d]))) for a, b, c, d in
                           zip(start, new['ply'], new['way'], new['way'][1:])]
            new['way'], new['offset'] = new['way'][1:]+count['stone'], new['offset'][1:]+count['entry']
            for k, (kind, _, _) in ARRAYS.items():
                files[k].write(np.ascontiguousarray(new[k], kind).tobytes())
            count['policies'] += int((np.diff(new['offset'], prepend=count['entry']) > 0).sum())
            count['row'] += len(owner)
            count['stone'] += len(new['stone'])
            count['entry'] += len(new['prob'])
        count['shard'] += 1
        count['game'] += size
    for file in files.values():
        file.close()
    pending = folder/'meta.json.tmp'
    pending.write_text(json.dumps(count))
    os.replace(pending, meta)
    return count['policies']


class Branches:
    """Read access to those that gather() appended to `store`. Rows count from 0 in the order they came."""

    def __init__(self, store):
        self.store, folder = store, Path(store.folder)/FOLDER
        meta = folder/'meta.json'
        count = json.loads(meta.read_text()) if meta.exists() else dict(row=0, stone=0, entry=0)
        for name, (kind, shape, owner) in ARRAYS.items():
            size = count['row']+1 if owner == 'fence' else count[owner]
            setattr(self, name, np.memmap(folder/f'{name}.bin', kind, 'r', shape=(size, *shape)) if size and count['row']
                    else np.zeros((size, *shape), kind))

    def rows(self, held_out, validation=False, searched=None, widest=96):
        """Those of the games in or outside the held-out share, with (True), without (False) or whatever policy."""
        s, keep = self.store, np.asarray(self.span) <= widest
        if searched is not None:
            keep &= (np.diff(self.offset) > 0) == bool(searched)
        keep &= (s.key[s.games(self.ply)] < np.uint64(int(held_out*2**64))) == validation if len(keep) else keep
        return np.flatnonzero(keep)

    def positions(self, rows):
        """(store, plies): a replay.Store in memory that has the game before every row, its way and one more placement, at
        whose ply all that is known of the position stands."""
        s, rows = self.store, np.asarray(rows)
        ply = np.asarray(self.ply[rows])
        first = np.asarray(s.start)[s.games(ply)]
        games = [np.concatenate((s.moves[a:b], self.stone[c:d])) for a, b, c, d in
                 zip(first.tolist(), ply.tolist(), self.way[rows].tolist(), self.way[rows+1].tolist())]
        out = replay.Store.__new__(replay.Store)
        out.start = np.concatenate(([0], np.cumsum([len(g)+1 for g in games]))).astype('<i8')
        n, at = int(out.start[-1]), out.start[1:]-1
        out.moves = np.concatenate([part for g in games for part in (g, g[-1:])]).astype('<i2')
        out.winner, out.flags, out.root = np.full(len(rows), -1, 'i1'), np.zeros(n, 'u1'), np.full(n, np.nan, '<f4')
        proven = self.proven[rows]
        out.root[at], out.flags[at] = self.value[rows], replay.ROW+(proven > 0)*replay.WON+(proven < 0)*replay.LOST
        size = np.zeros(n, np.int64)
        size[at] = self.offset[rows+1]-self.offset[rows]
        out.offset = np.concatenate(([0], np.cumsum(size))).astype('<i8')
        entry = np.concatenate([np.zeros(0, np.int64), *(np.arange(a, b) for a, b in
                                                         zip(self.offset[rows].tolist(), self.offset[rows+1].tolist()))])
        out.cell, out.prob = np.ascontiguousarray(self.cell[entry], '<i2'), np.ascontiguousarray(self.prob[entry], '<f4')
        out.pointers = replay._Store(*(getattr(out, k).ctypes.data for k, _ in replay._Store._fields_))
        out.symmetries = s.symmetries
        return out, at
