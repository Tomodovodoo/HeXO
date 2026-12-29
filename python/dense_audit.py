"""Find self-play rows whose saved network prediction belongs to another position, and keep them out of training.

A shard's file hashes cannot show a prediction that was attached to the wrong row before the shard was written. This
recomputes the root prediction of saved rows with the exact checkpoint that played them (the file whose sha256 is the
episode's actor). A row is mismatched when its saved value differs by more than `max_error`, or when the saved
KL(search policy || network prior) differs from the recomputed one by more than `max_error` nats.

    python python/dense_audit.py --run RUN --shards 200 --sample .05       # estimate the rate, write nothing
    python python/dense_audit.py --run RUN --shards 2000 --write           # check every row and quarantine

Shards are never changed. --write publishes <run>/quarantine/<shard>.json, which dense_data.ReplayWindow reads when it
loads the shard: a listed row is not drawn, its root value counts as unknown in the other targets of its game, and its
policy is not the previous row's reply target. Restart the learner to apply new files; delete a file to undo it.
Only roots were saved, so wrong predictions deeper in a search cannot be found.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import dense_data
import hexnet
from dense_selfplay import policy_surprise
from legacy.klent import digest
from legacy.train import write_json

FIELDS = ('game', 'ply', 'network', 'has_network', 'surprise', 'start', 'moves', 'actor', 'actors')


class Models:
    """The evaluators of a run's checkpoints by file sha256, the last two kept loaded."""
    def __init__(self, run, device, batch):
        self.paths = {digest(p): p for p in sorted((Path(run)/'checkpoints').glob('*/*/ema.pt'))}
        self.device, self.batch, self.loaded = device, batch, {}

    def __call__(self, sha):
        if sha not in self.paths:
            return None
        if sha not in self.loaded:
            for old in list(self.loaded)[:-1]:
                del self.loaded[old]
            self.loaded[sha] = hexnet.DenseEvaluator(hexnet.load_model(self.paths[sha]), device=self.device,
                                                     model_version=sha, max_batch=self.batch)
        return self.loaded[sha]


def audit(path, cache, models, max_error=.1, pick=None):
    """{checked, unknown_actor, rows: ascending mismatched rows} of the shard at `path`. `pick` maps the row count to
    the rows to check (default all); rows without a saved prediction cannot be checked."""
    x = dense_data.shard_index(path, cache, FIELDS)
    offsets, policies = dense_data.load_policies(path, len(x['game']))
    rows = np.flatnonzero(x['has_network'])
    if pick is not None:
        rows = np.intersect1d(rows, pick(len(x['game'])))
    checked, unknown, bad = 0, 0, []
    actors = x['actor'][x['game'][rows]]
    for a in np.unique(actors):
        mine, evaluator = rows[actors == a], models(x['actors'][a])
        if evaluator is None:
            unknown += len(mine)
            continue
        for at in range(0, len(mine), 1024):
            part = mine[at:at+1024]
            starts = x['start'][x['game'][part]]
            histories = [x['moves'][s:s+p].tolist() for s, p in zip(starts, x['ply'][part].astype(int))]
            for i, answer in zip(part.tolist(), evaluator.evaluate(histories)):
                wrong = abs(float(answer['q'][0])-x['network'][i]) > max_error
                policy = policies[offsets[i]:offsets[i+1]]
                if len(policy) and np.isfinite(x['surprise'][i]):
                    if len(policy) != len(answer['logits']):
                        raise ValueError(f'Policy length disagrees with legal moves: {path} row {i}')
                    prior = policy_surprise(policy.astype(np.float64), answer['logits'])
                    wrong = wrong or abs(prior-x['surprise'][i]) > max_error
                if wrong:
                    bad.append(i)
        checked += len(mine)
    return dict(checked=checked, unknown_actor=unknown, rows=sorted(bad))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--shards', type=int, required=True, help='newest shards to check')
    parser.add_argument('--sample', type=float, default=1., help='share of rows to check')
    parser.add_argument('--max-error', type=float, default=.1)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--write', action='store_true', help='publish quarantine files; needs --sample 1')
    args = parser.parse_args()
    if args.shards < 1 or not 0 < args.sample <= 1 or not args.max_error > 0 or args.batch < 1:
        parser.error('--shards, --max-error and --batch must be positive and --sample in (0, 1]')
    if args.write and args.sample < 1:
        parser.error('--write needs every row checked')
    models, rng = Models(args.run, args.device, args.batch), np.random.default_rng(0)
    pick = None if args.sample == 1 else lambda n: np.flatnonzero(rng.random(n) < args.sample)
    total = dict(checked=0, unknown_actor=0, mismatched=0)
    for path in reversed(dense_data.shard_dirs(args.run)[-args.shards:]):
        target = dense_data.quarantine_path(args.run, path.name)
        if args.write and target.exists():
            continue    # a stopped audit resumes here
        found = audit(path, dense_data.index_dir(args.run), models, args.max_error, pick)
        if args.write:
            target.parent.mkdir(exist_ok=True)
            write_json(target, dict(found, max_error=args.max_error, files=dense_data.manifest(path)['files']))
        for key in ('checked', 'unknown_actor'):
            total[key] += found[key]
        total['mismatched'] += len(found['rows'])
        if found['checked'] or found['unknown_actor']:
            print(json.dumps(dict(shard=path.name, checked=found['checked'], unknown_actor=found['unknown_actor'],
                                  mismatched=len(found['rows']))), flush=True)
    print(json.dumps(dict(total, share=round(total['mismatched']/max(1, total['checked']), 5))))


if __name__ == '__main__':
    main()
