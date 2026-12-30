"""hexstrip, hexnet2, strip_engine, replay and the strip learners on small random networks and games; the kernel checks need CUDA."""
import ctypes as C
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
from torch.nn import functional as F

import branches
import bubble
import dense_config
from dense_data import holdout_key, player_at, shard_dirs
import dense_selfplay
from hexo import Game
import hexcrop
import hexnet
import hexnet2
import hexstrip
import native_dense
from neural_search import GameGraph, checked, native, threats
import replay
import strip_learn
import strip_lessons
import strip_live

BITS = torch.tensor([1, 2, 4, 8, 0, 64, 16, 32])    # hexcrop.PLANES as cell code bits


def random_game(rng, plies):
    """Random placements within two cells of the last stones; stops when a side has six in a row."""
    game, moves = Game([(0, 0)]), [(0, 0)]
    while len(moves) < plies and game.winner < 0:
        near = moves[rng.integers(max(0, len(moves)-6), len(moves))]
        move = (near[0]+int(rng.integers(-2, 3)), near[1]+int(rng.integers(-2, 3)))
        if game.legal(*move):
            game.play(*move)
            moves.append(move)
    return moves, game.winner


def full_strip(planes):
    """A Strip of the whole crop plane instead of the network's margin."""
    planes = F.pad(torch.as_tensor(planes), (0, 1, 0, 1)).long()
    b, _, h, w = planes.shape
    codes = (planes*BITS[:, None, None]).sum(1)*planes[:, 3]
    return hexstrip.Strip(hexstrip.Layout([h]*b, w), codes.to(torch.uint8).flatten())


def random_heads(b):
    return dict(spatial=torch.randn(len(b.strip), len(hexnet2.SPATIAL)), far=torch.randn(b.samples, len(hexnet2.POLICIES)),
                value=torch.randn(b.samples, len(hexnet2.VALUES)))


def random_hexnet():
    torch.manual_seed(0)
    net = hexnet.HexNet(hexnet.HexNetConfig(blocks=3, channels=32, value_hidden=16, head_channels=8), 'masked').eval()
    for name, value in net.state_dict().items():
        if value.is_floating_point():
            value.add_(torch.randn_like(value)*.1)
        if name.endswith('running_var'):
            value.abs_()
    return net


def synthetic_index(rng, games=6):
    """(index, probabilities) of a shard of random games as dense_data.shard_index and load_policies return them."""
    played = [random_game(rng, int(rng.integers(20, 60))) for _ in range(games)]
    rows = [(g, t) for g, (moves, _) in enumerate(played) for t in range(1, len(moves))]
    game, ply = (np.array(v) for v in zip(*rows))
    where = {row: i for i, row in enumerate(rows)}
    legal = [hexcrop.legal_array(hexcrop.Position(np.array(played[g][0][:t])), np.array(played[g][0][:t])) for g, t in rows]
    policies = [rng.dirichlet(np.full(len(a), .05)).astype(np.float32) if i % 3 else np.zeros(0, np.float32) for i, a in enumerate(legal)]
    start = np.cumsum([0]+[len(m) for m, _ in played])
    plies = int(start[-1])
    return dict(game=game, ply=ply, remaining=np.where(ply % 2, 2, 1), proven=np.zeros(len(rows), np.int8),
                known_result=np.zeros(len(rows), np.int8), following=np.array([where.get((g, t+1), -1) for g, t in rows]),
                offsets=np.cumsum([0]+[len(p) for p in policies]), surprise=rng.random(len(rows)), start=start,
                winner=np.array([w for _, w in played]), side=np.full(games, -1), moves=np.array([m for g, _ in played for m in g]),
                holdout=np.array([holdout_key(dict(moves=[list(c) for c in m])) for m, _ in played], np.uint64),
                roots=np.where(rng.random(plies) < .2, np.nan, rng.uniform(-1, 1, plies)), searched=rng.random(plies) < .5,
                proof_action={}, search={}), np.concatenate(policies), legal


class Network(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.samples = [s for s in (hexcrop.encode(random_game(rng, 30)[0][:int(rng.integers(3, 25))], rectangular=True) for _ in range(12))
                        if s.shape == (24, 24)][:4]
        self.planes = torch.from_numpy(np.stack([s.planes for s in self.samples])).float()

    def test_conversion_computes_the_hexnet_and_growth_keeps_it(self):
        net = random_hexnet()
        converted, strip, crop = hexnet2.convert(net).eval(), full_strip(self.planes), self.planes[:, 3] > 0
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(converted.state_dict().values(), hexnet2.keep(converted, range(3), 4).state_dict().values())))
        self.assertTrue(torch.equal(hexnet2.keep(converted, (0, 2), 4).blocks[1].taps, converted.blocks[2].taps))
        with torch.no_grad():
            want, got = net(self.planes, self.planes[:, 3:4], aux=False), converted.heads(strip)
        logits = got['spatial'][:, 0].view(len(crop), 25, 25)[:, :24, :24]
        torch.testing.assert_close(logits[crop], want['policy'].view_as(crop)[crop], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got['value'][:, 0], want['value_logit'], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got['far'][:, 0], want['far'], atol=1e-4, rtol=1e-4)
        grown = hexnet2.grow(converted, strip, 64, 5, pools=(4,), policy_hidden=16, value_hidden=32)
        with torch.no_grad():
            larger, inside = grown.heads(strip), strip.mask.bool()
        torch.testing.assert_close(larger['spatial'][inside], got['spatial'][inside], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(larger['value'], got['value'], atol=1e-4, rtol=1e-4)

    def test_evaluator_interface_covers_every_legal_cell(self):
        net = hexnet2.grow(hexnet2.convert(random_hexnet()), full_strip(self.planes), 32, 3, policy_hidden=8, value_hidden=16)
        with tempfile.TemporaryDirectory() as folder:
            hexnet2.save_model(Path(folder)/'net.pt', net)
            loaded = hexnet.load_model(Path(folder)/'net.pt')
        self.assertEqual(hexnet.model_digest(loaded), hexnet.model_digest(net))
        result = hexnet.DenseEvaluator(loaded, 'cpu').evaluate(self.samples)
        with torch.no_grad():
            strip, board, legal = net.strip(self.planes)
            heads = net.heads(strip)
        for i, (sample, out) in enumerate(zip(self.samples, result)):
            cells = np.flatnonzero(legal[i])
            order = np.argsort(np.argsort(sample.cells))
            y, x = cells//24-3, cells % 24-3
            inside = (y >= 0) & (x >= 0) & (y < 19) & (x < 19)
            inside[inside] = board[i].numpy()[y[inside], x[inside]]
            want = np.full(len(cells), float(heads['far'][i, 0])-math.log(max(1, (~inside).sum())))
            want[inside] = heads['spatial'][:, 0].view(board.shape)[i].numpy()[y[inside], x[inside]]
            np.testing.assert_allclose(out['logits'], want[order], rtol=1e-4, atol=1e-4)

    def test_engines_give_native_rows_the_predictions_of_canvases(self):
        rng = np.random.default_rng(3)
        games = [random_game(rng, int(n)) for n in rng.integers(2, 45, 14)]
        histories = [[], [(0, 0)], [(8*i, 0) for i in range(16)], *(m[:-1] if winner >= 0 else m for m, winner in games)]
        trees = [GameGraph(None, 'strips', h, tactics=False) for h in histories]
        self.addCleanup(lambda: [t.close() for t in trees])
        for tree in trees:
            checked(native.hxg_begin(tree.ptr, 1, 1))
        requests = [native.hxg_next(t.ptr) for t in trees]
        def grow(channels, **heads):
            net = hexnet2.grow(hexnet2.convert(random_hexnet()), full_strip(self.planes), channels, 5, pools=(3,), **heads)
            for name, value in net.named_parameters():    # what growth leaves at zero
                value.data += torch.randn_like(value)*.01
            net.value.weight.data[4] *= 30    # doubts far enough apart to tell the rows by them
            return net
        small, near = (grow(64, policy_hidden=16, value_hidden=32, near=near) for near in (False, True))
        cases = [(small, 'cpu', None, 1e-4), (near, 'cpu', None, 1e-4)]
        if torch.cuda.is_available():
            import hexnet_flat
            import hexnet_solo
            wide = [grow(96, policy_hidden=p, value_hidden=v, near=False) for p, v in ((32, 128), (64, 256))]
            cases += [(small, 'cuda', None, .03), (near, 'cuda', None, .03)]
            cases += [(net, 'cuda', engine, tolerance) for net in wide for engine, tolerance in ((hexnet_flat, .03), (hexnet_solo, .15))]
            cases += [(grow(96, policy_hidden=32, value_hidden=128), 'cuda', hexnet_solo, .15)]    # 8-bit convolutions
        for net, device, engine, tolerance in cases:
            evaluator = hexnet.DenseEvaluator(net.set_kernels('fused' if device == 'cuda' else 'reference'), device)
            if engine:
                self.assertTrue(engine.available(net, device))
                evaluator.flat = engine.Engine(evaluator.model, device, **(dict(few=0) if engine is hexnet_solo else {}))
                self.addCleanup(evaluator.flat.close)
            evaluator.free = []
            for _ in range(2):    # a second batch reuses the buffers
                rows = native_dense.PackedRows([t.ptr for t in trees], requests, rectangular=True)
                self.addCleanup(rows.close)
                flight = native_dense.submit(evaluator, rows)
                self.assertEqual(isinstance(flight, native_dense.Forward), engine is None)
                outputs, doubts = flight.collect().outputs(), rows.doubts()
            offsets = np.ctypeslib.as_array(C.cast(outputs[0], C.POINTER(C.c_int64)), shape=(len(trees)+1,))
            logits, values = (np.ctypeslib.as_array(C.cast(outputs[i], C.POINTER(C.c_double)), shape=(int(offsets[-1]),)) for i in (2, 3))
            want = hexnet.DenseEvaluator(net.set_kernels('reference'), 'cpu').evaluate(histories)
            for a, b, w, h, doubt in zip(offsets, offsets[1:], want, histories, doubts):
                np.testing.assert_allclose(logits[a:b], w['logits'], rtol=0, atol=tolerance)
                np.testing.assert_allclose(values[a:b], w['q'], rtol=0, atol=tolerance)
                with torch.no_grad():
                    strip, _, _ = net.strip(torch.from_numpy(hexcrop.encode(h, rectangular=True).planes)[None])
                    self.assertAlmostEqual(doubt, float(F.softplus(net.heads(strip)['value'][0, 4])), delta=tolerance if device == 'cpu' else .15)
            self.assertGreater(np.ptp(doubts), .05)

    @unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
    def test_kernels_match_the_reference(self):
        """Outputs and gradients within 1%. The reference continues from the kernels' own stored activations: rounding
        them itself would flip a few relus, and gradients then differ by several percent without any error."""
        torch.manual_seed(0)
        for channels, width, pooled in ((64, 20, True), (160, 28, False)):
            heights = [14, 9, 21]
            codes = torch.zeros(sum(heights), width, dtype=torch.uint8)
            for start, h in zip(np.cumsum([0]+heights), heights):
                codes[start:start+h-1, :width-2] = 8+(torch.rand(h-1, width-2) < .1)
            strip = hexstrip.Strip(hexstrip.Layout(heights, width, 'cuda'), codes.flatten().cuda())
            block = hexnet2.Block(channels, pooled).cuda()
            for p in block.parameters():
                p.data += torch.randn_like(p)*.05
            x = torch.randn(len(strip), channels, device='cuda').to(torch.bfloat16).requires_grad_()
            grad = (torch.randn(len(strip), channels, device='cuda')*strip.mask[:, None]).to(torch.bfloat16)
            with torch.no_grad():
                scale, bias, weight, taps, pool, pool_bias, *_ = block.parameters_in_order()
                y = hexstrip.conv(strip, x, hexstrip.pack(weight), channels, scale, bias)
                shift = F.linear(hexstrip.pool(strip, y)[0], pool, pool_bias) if pooled else None
                z = hexstrip.line(strip, y, hexstrip.pack_taps(taps), shift)
            stored = iter([None, y, *[None]*pooled, z, None, None])

            def store(v):
                kept = next(stored)
                return v if kept is None else v+(kept.to(v.dtype)-v).detach()
            parameters = list(block.parameters())
            out = block(strip, x)
            got = [out*strip.mask[:, None], *torch.autograd.grad(out, [x, *parameters], grad)]
            exact = x.detach().float().requires_grad_()
            out = hexstrip.block_reference(strip, exact, *block.parameters_in_order(), store=store)
            want = [out*strip.mask[:, None], *torch.autograd.grad(out, [exact, *parameters], grad.float())]
            for a, b in zip(got, want):
                self.assertLess(float((a.float()-b.float()).norm()/b.float().norm()), .01)

    @unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
    def test_training_kernels_use_the_weights_of_the_last_update(self):
        """The strips of a training step share packed weights, which an update has to renew."""
        torch.manual_seed(1)
        model = hexnet2.HexNet2(hexnet2.Config(64, 2, '1', policy_hidden=32, value_hidden=32), 'fused').cuda()
        optimiser, cpu = strip_learn.Muon(model), full_strip(self.planes)
        strip = hexstrip.Strip(hexstrip.Layout([25]*len(self.planes), 25, 'cuda'), cpu.codes.cuda())
        inside = strip.mask.bool()

        def outputs(kernels):
            out = model.set_kernels(kernels).heads(strip)
            return torch.cat((out['spatial'][inside].flatten(), out['value'].flatten()))
        for _ in range(4):
            for p in model.parameters():
                p.grad = None
            before = outputs('fused')
            (before-1).square().mean().backward()
            optimiser.step(.05, .05, 0.)
            got, want = outputs('fused'), outputs('reference')
            self.assertGreater(float((want-before).norm()/want.norm()), .1)    # the update shows
            self.assertLess(float((got-want).norm()/want.norm()), .03)


class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        cls.index, cls.probabilities, cls.legal = synthetic_index(rng)
        cls.folder = tempfile.TemporaryDirectory()
        path = Path(cls.folder.name)/'store'
        for source in ('first', 'second'):    # the second writer appends
            writer = replay.Writer(path)
            replay.add_shard(writer, source, cls.index, cls.probabilities)
            writer.close()
        cls.store = replay.Store(path)

    @classmethod
    def tearDownClass(cls):
        del cls.store    # Windows cannot remove mapped files
        cls.folder.cleanup()

    def test_boards_and_targets_match_the_crop_encoder(self):
        store, rng = self.store, np.random.default_rng(2)
        rows = rng.choice(store.rows(), 120, replace=False)
        symmetry = rng.integers(0, 12, len(rows))
        seen = 0
        for near, b in [(near, b) for near in (False, True) for b in store.render(rows, symmetry, max_cells=9000, min_cells=2000, near=near)]:
            top = np.concatenate(([0], np.cumsum(b.heights)))
            for j, i in enumerate(b.index):
                game = store.games(rows[i:i+1])[0]
                t, moves = int(rows[i]-store.start[game]), store.moves[store.start[game]:store.start[game+1]].astype(np.int64)
                s = hexcrop.encode(moves[:t].tolist(), symmetry=int(symmetry[i]), rectangular=True)
                y, x = np.nonzero(s.planes[3])
                y, x = slice(y.min()+3, y.max()-2), slice(x.min()+3, x.max()-2)
                want = (s.planes[:, y, x].astype(int)*BITS.numpy()[:, None, None]).sum(0)
                codes = b.codes.reshape(-1, b.width)[top[j]:top[j+1]]
                when = b.when.reshape(-1, b.width)[top[j]:top[j+1]]
                h, w = want.shape
                drawn = hexstrip.near(torch.from_numpy(want & 3 != 0)[None], 5)[0].numpy() | (not near)
                self.assertEqual(h+1, b.heights[j])
                np.testing.assert_array_equal(codes[:h, :w] & 127, want*drawn)
                self.assertFalse(codes[h:].any() or codes[:, w:].any())

                def place(cells):
                    xy = np.asarray(cells).reshape(-1, 2) @ hexcrop.SYMMETRIES[s.symmetry]+np.array(s.offset[2:])-s.offset[:2]
                    xy -= (x.start, y.start)
                    inside = (xy >= 0).all(1) & (xy < (w, h)).all(1)
                    inside[inside] = drawn[xy[inside, 1], xy[inside, 0]]
                    return xy, inside
                target = b.targets[j]
                self.assertEqual(target['far_cells'], (~place(s.actions)[1]).sum())
                filled = np.zeros_like(when)
                for u, (xy, inside) in enumerate(zip(*place(moves[t:]))):
                    if inside:
                        filled[xy[1], xy[0]] = u+1
                np.testing.assert_array_equal(when, filled)
                a, e = store.offset[rows[i]], store.offset[rows[i]+1]
                xy, inside = place(store.cell[a:e])
                want = {(int(c[1])*b.width+int(c[0])): p for c, p, k in zip(xy, store.prob[a:e], inside) if k}
                m = (b.entry_head == 3*j) & (b.entry_prob > 0)
                got = dict(zip((b.entry_cell[m]-top[j]*b.width).tolist(), b.entry_prob[m].tolist()))
                self.assertEqual(got.keys(), want.keys())
                self.assertTrue(all(abs(got[k]-want[k]) < 1e-5 for k in want))
                me, roots = player_at(t), store.root[store.start[game]:store.start[game+1]]
                for k, horizon in enumerate(replay.HORIZONS):
                    keep, total, known = 1., 0., 0.
                    for u in range(t, len(moves)):
                        if np.isfinite(roots[u]):
                            total += keep/horizon*(1+roots[u]*(1 if player_at(u) == me else -1))/2
                            known += keep/horizon
                        keep *= 1-1/horizon
                    if store.winner[game] >= 0:
                        total, known = total+keep*(store.winner[game] == me), known+keep
                    self.assertAlmostEqual(float(target['value_weight'][k+1]), known, delta=3e-3)
                    if known > .01:
                        self.assertAlmostEqual(float(target['value'][k+1]), total/known, delta=3e-3/known)
                seen += 1
        self.assertEqual(seen, 2*len(rows))

    def test_games_of_sixs_tool(self):
        moves = [[0, 0], [1, 0], [2, 0], [0, 1], [0, 2], [3, 0], [4, 0], [0, 3]]
        game = dict(radius=8, opening=3, moves=moves, winner='O', rows=[dict(at=3, value=.5, kl=.2, policy=[[0, 1, .6], [0, 2, .2]])],
                    quick=[dict(at=4, value=-.1, kl=.1, policy=[[0, 2, 1.]])], proven=[[5, 1], [7, -1]])
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/'games-0.jsonl'
            file.write_text(json.dumps(game)+'\n'+json.dumps(dict(game, winner=None, quick=[], proven=[], key=2**63+5))+'\n'+'{"radius":8,"mo')
            writer = replay.Writer(Path(folder)/'store')
            replay.import_six(writer, 'six', [file])
            writer.close()
            self.assertEqual([int(k) for k in replay.Store(Path(folder)/'store').key], [holdout_key(dict(moves=moves)), 2**63+5])
            store = replay.Store(Path(folder)/'store')
            self.assertEqual(store.winner.tolist(), [1, -1])
            for policy, rows in ((True, [3, 11]), ('quick', [4]), (False, [5, 6, 7, 12, 13, 14, 15]), (None, [3, 4, 5, 6, 7, 11, 12, 13, 14, 15])):
                self.assertEqual(store.rows('six', policy=policy).tolist(), rows)
            np.testing.assert_allclose(store.prob, [.75, .25, 1, .75, .25])
            np.testing.assert_allclose(store.root[3:8], [.5, -.1, 1, np.nan, -1])
            self.assertEqual(store.sims[3:6].tolist(), [200, 32, 0])
            result = {int(b.index[j]): float(t['value'][0]) for b in store.render(np.arange(3, 8), np.zeros(5, int)) for j, t in enumerate(b.targets)}
            self.assertEqual([result[i] for i in range(5)], [0, 0, 1, 1, 0])    # O wins, and is to move before stones 5 and 6
            del store

    def test_values_that_the_threat_solver_settles_weigh_less(self):
        # X has four in a row, O answers elsewhere, and X wins with its next turn.
        moves = [[0, 0], [0, 6], [3, 5], [1, 0], [2, 0], [0, 7], [4, 6], [3, 0], [8, 3], [9, 3], [9, 5], [4, 0], [5, 0]]
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/'games.jsonl'
            file.write_text(json.dumps(dict(radius=8, moves=moves, winner='X', opening=1, rows=[]))+'\n')
            writer = replay.Writer(Path(folder)/'store')
            replay.import_six(writer, 'six', [file])
            writer.close()
            store, plies = replay.Store(Path(folder)/'store'), np.array([1, 4, 9, 11, 12])
            self.assertEqual(store.settled(plies).tolist(), [0, 0, 0, 1, 1])
            for share, want in ((1., [1, 1, 1, 1, 1]), (.25, [1, 1, 1, .25, .25])):
                weights = strip_learn.lighten(store, plies, np.ones((5, 3), np.float32), strip_learn.Settings('', settled=share))
                self.assertEqual(weights[:, 1].tolist(), want)
                self.assertTrue((weights[:, [0, 2]] == 1).all())
            del store
        rows = self.store.rows()[::5]
        for ply, verdict in zip(rows, self.store.settled(rows)):
            history = self.store.moves[self.store.start[self.store.games(np.array([ply]))[0]]:ply]
            winner = threats(history, 128, 64, 64).winner
            if verdict and winner < 0:    # earlier questions help the solver along: a longer look has to confirm it
                winner = threats(history, *[1 << 14]*3).winner
            self.assertEqual(verdict, 0 if winner < 0 else 1 if winner == player_at(len(history)) else -1)

    def test_tight_symmetries_include_the_evaluators(self):
        rows = self.store.rows()[::5]
        drawn = np.stack([self.store.tighten(rows, np.full(len(rows), k)) for k in range(12)], 1)
        for row, choices in zip(rows, drawn):
            moves = self.store.moves[self.store.start[self.store.games(np.array([row]))[0]]:row].astype(int)
            side = [int((np.ptp(moves @ m, axis=0)).max()) for m in hexcrop.SYMMETRIES]
            self.assertEqual(set(choices), {k for k in range(12) if side[k] == min(side)})
            self.assertIn(hexcrop.encode(moves.tolist(), rectangular=True).symmetry, choices)
        self.assertTrue(all(k in choices for k, choices in zip(strip_learn.symmetries(self.store, rows, np.random.default_rng(1)), drawn)))

    def test_policies_keep_the_largest_entries_of_the_legal_list(self):
        for i in range(0, len(self.legal), 7):
            p = self.probabilities[self.index['offsets'][i]:self.index['offsets'][i+1]]
            at = self.index['start'][self.index['game'][i]]+self.index['ply'][i]
            a, e = self.store.offset[at], self.store.offset[at+1]
            keep = np.flatnonzero(p >= 1e-4)
            keep = keep[np.argsort(-p[keep], kind='stable')[:128]]
            got = {tuple(c): v for c, v in zip(self.store.cell[a:e].tolist(), self.store.prob[a:e])}
            self.assertEqual(got.keys(), {tuple(c) for c in self.legal[i][keep].tolist()})
            for c, v in zip(self.legal[i][keep].tolist(), p[keep]/max(p[keep].sum(), 1e-9)):
                self.assertAlmostEqual(got[tuple(c)], v, places=5)

    def test_lessons_are_the_teachers_mean_over_four_orientations(self):
        rng = np.random.default_rng(5)
        rows, teachers = np.sort(rng.choice(self.store.rows(), 24, replace=False)), [hexnet2.convert(random_hexnet()).eval() for _ in range(2)]
        with torch.no_grad():
            for p in teachers[1].parameters():
                p += .1*torch.randn_like(p)
        with tempfile.TemporaryDirectory() as run:
            (Path(run)/'lessons').mkdir()
            np.savez(Path(run)/'lessons'/'0.npz', rows=rows, **strip_lessons.judge(teachers, strip_lessons.draw(self.store, rows, 8), 'cpu'))
            lessons = strip_lessons.Lessons(run, self.store)
        np.testing.assert_array_equal(strip_learn.Part('*', 1., None, teacher=1.).rows(self.store, 0., lessons=lessons), rows)
        symmetry, weights = strip_learn.symmetries(self.store, rows, rng), np.ones((len(rows), 4), np.float32)
        views = strip_lessons.orientations(self.store, rows)
        for boards in strip_learn.render(self.store, rows, symmetry, weights, hexnet2.Config(), 9000, lessons=lessons).boards:
            b = strip_learn.Batch(boards, weights, 'cpu')
            (got, rest, value), top = b.lesson, np.concatenate(([0], np.cumsum(boards.heights)))
            got = got.view(-1, boards.width)
            for j, i in enumerate(boards.index):
                moves = self.store.moves[self.store.start[self.store.games(rows[i:i+1])[0]]:rows[i]].tolist()
                said = []
                for k in views[:, i]:
                    view = hexcrop.encode(moves, symmetry=int(k), rectangular=True)
                    for teacher in teachers:
                        with torch.no_grad():
                            out = teacher(torch.from_numpy(view.planes).float()[None])
                        said.append((out['policy'][0][torch.as_tensor(np.asarray(view.cells))].softmax(0), out['value_logit'][0].sigmoid()))
                p, chance = (torch.stack(v).mean(0) for v in zip(*said))
                p = torch.where(p >= p.topk(min(64, len(p))).values[-1], p, 0)
                p /= p.sum()
                target, h = boards.targets[j], boards.heights[j]-1
                x, y = (np.asarray(view.actions) @ hexcrop.SYMMETRIES[symmetry[i]]-(target['x'], target['y'])).T
                inside = (x >= 0) & (x < boards.width) & (y >= 0) & (y < h)
                want = torch.zeros(boards.heights[j], boards.width)
                want[y[inside], x[inside]] = p[torch.from_numpy(inside)]
                want *= (b.strip.codes[top[j]*boards.width:top[j+1]*boards.width] & hexstrip.LEGAL).view_as(want) > 0    # the cells that are drawn
                torch.testing.assert_close(got[top[j]:top[j+1]], want, atol=1e-4, rtol=2e-3)
                self.assertAlmostEqual(float(rest[j]), 1-float(want.sum()), places=3)
                self.assertAlmostEqual(float(value[j]), float(chance), places=4)
            out = random_heads(b)
            _, stats = strip_learn.objective(out, b, strip_learn.Settings(''))
            self.assertTrue(all(float(stats[k][0]) > 0 and float(stats[k][1]) == b.taught.sum() for k in ('teacher', 'teacher_soft', 'teacher_value')))
            loss, first = 0., 0
            for j, height in enumerate(boards.heights):
                cells = slice(first, first := first+height*boards.width)
                legal, z = (b.strip.codes[cells] & 4) > 0, out['far'][:, 0].masked_fill(b.far_cells == 0, -math.inf)
                p, q = (torch.cat((a[cells][legal], far[j:j+1])) for a, far in ((b.lesson[0], rest), (out['spatial'][:, 0], z)))
                loss += float((torch.xlogy(p, p)-p*q.log_softmax(0).clamp_min(-1e9)).sum())
            self.assertAlmostEqual(float(stats['teacher'][0]), loss, delta=1e-3*max(1, loss))

    def test_epochs_visit_every_row_and_resume(self):
        part = strip_learn.Part('first', 1.)
        rows = strip_learn.Epochs(self.store, part, .0, (3, 0))
        n = len(rows.rows)
        np.testing.assert_array_equal(np.sort(rows.take(n, n)), rows.rows)
        np.testing.assert_array_equal(rows.take(0, 3*n)[n-4:n+9], strip_learn.Epochs(self.store, part, .0, (3, 0)).take(n-4, 13))

    def test_epochs_repeat_surprising_positions(self):
        part, store = strip_learn.Part('first', 1.), self.store
        rows, epochs = part.rows(store, .0), strip_learn.Epochs(store, part, .0, (3, 0), surprise=.5)
        want = strip_learn.emphasis(store, rows, .5)
        game, surprise = store.games(rows), store.surprise[rows]
        for g in np.unique(game):    # half of a game's weight is even, half follows the surprise
            np.testing.assert_allclose(want[game == g], .5+.5*surprise[game == g]/surprise[game == g].mean(), rtol=1e-5)
        got = np.array([np.bincount(np.searchsorted(rows, epochs.take(k*len(rows), len(rows))), minlength=len(rows)) for k in range(200)])
        self.assertLess(np.abs(got-want).max(), 1+1e-6)
        np.testing.assert_allclose(got.mean(0), want, atol=.2)

    def test_newest_positions_of_a_part(self):
        everything, newest = strip_learn.Part('*', 1., None), strip_learn.Part('*', 1., None, newest=50)
        for validation in (False, True):
            rows = everything.rows(self.store, .4, validation)
            got = newest.rows(self.store, .4, validation)
            np.testing.assert_array_equal(got, rows[rows >= everything.rows(self.store, .4)[-50]])
        self.assertEqual(len(newest.rows(self.store, .4)), 50)
        self.assertFalse(set(everything.rows(self.store, .4)) & set(rows))

    def test_objective_matches_a_loop_over_positions(self):
        rows = self.store.rows()[::9]
        weights, settings = np.random.default_rng(4).random((len(rows), 3)).astype(np.float32), strip_learn.Settings('')
        torch.manual_seed(0)
        for boards in self.store.render(rows, np.zeros(len(rows), int), margin=0, min_cells=0):    # some stones land outside
            b, (policy, value, _) = strip_learn.Batch(boards, weights, 'cpu'), weights[boards.index].T
            out = random_heads(b)
            _, stats = strip_learn.objective(out, b, settings)
            want, first = dict.fromkeys(stats, 0.), 0
            for j, height in enumerate(boards.heights):
                cells = slice(first, first := first+height*boards.width)
                code, when, logits = b.strip.codes[cells], b.when[cells], out['spatial'][cells]
                legal = (code & 4) > 0
                doubt, excess = F.softplus(out['value'][j, 4]), float(b.value[j, 1]-out['value'][j, 1].sigmoid())
                want['doubt'] += float(F.huber_loss(doubt, torch.tensor(excess**2), delta=.4)*b.value_weight[j, 1]*value[j])
                hope = float(((excess/(doubt+1e-3).sqrt()-1.5)*3).sigmoid()*b.value_weight[j, 1])
                for head, name in enumerate(replay.HEADS):
                    m = boards.entry_head == 3*j+head
                    others = ((3, .25, policy[j], 'soft'), (4, 1, policy[j]*hope, 'optimistic')) if head == 0 else ()
                    for column, power, weight, key in ((head, 1, policy[j] if head == 0 else 1, name), *others):
                        target = torch.zeros(len(code)).index_add(0, b.entry_cell[m]-cells.start, b.entry_prob[m])[legal]**power
                        target = torch.cat((target, b.far[j, head:head+1]**power))
                        if b.weight[j, head]:
                            whole = torch.cat((logits[legal, column], out['far'][j, column:column+1]))
                            want[key] += float(weight*F.cross_entropy(whole[None], target[None]/target.sum()))
                goal, known = b.value[j].clone(), b.value_weight[j].clone()
                if known[3] > .3:
                    goal[0] = .3*goal[0]+.7*goal[3]
                if known[1] > .99:    # searched: that value counts most, and alone without a result
                    goal[0], known[0] = goal[1]+.25*known[0]*(goal[0]-goal[1]), 1
                bce = F.binary_cross_entropy_with_logits(out['value'][j, :4], goal, reduction='none')*known*value[j]
                want['value'] += float(bce[0])
                want['averages'] += float(bce[1:].sum())
                mine = torch.tensor([player_at(int(b.remaining[j] == 2)+int(w)-1) == player_at(int(b.remaining[j] == 2)) for w in when])
                empty = (code & 11) == 8
                for k, (horizon, own) in enumerate(((6, True), (6, False), (20, True), (20, False))):
                    target = ((when > 0) & (when <= horizon) & (mine == own)).float()
                    want['occupancy'] += float(b.known[j, k//2]*F.binary_cross_entropy_with_logits(logits[empty, 5+k], target[empty], reduction='sum'))/100
                for k, side in enumerate((1, -1)):
                    target = (((code & 128) > 0) & bool(b.known[j, 2] == side)).float()
                    crop = (code & 8) > 0
                    want['line'] += float(abs(b.known[j, 2])*F.binary_cross_entropy_with_logits(logits[crop, 9+k], target[crop], reduction='sum'))/100
            for name, (total, _) in stats.items():
                self.assertAlmostEqual(float(total), want[name], delta=1e-3*max(1, abs(want[name])), msg=name)

    @unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
    def test_kernel_computes_the_objective_and_its_gradients(self):
        rng, rows = np.random.default_rng(6), self.store.rows()[::9]
        weights, settings = rng.random((len(rows), 3)).astype(np.float32), strip_learn.Settings('')

        def judge(boards):    # made-up lessons of a teacher
            first, target = np.concatenate(([0], np.cumsum(boards.heights)*boards.width)), boards.targets
            cell, prob = np.zeros((len(target), 64), np.int64), np.zeros((len(target), 65), np.float32)
            for j in range(len(target)):
                legal = first[j]+np.flatnonzero(boards.codes[first[j]:first[j+1]] & 4)
                n = min(len(legal), int(rng.integers(1, 65)))
                cell[j, :n], prob[j, :n] = rng.choice(legal, n, replace=False), rng.dirichlet(np.full(n, .2))
                prob[j, 64] = .1*(target['far_cells'][j] > 0)
            prob /= prob.sum(1, keepdims=True)
            boards.lesson = cell, prob[:, :64], prob[:, 64], rng.random(len(target)).astype(np.float32)
        torch.manual_seed(1)
        for taught in (False, True):
            for boards in self.store.render(rows, np.zeros(len(rows), int), margin=2, min_cells=0):
                if taught:
                    judge(boards)
                results, made = [], None
                for device in ('cpu', 'cuda'):
                    b = strip_learn.Batch(boards, weights, device)
                    made = made or random_heads(b)
                    out = {k: v.detach().to(device).requires_grad_() for k, v in made.items()}
                    loss, stats = strip_learn.objective(out, b, settings)
                    (loss/7).backward()
                    results.append((loss.detach().cpu(), {k: torch.stack(tuple(v)).cpu() for k, v in stats.items()}, {k: v.grad.cpu() for k, v in out.items()}))
                (loss, stats, grads), (got, sums, slopes) = results
                self.assertEqual(stats.keys(), sums.keys())
                torch.testing.assert_close(got, loss, rtol=1e-5, atol=1e-4)
                for want, have in [(stats[k], sums[k]) for k in stats]+[(grads[k], slopes[k]) for k in grads]:
                    torch.testing.assert_close(have, want, rtol=1e-4, atol=1e-5*max(1., float(want.abs().max())))


class Live(unittest.TestCase):
    def test_a_run_trains_on_its_new_games_and_exports_what_actors_play(self):
        from tests.test_dense import write_games
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as folder:
            run, small = Path(folder)/'run', Path(folder)/'7.pt'

            def play(shard):
                games = [random_game(rng, 40) for _ in range(6)]
                write_games(run/'shards'/f'{shard:013d}', [(moves, won, rng.uniform(-1, 1, len(moves)).tolist()) for moves, won in games])

            def learn(*args):
                with mock.patch('sys.argv', ['strip_live.py', '--run', str(run), *args]):
                    strip_live.main()
                checkpoint, path = dense_selfplay.resolve(run, source='newest', variant=dense_config.load(run).learner.variant)
                return checkpoint, hexnet.load_model(path).state_dict()['stem'], json.loads((run/'strip'/'live.json').read_text())['used']
            dense_config.save(run, dense_config.RunConfig(device='cpu', learner=dense_config.LearnerSettings(samples_per_row=1.)))
            hexnet2.save_model(small, hexnet2.HexNet2(hexnet2.Config(32, 2, '1', policy_hidden=8, value_hidden=16)))
            play(1)
            self.assertFalse(bubble.strip_run(run))
            checkpoint, before, used = learn('--source', str(small), '--phases', '0')
            self.assertTrue(bubble.strip_run(run))
            self.assertEqual((checkpoint, used), ('strip/000007', 0))
            file = run/'strip'/'config.json'
            file.write_text(json.dumps(json.loads(file.read_text()) | dict(steps=4, check=2, batch=8, warmup=1, held_out=.3, validation=8)))
            play(2)
            checkpoint, after, spent = learn('--phases', '1')
            self.assertEqual((checkpoint, spent), ('strip/000009', 16))
            self.assertFalse(torch.equal(before, after))
            self.assertEqual(learn('--phases', '1')[::2], ('strip/000011', 32))
            state = torch.load(run/'strip'/'state.pt', weights_only=True)
            self.assertEqual((state['begin'], state['over']), (11, 0.))    # two phases made a cycle
            self.assertEqual(replay.Store(run/'strip'/'store').meta['count']['game'], 6)    # only the shard of later, and once
            self.assertEqual(json.loads((run/'learner-status-strip.json').read_text())['stage'], 'idle')
            if torch.cuda.is_available():    # without a number it is the current one
                strip_learn.Learner(run/'strip', 'cuda')

    def test_actors_search_positions_beside_their_games_and_the_learner_draws_them(self):
        with tempfile.TemporaryDirectory() as folder:
            run, small = Path(folder)/'run', Path(folder)/'7.pt'

            def learn(*args):
                with mock.patch('sys.argv', ['strip_live.py', '--run', str(run), *args]):
                    strip_live.main()
            actor = dense_config.ActorSettings(
                games_in_flight=6, hybrid_producers=2, leaf_batch=64, full_sims=64, cheap_sims=4, full_fraction=.5, root_samples=4,
                branch_fraction=.5, branch_sims=6, max_plies=8, shard_games=2, model_source='newest')
            dense_config.save(run, dense_config.RunConfig(device='cpu', actor=actor, learner=dense_config.LearnerSettings(samples_per_row=1.)))
            hexnet2.save_model(small, hexnet2.HexNet2(hexnet2.Config(32, 2, '1', policy_hidden=8, value_hidden=16)))
            learn('--source', str(small), '--phases', '0')
            dense_selfplay.worker(SimpleNamespace(run=str(run), worker=0, games=4, initial_model=None))
            searched = strip_live.pack(run)
            store = replay.Store(run/'strip'/'store')
            table = branches.Branches(store)
            self.assertEqual(store.meta['count']['game'], 4)
            self.assertGreater(len(table.ply), 0)
            self.assertEqual(searched, (np.diff(store.offset) > 0).sum()+(np.diff(table.offset) > 0).sum())
            played = [[*map(tuple, e['moves'])] for path in shard_dirs(run) for e in json.loads((path/'episodes.json').read_text())]
            rows = np.arange(len(table.ply))
            mini, plies = table.positions(rows)
            for k, at in zip(rows, plies):
                moves = [*map(tuple, mini.moves[mini.start[k]:at].tolist())]
                own = int(table.way[k+1]-table.way[k])
                self.assertGreater(own, 0)
                self.assertIn(moves[:len(moves)-own], [game[:len(moves)-own] for game in played])
                position = Game(moves)
                self.assertLess(position.winner, 0)
                cells = [*map(tuple, mini.cell[mini.offset[at]:mini.offset[at+1]].tolist())]
                self.assertTrue(all(position.legal(*cell) for cell in cells))
                if cells:
                    self.assertAlmostEqual(float(mini.prob[mini.offset[at]:mini.offset[at+1]].sum()), 1, delta=1e-4)
                    self.assertEqual(table.sims[k], 6)
                else:    # proven, in the game's search or in its own
                    self.assertEqual(abs(table.proven[k]), 1)
                if table.proven[k]:
                    self.assertEqual(table.value[k], table.proven[k])
                position.close()
            held, rest = (set(table.rows(.5, validation).tolist()) for validation in (True, False))
            self.assertEqual((held | rest, held & rest), (set(rows.tolist()), set()))
            for strip in mini.render(plies, mini.tighten(plies, np.zeros(len(plies), int)), margin=4):    # nothing of a future
                self.assertFalse(strip.targets['known'].any() or strip.targets['weight'][:, 1:].any())
            keys = np.sort(store.key.astype(float))/2**64
            del store, table, mini
            file = run/'strip'/'config.json'
            settings = json.loads(file.read_text())
            self.assertEqual([p['source'] for p in settings['parts']], ['*', branches.FOLDER])
            file.write_text(json.dumps(settings | dict(steps=2, check=2, batch=8, warmup=1, held_out=keys[1:3].mean(), validation=8)))
            learn('--phases', '1')
            self.assertEqual(torch.load(run/'strip'/'state.pt', weights_only=True)['step'], 9)


if __name__ == '__main__':
    unittest.main()
