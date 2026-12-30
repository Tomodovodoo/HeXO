"""CPU checks for the dense evaluator's opening books (dense_openings)."""
import argparse
from collections import Counter
import contextlib
import hashlib
from dataclasses import asdict, replace
import io
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock

import numpy as np
import torch

import dashboard
import dense_config
import dense_eval
import dense_openings
import dense_selfplay
import hexcrop
import hexnet
from legacy import train
from tests.test_dense import TINY, needs_seal, scripted
from tests import slow

CHAMPION = 'main/000010'


class Uniform:
    """A dense_selfplay.Model stand-in: its policy is uniform over the legal cells within hex distance `radius` of the
    origin (all legal cells when None), other cells get relative probability e^-60; its value is always 0."""

    def __init__(self, radius=None):
        self.radius, self.evaluator = radius, self

    def evaluate(self, histories):
        out = []
        for h in histories:
            actions = hexcrop.legal_array(None, np.asarray(h, np.int64).reshape(-1, 2))
            near = np.ones(len(actions), bool) if self.radius is None else \
                np.max(np.abs(np.c_[actions, actions.sum(1)]), 1) <= self.radius
            out.append((actions, np.where(near, 0., -60.), np.zeros(len(actions))))
        return out


def settings(**values):
    return dense_config.EvaluationSettings(**{**dict(opening_suite='book', book_sims=0, book_size=4), **values})


def game(opening, winner, colour, plies=120):
    return dict(opening=[list(m) for m in opening], winner=winner, challenger_color=colour, plies=plies)


def pair(opening, points):
    """A colour pair from `opening` in which P1 scores `points` (0, 0.5, 1, 1.5 or 2)."""
    winners = {0: (1, 1), .5: (1, -1), 1: (0, 1), 1.5: (0, -1), 2: (0, 0)}[points]
    return [game(opening, winners[0], 0), game(opening, winners[1], 1)]


def opening(book, moves, pairs=(0, 0, 0, 0, 0)):
    """Make `moves` an opening of `book` holding `pairs` (P1 point categories)."""
    node = book.add(moves, 0.)
    node.update(status='opening', probability=1., champion_probability=1., checkpoint=CHAMPION)
    for category, count in enumerate(pairs):
        for _ in range(count):
            book.tally(pair(node['moves'], category/2))
    return node


def orders(moves):
    """Every play order of `moves` that permutes stones within a turn only."""
    return [[tuple(p) for turn in order for p in turn] for order in
            itertools.product(*(itertools.permutations(map(tuple, t)) for t in dense_openings.turns(list(moves))))]


class CanonicalTests(unittest.TestCase):
    def test_every_symmetric_image_and_turn_order_has_one_key(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            moves = [(0, 0)]+[tuple(int(v) for v in rng.integers(-4, 5, 2)) for _ in range(4)]
            if len(set(moves)) < 5:
                continue
            key, representative = dense_openings.canonical(moves)
            self.assertEqual(dense_openings.canonical(representative), (key, representative))
            for m in hexcrop.SYMMETRIES:
                image = [tuple(int(v) for v in np.array(p) @ m) for p in moves]
                for order in orders(image):
                    self.assertEqual(dense_openings.canonical(order)[0], key)
        count = lambda m: len(dense_openings.images(m))
        self.assertEqual(count([(0, 0)]), 1)
        self.assertEqual(count([(0, 0), (1, 0), (-1, 0)]), 3)                  # a line through the origin: 3 axes
        self.assertEqual(count([(0, 0), (1, 0), (2, 0)]), 6)
        self.assertEqual(dense_openings.images([(0, 0), (1, 0), (2, 0)])[0], [(0, 0), (1, 0), (2, 0)])

        # The same stones split differently between turns are different positions.
        self.assertNotEqual(dense_openings.canonical([(0, 0), (1, 0), (2, 0), (0, 1), (0, 2)])[0],
                            dense_openings.canonical([(0, 0), (1, 0), (0, 1), (2, 0), (0, 2)])[0])

    def test_the_representative_keeps_a_legal_play_order(self):
        moves = [(0, 0), (8, 0), (14, 0)]                    # (14, 0) is legal only after (8, 0)
        _, representative = dense_openings.canonical(moves)
        game = train.Game([tuple(m) for m in representative])
        game.close()

    def test_parents_remove_one_stone_of_the_last_turn(self):
        key = lambda m: dense_openings.canonical(m)[0]
        self.assertEqual(dense_openings.parents([(0, 0)]), [])
        self.assertEqual(dense_openings.parents([(0, 0), (1, 0), (2, 0)]), sorted({key([(0, 0), (1, 0)]), key([(0, 0), (2, 0)])}))
        self.assertEqual(dense_openings.parents([(0, 0), (1, 0), (2, 0), (0, 1)]), [key([(0, 0), (1, 0), (2, 0)])])

    def test_tempered_weights_survive_extreme_temperatures(self):
        np.testing.assert_allclose(dense_openings.tempered([1e-5, 2e-5, 0.], 1e-3), [0., 1., 0.], atol=1e-12)
        np.testing.assert_allclose(dense_openings.tempered([0., 3., 1.], .5), [0., .9, .1])
        np.testing.assert_allclose(dense_openings.tempered([10**6, 10**6], 1e-3), [.5, .5])

    def test_reach_sums_turn_orders_and_images(self):
        moves = [(0, 0), (1, 0), (2, 0)]
        first = len(hexcrop.legal_array(None, np.array(moves[:1])))
        after = lambda cell: len(hexcrop.legal_array(None, np.array([(0, 0), cell])))
        expected = 6*(1/(first*after((1, 0)))+1/(first*after((2, 0))))
        [(p, value)] = dense_openings.reach(Uniform(), [moves])
        self.assertAlmostEqual(p, expected)
        self.assertEqual(value, .5)
        self.assertEqual(dense_openings.reach(Uniform(), [[(0, 0)]]), [(1., .5)])


class SkewTests(unittest.TestCase):
    def test_estimate_and_interval_on_synthetic_pairs(self):
        even = dense_openings.skew([0, 0, 0, 0, 0])
        self.assertAlmostEqual(even['elo'], 0.)
        self.assertAlmostEqual(even['interval'][0], -even['interval'][1])
        self.assertEqual(even['pairs'], 0)
        counts = [1, 2, 6, 5, 6]
        alpha = np.array(counts)+.5
        x = np.arange(5)/4
        mean = x@alpha/alpha.sum()
        sd = math.sqrt((x**2@alpha/alpha.sum()-mean**2)/(alpha.sum()+1))
        elo = lambda p: 400*math.log10(p/(1-p))
        got = dense_openings.skew(counts)
        self.assertAlmostEqual(got['elo'], elo(mean))
        np.testing.assert_allclose(got['interval'], [elo(mean-1.96*sd), elo(mean+1.96*sd)])
        self.assertGreater(got['interval'][0], 0.)
        mirrored = dense_openings.skew(counts[::-1])
        self.assertAlmostEqual(mirrored['elo'], -got['elo'])
        np.testing.assert_allclose(mirrored['interval'], [-got['interval'][1], -got['interval'][0]])
        self.assertLess(dense_openings.skew([8, 0, 0, 0, 8])['interval'][0], 0.)    # split colours: no skew
        wide, narrow = dense_openings.skew([1, 1, 2, 2, 2]), dense_openings.skew([10, 10, 20, 20, 20])
        self.assertLess(narrow['interval'][1]-narrow['interval'][0], wide['interval'][1]-wide['interval'][0])

    def test_a_pair_counts_on_every_node_it_passed_through(self):
        with tempfile.TemporaryDirectory() as run:
            book = dense_openings.Book(run, settings())
            deep = [(0, 0), (1, 0), (2, 0), (0, 1), (0, 2)]
            leaf = opening(book, deep)
            image = [[int(v) for v in np.array(p) @ hexcrop.SYMMETRIES[5]] for p in deep]
            book.record(pair(image, 2), 'r')                               # P1 won both
            book.record([game(image, 0, 0, 80), game(image, -1, 1, 100)], 'r')  # 1.5
            book.record(pair([(0, 0), (1, 0), (2, 0), (3, 0)], 1), 'r')    # shares the first three placements
            book.record(pair([(0, 0), (5, 0), (6, 0)], 0), 'r')             # not in the book
            saved = {n['key']: n for n in json.loads(book.path.read_text())['nodes']}
            node = lambda k: saved[dense_openings.canonical(deep[:k])[0]]
            self.assertEqual((node(5)['games'], node(5)['p1_wins'], node(5)['p2_wins'], node(5)['capped']), (4, 3, 0, 1))
            self.assertEqual((node(5)['plies_sum'], node(5)['plies_games'], node(5)['mean_plies']), (420, 4, 105))
            self.assertEqual(node(5)['pairs'], [0, 0, 0, 1, 1])
            self.assertEqual(node(5)['skew'], dense_openings.skew([0, 0, 0, 1, 1]))
            self.assertEqual(node(4)['pairs'], [0, 0, 0, 1, 1])
            self.assertEqual(node(3)['pairs'], [0, 0, 1, 1, 1])           # its subtree, along the paths played
            self.assertEqual(node(1)['games'], 8)                         # every game starts at the origin
            self.assertEqual(leaf['status'], 'opening')                    # statuses wait for a refresh

    def test_reconcile_fills_lengths_in_an_existing_book(self):
        with tempfile.TemporaryDirectory() as run:
            book = dense_openings.Book(run, settings())
            node = opening(book, [(0, 0), (1, 0), (-1, 0)])
            idle = opening(book, [(0, 0), (2, 0), (3, 0)])
            games = [dict(g, seed=1) for g in pair(node['moves'], 2)]
            games[0]['plies'], games[1]['plies'] = 80, 100
            book.record(games, 'r')
            saved = json.loads(book.path.read_text())
            for n in saved['nodes']:
                for field in ('plies_sum', 'plies_games', 'mean_plies'):
                    n.pop(field)
            book.path.write_text(json.dumps(saved))
            reopened = dense_openings.Book(run, settings())
            report = dict(id='r', settings=dict(opening_suite='book'), games=games)
            self.assertEqual(reopened.reconcile([report]), 0)
            self.assertEqual(reopened.nodes[node['key']]['mean_plies'], 90)
            self.assertEqual(reopened.nodes[idle['key']]['plies_games'], 0)
            saved_nodes = {n['key']: n for n in json.loads(reopened.path.read_text())['nodes']}
            self.assertEqual(saved_nodes[idle['key']]['plies_games'], 0)


class FilterTests(unittest.TestCase):
    def test_off_policy_reach_is_diagnostic_but_value_and_results_can_retire(self):
        node = dense_openings.new_node([(0, 0), (7, 0), (8, 0)])
        node.update(off_policy=True, champion_probability=1e-20, champion_value=.5)
        self.assertIsNone(dense_openings.judge(node, settings()))
        node['champion_value'] = .56  # fixed P2 score 44%, below the 45% floor
        self.assertEqual(dense_openings.judge(node, settings()), 'value')
        node['champion_value'] = .2  # strong P2 openings remain eligible
        self.assertIsNone(dense_openings.judge(node, settings()))
        node['skew'] = dense_openings.skew([0, 0, 0, 0, 30])
        self.assertEqual(dense_openings.judge(node, settings()), 'skew')

    def test_skew_needs_min_games_pairs_and_an_interval_beyond_max_skew(self):
        s = settings(book_min_games=16, book_max_skew=50., book_min_prob=1e-4)
        node = lambda counts, p=1.: dict(skew=dense_openings.skew(counts), champion_probability=p)
        self.assertIsNone(dense_openings.judge(node((0, 0, 0, 0, 15)), s))                       # too few pairs
        self.assertEqual(dense_openings.judge(node((0, 0, 0, 0, 16)), s), 'skew')
        self.assertEqual(dense_openings.judge(node((16, 0, 0, 0, 0)), s), 'skew')
        self.assertIsNone(dense_openings.judge(node((2, 4, 8, 4, 2)), s))
        lean = node((0, 0, 20, 30, 0))
        low = lean['skew']['interval'][0]
        self.assertGreater(low, 0.)
        self.assertEqual(dense_openings.judge(lean, replace(s, book_max_skew=low-1)), 'skew')
        self.assertIsNone(dense_openings.judge(lean, replace(s, book_max_skew=low+1)))
        self.assertEqual(dense_openings.judge(node((2, 4, 8, 4, 2), 5e-5), s), 'probability')
        self.assertIsNone(dense_openings.judge(node((2, 4, 8, 4, 2), None), s))                  # not scored yet

    def test_short_skew_needs_decisive_games_z_and_below_quantile_length(self):
        s = settings()
        node = lambda wins, losses, plies: dict(skew=dense_openings.skew([0]*5), champion_probability=1.,
                                                p1_wins=wins, p2_wins=losses, mean_plies=plies)
        self.assertEqual(dense_openings.judge(node(7, 0, 94), s, 99), 'short_skew')
        self.assertIsNone(dense_openings.judge(node(7, 0, 100), s, 99))
        self.assertIsNone(dense_openings.judge(node(4, 3, 94), s, 99))
        self.assertIsNone(dense_openings.judge(node(6, 0, 94), s, 99))


class RefreshTests(unittest.TestCase):
    def book(self, run, **values):
        return dense_openings.Book(run, settings(**values))

    def test_actor_only_starts_preserve_evaluation_book_and_default_draws(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run)
            normal = opening(book, [(0, 0), (7, 0), (8, 0)])
            normal['off_policy'] = True
            book.save()
            original = book.path.read_bytes()
            default = dense_selfplay.BookStarts(run, 10)
            expected_digest = hashlib.sha256(json.dumps([(normal['key'], None)], sort_keys=True).encode()).hexdigest()
            self.assertEqual(default.digest, expected_digest)
            source_moves = [[0, 0], [1, 0], [0, 1], [2, 0], [2, 1]]
            key = dense_openings.canonical(source_moves)[0]
            start = dict(key=key, moves=source_moves, source=dict(report_sha256='frozen', game=1, ply=5))
            path = Path(run)/'training-starts.json'
            path.write_text(json.dumps(dict(schema='hexo-training-starts-v1', starts=[start, start,
                                             dict(key=normal['key'], moves=normal['moves'], source={})])))
            starts = dense_selfplay.BookStarts(run, 10, path)
            self.assertEqual({n['key'] for n in starts.nodes}, {normal['key'], key})
            self.assertEqual(len(starts.nodes), 2)  # duplicates cannot increase the draw weight
            rng = np.random.default_rng(2)
            draws = Counter()
            for _ in range(200):
                metadata, moves = starts.draw(rng)
                draws[metadata['key']] += 1
                self.assertEqual(dense_openings.canonical(moves)[0], metadata['key'])
                self.assertNotIn('tactical', metadata)
                if metadata['key'] == key:
                    self.assertEqual(metadata['suite'], 'training-starts')
                    self.assertEqual(metadata['training_start'], dict(source=start['source'],
                                      pool_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                else:
                    self.assertEqual(metadata['suite'], 'book')
                    self.assertNotIn('training_start', metadata)
            self.assertGreater(min(draws.values()), 70)
            self.assertEqual(book.path.read_bytes(), original)
            self.assertEqual([n['key'] for n in self.book(run).openings()], [normal['key']])
            a, b = np.random.default_rng(9), np.random.default_rng(9)
            unchanged = dense_selfplay.BookStarts(run, 10)
            self.assertEqual([default.draw(a) for _ in range(12)], [unchanged.draw(b) for _ in range(12)])
            capped = dense_selfplay.BookStarts(run, 5, path)
            self.assertEqual([n['key'] for n in capped.nodes], [normal['key']])

    def test_actor_only_starts_validate_once_and_reload_changed_provenance(self):
        with tempfile.TemporaryDirectory() as run:
            path = Path(run)/'training-starts.json'
            moves = [[0, 0], [7, 0], [8, 0]]
            start = dict(key=dense_openings.canonical(moves)[0], moves=moves, source=dict(game=1))
            data = dict(schema='hexo-training-starts-v1', starts=[start])
            path.write_text(json.dumps(data))
            starts = dense_selfplay.BookStarts(run, 10, path)
            digest = starts.digest
            with unittest.mock.patch.object(dense_selfplay, 'Game', wraps=dense_selfplay.Game) as replay:
                starts.load()
                self.assertEqual(replay.call_count, 0)
                start['source']['game'] = 2
                path.write_text(json.dumps(data))
                starts.load()
                self.assertEqual(replay.call_count, 1)
            self.assertNotEqual(starts.digest, digest)
            self.assertEqual(starts.draw(np.random.default_rng(0))[0]['training_start']['source'], dict(game=2))

    def test_starts_follow_the_book_and_leave_an_unchanged_one_alone(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run)
            first = opening(book, [(0, 0), (7, 0), (8, 0)])
            first['off_policy'] = True
            book.save()
            starts = dense_selfplay.BookStarts(run, 10)
            digest = starts.digest
            with unittest.mock.patch.object(dense_openings, 'Book', wraps=dense_openings.Book) as read:
                starts.load()
                self.assertEqual(read.call_count, 0)
                second = opening(book, [(0, 0), (1, 0), (8, 0)])
                second['off_policy'] = True
                book.save()
                starts.load()
                self.assertEqual(read.call_count, 1)
            self.assertEqual({n['key'] for n in starts.nodes}, {first['key'], second['key']})
            self.assertNotEqual(starts.digest, digest)

    def test_actor_only_starts_reject_illegal_terminal_and_labelled_prefixes(self):
        winning = [[0, 0], [0, 1], [0, 2], [5, 5], [5, 6], [0, 3], [0, 4], [6, 5], [6, 6], [0, 5], [0, 6]]
        base = dict(key=dense_openings.canonical([[0, 0]])[0], moves=[[0, 0]], source={})
        invalid = [dict(base, moves=[]), dict(base, moves=[[0, 0], [0, 0]]),
                   dict(base, moves=[[0.0, 0]]), dict(base, key='wrong'), dict(base, winner=0),
                   dict(base, moves=winning, key=dense_openings.canonical(winning)[0])]
        with tempfile.TemporaryDirectory() as run:
            path = Path(run)/'training-starts.json'
            for start in invalid:
                with self.subTest(start=start):
                    path.write_text(json.dumps(dict(schema='hexo-training-starts-v1', starts=[start])))
                    with self.assertRaises(ValueError):
                        dense_selfplay.BookStarts(run, 384, path)

    def test_tactical_import_keeps_training_starts_out_of_evaluation_and_retirement(self):
        source = json.loads((dense_openings.FROZEN/'tactical'/'known-loss-v1.json').read_text())
        case = source['nodes'][0]
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run, book_size=1, book_revisit_fraction=0.)
            normal = opening(book, [(0, 0), (1, 0), (-1, 0)])
            node = opening(book, case['moves'])
            book.tally(pair(node['moves'], 2))
            book.retire(node, 'value', 1.)
            book.import_openings(source, now=2.)
            self.assertEqual((node['status'], node['games'], node['tactical']['winner']), ('tactical', 2, 0))
            self.assertEqual([n['key'] for n in book.training_openings()], [case['key']])
            with unittest.mock.patch.object(dense_openings, 'reach', side_effect=lambda model, positions:
                                            [(1e-20, 1.) if dense_openings.canonical(m)[0] == case['key'] else (1., .5)
                                             for m in positions]):
                book.refresh(Uniform(radius=2), CHAMPION, np.random.default_rng(0), now=3.)
            self.assertEqual((node['champion_value'], node['scored_by']), (1., CHAMPION))
            book.prune()
            book.import_openings(source, now=4.)
            self.assertEqual(book.stats()['tactical_openings'], 1)
            starts = dense_selfplay.BookStarts(run, 384)
            for seed in range(12):
                self.assertEqual(dense_openings.canonical(book.draw(seed))[0], normal['key'])
                metadata, moves = starts.draw(np.random.default_rng(seed))
                self.assertEqual(dense_openings.canonical(moves)[0], case['key'])
                self.assertEqual(metadata['tactical'], {k: case['tactical'][k] for k in ('winner', 'source')})
                self.assertEqual(metadata['ply'], 3)
            # Reimporting the older off-policy source must not restore this case to Elo.
            book.import_openings(dict(source, nodes=[dict(case, status='opening')]))
            self.assertEqual(node['status'], 'tactical')

    def test_imported_pool_survives_low_policy_reach_and_reimport_preserves_retirement(self):
        source = json.loads((dense_openings.FROZEN/'off-policy-107500-p2-ge47p5-v1.json').read_text())
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run, book_size=190, book_revisit_fraction=1.)
            self.assertEqual(book.import_openings(source)['imported'], 190)
            keys = {n['key'] for n in book.openings(off_policy=True)}
            book.refresh(Uniform(radius=2), CHAMPION, np.random.default_rng(0), now=1.)
            self.assertEqual({n['key'] for n in book.openings(off_policy=True)}, keys)
            self.assertTrue(any(n['champion_probability'] < 1e-4 for n in book.openings()))
            self.assertTrue(all(n['challenges'] is None for n in book.openings()))
            node = book.openings()[0]
            book.tally(pair(node['moves'], 1))
            book.import_openings(source)
            self.assertEqual(node['games'], 2)
            book.retire(node, 'value', 2.)
            book.prune()
            book.import_openings(source)
            self.assertEqual((node['status'], node['reason'], len(book.openings(off_policy=True))),
                             ('retired', 'value', 189))

    def test_off_policy_children_skip_probability_but_use_the_value_floor(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run, book_size=1, book_min_prob=.99)
            root = opening(book, [(0, 0), (7, 0), (8, 0)])
            root['off_policy'] = True
            added = book.generate(Uniform(radius=2), CHAMPION, [(root['moves'], 4, None)],
                                  np.random.default_rng(0), 1.)
            self.assertEqual(added, 1)
            child = next(n for n in book.openings() if n['depth'] > 3)
            self.assertTrue(child['off_policy'])
            self.assertLess(child['champion_probability'], .99)
            # The same exemption applies when an origin-generated line happens to pass through an imported root.
            line = root['moves']+[[0, 1], [0, 2]]
            with unittest.mock.patch.object(dense_openings, 'continuations', return_value=([line]*4, [[None]*4]*4)):
                self.assertEqual(book.generate(Uniform(radius=2), CHAMPION, [([(0, 0)], 3, None)],
                                               np.random.default_rng(1), 2.), 1)
            book.settings = replace(book.settings, book_min_p2_value=.6)
            self.assertEqual(book.generate(Uniform(radius=2), CHAMPION, [(root['moves'], 4, None)],
                                          np.random.default_rng(1), 2.), 0)

    def test_import_detaches_existing_challenger_relationships(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run)
            root = opening(book, [(0, 0), (7, 0), (8, 0)])
            rival = opening(book, [(0, 0), (1, 0), (2, 0)])
            child = opening(book, root['moves']+[[0, 1]])
            rejected = opening(book, root['moves']+[[0, 2]])
            book.retire(child, 'probability', 1.)
            book.retire(rejected, 'value', 1.)
            root['challenges'] = rival['key']
            source = dict(schema=dense_openings.SCHEMA, suite='selected', nodes=[dict(root)])
            book.import_openings(source)
            self.assertIsNone(root['challenges'])
            self.assertEqual((child['off_policy'], child['status'], child['reason']), (True, 'opening', None))
            self.assertEqual((rejected['off_policy'], rejected['status'], rejected['reason']), (True, 'retired', 'value'))
            rival['challenges'] = root['key']
            book.import_openings(source)
            self.assertIsNone(rival['challenges'])

    def test_a_first_refresh_fills_the_book_with_the_shortest_distinct_openings(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run, book_size=6)
            result = book.refresh(Uniform(radius=2), CHAMPION, np.random.default_rng(0), now=5.)
            openings = book.openings()
            self.assertEqual((result['openings'], result['added'], result['challengers']), (6, 6, 0))
            self.assertEqual({n['depth'] for n in openings}, {3})
            self.assertEqual(len({n['key'] for n in openings}), 6)
            for n in openings:
                self.assertEqual(n['moves'][0], [0, 0])
                self.assertEqual((n['checkpoint'], n['scored_by'], n['created_at'], n['visit_share']), (CHAMPION, CHAMPION, 5., None))
                self.assertGreaterEqual(n['probability'], 1e-4)
                self.assertEqual(n['champion_value'], .5)
            saved = json.loads(book.path.read_text())
            self.assertEqual((saved['refreshed_by'], saved['refreshed_at']), (CHAMPION, 5.))
            self.assertEqual(result['digest'], book.digest())
            self.assertFalse(book.due(CHAMPION, 5.+3600))
            self.assertTrue(book.due(CHAMPION, 5.+6*3600))
            self.assertTrue(book.due('main/000020', 6.))

    def test_duplicates_extend_by_a_placement(self):
        """Only three positions of two neighbours of the origin exist up to symmetry, so a book of eight neighbour-only
        openings needs openings deeper than three placements."""
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run, book_size=8)
            book.refresh(Uniform(radius=1), CHAMPION, np.random.default_rng(1), now=0.)
            openings = book.openings()
            depths = Counter(n['depth'] for n in openings)
            self.assertEqual((len(openings), len({n['key'] for n in openings})), (8, 8))
            self.assertLessEqual(depths[3], 3)
            self.assertGreater(depths[4]+depths[5], 0)
            self.assertFalse(any(dense_openings.canonical(n['moves'][:d])[0] in {o['key'] for o in openings}
                                 for n in openings for d in range(1, n['depth'])))
            self.assertEqual(book.stats()['depths'], {str(d): c for d, c in sorted(depths.items())})

    def test_refresh_retires_a_nested_parent_and_keeps_its_child(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run, book_size=1, book_revisit_fraction=0.)
            line = [(0, 0), (1, 0), (-1, 0), (0, 1)]
            parent = opening(book, line[:3])
            child = opening(book, line)
            result = book.refresh(Uniform(radius=2), CHAMPION, np.random.default_rng(0), now=1.)
            self.assertEqual((parent['status'], parent['reason'], parent['retired_at']), ('retired', 'nested', 1.))
            self.assertEqual(child['status'], 'opening')
            self.assertEqual((result['retired']['nested'], result['added'], result['openings']), (1, 0, 1))

    def test_refresh_retires_a_parent_extended_during_generation(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run, book_size=2, book_plies=4, book_revisit_fraction=0.)
            line = [(0, 0), (1, 0), (-1, 0), (0, 1)]
            parent = opening(book, line[:3])
            with unittest.mock.patch.object(dense_openings, 'continuations',
                                            lambda model, starts, s, rng, leaf_batch: ([list(line)]*len(starts), [[None]*3]*len(starts))), \
                    unittest.mock.patch.object(dense_openings, 'reach',
                                               lambda model, positions: [(1., .5)]*len(positions)):
                result = book.refresh(None, CHAMPION, np.random.default_rng(0), now=1.)
            self.assertEqual((parent['status'], parent['reason']), ('retired', 'nested'))
            self.assertEqual(book.nodes[dense_openings.canonical(line[:4])[0]]['status'], 'opening')
            self.assertEqual((result['retired']['nested'], result['added']), (1, 1))

    def test_refresh_retires_a_parent_of_an_adopted_opening(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run, book_size=2, book_plies=4, book_revisit_fraction=0.)
            line = [(0, 0), (1, 0), (-1, 0), (0, 1)]
            parent = opening(book, line[:3])
            child = book.add(line, 0.)
            book.tally(pair(line, 1))
            result = book.refresh(Uniform(radius=2), CHAMPION, np.random.default_rng(0), now=1.)
            self.assertEqual((parent['status'], parent['reason']), ('retired', 'nested'))
            self.assertEqual(child['status'], 'opening')
            self.assertEqual(result['retired']['nested'], 1)

    def test_nested_retirement_settles_a_challenger_of_the_parent(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run, book_size=2, book_plies=4, book_revisit_fraction=0.)
            line = [(0, 0), (1, 0), (-1, 0), (0, 1)]
            parent = opening(book, line[:3])
            challenger = opening(book, [(0, 0), (1, 0), (1, -1)])
            challenger['challenges'] = parent['key']
            with unittest.mock.patch.object(dense_openings, 'continuations',
                                            lambda model, starts, s, rng, leaf_batch: ([list(line)]*len(starts), [[None]*3]*len(starts))), \
                    unittest.mock.patch.object(dense_openings, 'reach',
                                               lambda model, positions: [(1., .5)]*len(positions)):
                result = book.refresh(None, CHAMPION, np.random.default_rng(0), now=1.)
            self.assertEqual((parent['status'], parent['reason']), ('retired', 'nested'))
            self.assertIsNone(challenger['challenges'])
            self.assertEqual(result['retired']['nested'], 1)

    def test_skewed_openings_retire_and_a_child_replaces_them(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run, book_size=2, book_revisit_fraction=0.)
            skewed = opening(book, [(0, 0), (1, 0), (1, -1)], (0, 0, 2, 4, 14))
            balanced = opening(book, [(0, 0), (1, 0), (-1, 0)], (0, 4, 12, 4, 0))
            result = book.refresh(Uniform(radius=2), CHAMPION, np.random.default_rng(2), now=1.)
            self.assertEqual((skewed['status'], skewed['reason'], skewed['retired_at']), ('retired', 'skew', 1.))
            self.assertEqual(balanced['status'], 'opening')
            [child] = [n for n in book.openings() if n is not balanced]
            self.assertEqual(child['depth'], 4)
            self.assertEqual(dense_openings.canonical(child['moves'][:3])[0], skewed['key'])
            self.assertEqual((result['retired']['skew'], result['added'], result['openings']), (1, 1, 2))
            # At book_plies a skewed opening retires without a child: a fresh opening replaces it.
            deep = self.book(tempfile.mkdtemp(dir=run), book_size=1, book_plies=3, book_revisit_fraction=0.)
            last = opening(deep, [(0, 0), (1, 0), (1, -1)], (0, 0, 0, 0, 20))
            deep.refresh(Uniform(radius=2), CHAMPION, np.random.default_rng(3), now=1.)
            [fresh] = deep.openings()
            self.assertEqual((last['reason'], fresh['depth']), ('skew', 3))

    def test_short_skew_retires_and_is_replaced(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run, book_size=6, book_revisit_fraction=0.)
            lines = [[(0, 0), (1, 0), p] for p in ((1, -1), (-1, 0), (2, 0), (0, -1), (2, -1), (0, 2))]
            nodes = [opening(book, line) for line in lines]
            lengths = (70, 60, 130, 120, 125, 135)
            for i, node in enumerate(nodes):
                for j in range(7):
                    points = 2 if i in (0, 2) else 1 if i == 1 else 1.5 if j % 2 else .5
                    games = pair(node['moves'], points)
                    for g in games:
                        g['plies'] = lengths[i]
                    book.tally(games)
            result = book.refresh(Uniform(radius=2), CHAMPION, np.random.default_rng(2), now=1.)
            self.assertEqual((nodes[0]['status'], nodes[0]['reason']), ('retired', 'short_skew'))
            self.assertEqual((nodes[1]['status'], nodes[2]['status']), ('opening', 'opening'))
            self.assertEqual(result['retired']['short_skew'], 1)
            self.assertEqual(result['openings'], 6)
            self.assertTrue(any(n['depth'] == 4 and dense_openings.canonical(n['moves'][:3])[0] == nodes[0]['key']
                                for n in book.openings()))

    def test_implausible_openings_retire(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run, book_size=1, book_revisit_fraction=0.)
            far = opening(book, [(0, 0), (5, 0), (6, 0)])
            result = book.refresh(Uniform(radius=2), CHAMPION, np.random.default_rng(0), now=1.)
            self.assertEqual((far['status'], far['reason'], far['scored_by']), ('retired', 'probability', CHAMPION))
            self.assertLess(far['champion_probability'], 1e-4)
            self.assertEqual(far['probability'], 1.)                           # the generator's own stays
            self.assertEqual((result['retired']['probability'], result['openings']), (1, 1))

    def test_challengers_compete_on_balance_and_the_worse_retires(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run, book_size=2, book_revisit_fraction=1., book_min_games=4)
            first = opening(book, [(0, 0), (1, 0), (1, -1)])
            second = opening(book, [(0, 0), (1, 0), (-1, 0)])
            result = book.refresh(Uniform(radius=2), CHAMPION, np.random.default_rng(4), now=1.)
            challengers = [n for n in book.openings() if n['challenges']]
            self.assertEqual((result['openings'], result['challengers'], len(challengers)), (4, 2, 2))
            self.assertEqual({n['challenges'] for n in challengers}, {first['key'], second['key']})
            self.assertTrue(all(n['depth'] == 3 for n in challengers))
            # A revisit never extends a used position: with only three two-neighbour positions (all taken) a challenge
            # at depth three finds nothing, where a fresh opening would extend to depth four.
            tight = self.book(tempfile.mkdtemp(dir=run), book_size=3, book_revisit_fraction=1.)
            tight.refresh(Uniform(radius=1), CHAMPION, np.random.default_rng(0), now=0.)
            self.assertEqual([n['depth'] for n in tight.openings()], [3, 3, 3])
            again = tight.refresh(Uniform(radius=1), 'main/000020', np.random.default_rng(1), now=1.)
            self.assertEqual((again['challengers'], again['added']), (0, 0))
            rival = next(n for n in challengers if n['challenges'] == first['key'])
            twin = next(n for n in challengers if n['challenges'] == second['key'])
            for points in (1.5, 1.5, 1, 1):
                book.tally(pair(first['moves'], points))                       # the incumbent leans toward P1
                book.tally(pair(rival['moves'], 1))
                book.tally(pair(second['moves'], points))                      # a tie: the incumbent stays
                book.tally(pair(twin['moves'], points))
            again = book.refresh(Uniform(radius=2), 'main/000020', np.random.default_rng(5), now=2.)
            self.assertEqual((first['status'], first['reason']), ('retired', 'replaced'))
            self.assertIsNone(rival['challenges'])
            self.assertEqual((second['status'], twin['status'], twin['reason']), ('opening', 'retired', 'replaced'))
            self.assertEqual(again['retired']['replaced'], 2)
            self.assertEqual(sum(n['challenges'] is None for n in book.openings()), 2)      # book_size settled

    def test_generation_passes_implausible_prefixes_for_a_plausible_deeper_one(self):
        """A completed turn sums both placement orders, so a deeper prefix can clear book_min_prob where a shallower
        one does not; generation takes the first prefix that is both unused and plausible."""
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run, book_min_prob=.1)
            line = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
            opening(book, line[:3])                                            # depth three is taken
            scores = {dense_openings.canonical(line[:4])[0]: (1e-3, .5), dense_openings.canonical(line[:5])[0]: (.5, .5)}
            with unittest.mock.patch.object(dense_openings, 'continuations',
                                            lambda model, starts, s, rng, leaf_batch: ([list(line)]*len(starts), [[None]*4]*len(starts))), \
                    unittest.mock.patch.object(dense_openings, 'reach',
                                               lambda model, positions: [scores[dense_openings.canonical(m)[0]] for m in positions]):
                self.assertEqual(book.generate(None, CHAMPION, [([(0, 0)], 3, None)], np.random.default_rng(0), 0.), 1)
            self.assertEqual(sorted(n['depth'] for n in book.openings()), [3, 5])

    def test_generation_skips_a_prefix_of_an_active_opening(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run)
            line = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
            child = opening(book, line[:4])
            with unittest.mock.patch.object(dense_openings, 'continuations',
                                            lambda model, starts, s, rng, leaf_batch: ([list(line)]*len(starts), [[None]*4]*len(starts))), \
                    unittest.mock.patch.object(dense_openings, 'reach',
                                               lambda model, positions: [(1., .5)]*len(positions)):
                self.assertEqual(book.generate(None, CHAMPION, [([(0, 0)], 3, None)], np.random.default_rng(0), 0.), 1)
            self.assertEqual(child['status'], 'opening')
            self.assertEqual(sorted(n['depth'] for n in book.openings()), [4, 5])
            self.assertIsNone(book.nodes[dense_openings.canonical(line[:3])[0]]['status'])

    def test_reports_of_another_suite_are_imported_once_and_refresh_adopts_them(self):
        with tempfile.TemporaryDirectory() as run:
            played = [(0, 0), (1, 0), (-1, 0)]
            games = [dict(g, seed=7) for g in pair(played, 1)]+[dict(g, seed=8) for g in pair(played, 2)]
            report = dict(id='r0', candidate='a', opponent='b', settings=dict(opening_suite='standard-v1'),
                          games=games+[dict(game(played, 0, 0), seed=9)])             # seed 9 is a half pair
            book = self.book(run, book_size=1, book_revisit_fraction=0.)
            self.assertEqual(book.reconcile([report]), 2)
            report['games'] += [dict(g, seed=10) for g in pair(played, 0)]
            self.assertEqual(book.reconcile([report]), 0)                              # other suites: the first time only
            node = book.nodes[dense_openings.canonical(played)[0]]
            self.assertEqual((node['status'], node['pairs']), (None, [0, 0, 1, 0, 1]))
            book.refresh(Uniform(radius=2), CHAMPION, np.random.default_rng(0), now=1.)
            self.assertEqual([n['key'] for n in book.openings()], [node['key']])
            self.assertEqual((node['status'], node['checkpoint']), ('opening', CHAMPION))

    def test_adoption_skips_an_imported_short_skew(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run)
            node = book.add([(0, 0), (1, 0), (-1, 0)], 0.)
            for _ in range(7):
                games = pair(node['moves'], 2)
                for game_record in games:
                    game_record['plies'] = 70
                book.tally(games)
            self.assertEqual(book.adopt(Uniform(radius=2), CHAMPION, 1, 1., short_limit=99), 0)
            self.assertIsNone(node['status'])

    def test_draws_follow_the_weighting(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run, book_weighting='least_played')
            fresh = opening(book, [(0, 0), (1, 0), (-1, 0)])
            played = opening(book, [(0, 0), (1, 0), (1, -1)], (0, 0, 99, 0, 0))
            draws = Counter(dense_openings.canonical(book.draw(seed))[0] for seed in range(2000))
            self.assertGreater(draws[fresh['key']], 20*draws[played['key']])
            uniform = dense_openings.Book(run, settings(book_weighting='uniform'))
            opening(uniform, fresh['moves']), opening(uniform, played['moves'])
            draws = Counter(dense_openings.canonical(uniform.draw(seed))[0] for seed in range(2000))
            self.assertLess(abs(draws[fresh['key']]-1000), 120)
            self.assertNotEqual(uniform.digest(), book.digest())                # same openings, another draw rule
            uniform.save()
            view = dense_openings.Book(run, suite='book')                   # a reader sees the file's own rule
            self.assertEqual((view.data['weighting'], view.digest()), ('uniform', uniform.digest()))
            self.assertEqual(dense_openings.summary(run, [])['books']['book']['digest'], uniform.digest())
            with self.assertRaises(ValueError):
                self.book(tempfile.mkdtemp(dir=run)).draw(1)

    def test_prune_stats_and_graph(self):
        with tempfile.TemporaryDirectory() as run:
            book = self.book(run)
            kept = opening(book, [(0, 0), (1, 0), (-1, 0), (0, 1)], (0, 1, 2, 1, 0))
            idle = opening(book, [(0, 0), (4, 0), (4, 1)])
            played = opening(book, [(0, 0), (2, 0), (2, 1)], (0, 0, 0, 1, 1))
            for node, reason in ((idle, 'probability'), (played, 'skew')):
                book.retire(node, reason, 1.)
            stats = book.stats()
            self.assertEqual((stats['openings'], stats['retired'], stats['depths']),
                         (1, dict(probability=1, value=0, skew=1, short_skew=0, nested=0, replaced=0), {'4': 1}))
            self.assertAlmostEqual(stats['mean_abs_skew'], abs(kept['skew']['elo']))
            self.assertEqual(sum(stats['histogram']['counts']), 1)
            graph = book.graph()
            self.assertIn([dense_openings.canonical(kept['moves'][:3])[0], kept['key']], graph['edges'])
            removed = book.prune()
            self.assertEqual(removed, 2)                                       # idle and its prefix (4, 0)
            self.assertNotIn(idle['key'], book.nodes)
            self.assertIn(played['key'], book.nodes)
            self.assertEqual(len(json.loads(book.path.read_text())['nodes']), len(book.nodes))


class GenerationTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, threads)
        torch.manual_seed(3)
        self.model = dense_selfplay.Model(hexnet.HexNet(TINY), 'tiny', CHAMPION, 'cpu', 64, 256)

    def test_reach_per_turn_equals_the_sum_over_every_play_order(self):
        moves = [(0, 0), (1, 0), (2, -1), (0, 1), (-1, 2), (3, 0), (1, 1)]
        sequences = [o for image in dense_openings.images(moves) for o in orders(image)]
        histories = list(dict.fromkeys(tuple(o[:k]) for o in sequences for k in range(1, len(moves)+1)))
        policy = dict(zip(histories, dense_openings.policy(self.model, histories)))
        brute = sum(math.prod(policy[tuple(o[:k])][0].get(o[k], 0.) for k in range(1, len(o))) for o in sequences)
        [(p, value)] = dense_openings.reach(self.model, [moves])
        self.assertAlmostEqual(p, brute, delta=1e-6*brute)
        self.assertLessEqual(p, 1.)
        self.assertAlmostEqual(value, np.mean([policy[tuple(i)][1] for i in dense_openings.images(moves)]))

    def test_search_and_policy_generation_with_a_tiny_model(self):
        for sims in (2, 0):
            with tempfile.TemporaryDirectory() as run:
                book = dense_openings.Book(run, settings(book_sims=sims, root_samples=2, book_min_prob=0.))
                self.assertEqual(book.refresh(self.model, CHAMPION, np.random.default_rng(sims), now=0.)['added'], 4)
                for n in book.openings():
                    self.assertEqual(dense_openings.canonical(n['moves']), (n['key'], n['moves']))
                    self.assertTrue(3 <= n['depth'] <= 5)
                    self.assertGreater(n['probability'], 0.)
                    self.assertTrue(0 <= n['champion_value'] <= 1)
                    if sims:
                        self.assertTrue(0 < n['visit_share'] <= 1)
                    else:
                        self.assertIsNone(n['visit_share'])

    def test_continuations_sample_visit_counts(self):
        s = settings(book_sims=4, root_samples=4, book_plies=3, book_temperature=1e-3)
        lines, shares = dense_openings.continuations(self.model, [[(0, 0)]]*3+[[(0, 0), (1, 0), (2, 0)]], s,
                                                     np.random.default_rng(0))
        self.assertEqual([len(l) for l in lines], [3, 3, 3, 3])
        self.assertEqual(shares[3], [])
        for share in shares[:3]:
            self.assertEqual(len(share), 2)
            self.assertTrue(all(0 < v <= 1 for v in share))


class FrozenTests(unittest.TestCase):
    def test_standard_v1_is_train_opening_for_as_a_frozen_book(self):
        ring = lambda q, r: max(abs(q), abs(r), abs(q+r))
        cells = [(q, r) for q in range(-3, 4) for r in range(-3, 4) if 0 < ring(q, r) <= 3]
        classes = Counter(dense_openings.canonical([(0, 0), a, b])[0] for a, b in itertools.combinations(cells, 2)
                          if 3 in (ring(*a), ring(*b)))
        with tempfile.TemporaryDirectory() as run:
            book = dense_openings.Book(run, dense_config.EvaluationSettings())
            self.assertTrue(book.frozen)
            self.assertEqual({n['key']: n['weight'] for n in book.openings()}, dict(classes))
            for n in book.openings():
                self.assertEqual(n['weight'], len(dense_openings.images(n['moves'])))
            for seed in range(200):
                self.assertIn(dense_openings.canonical(train.opening_for(seed, True))[0], classes)
            self.assertEqual(book.digest(), '')
            self.assertFalse(book.due(CHAMPION, 0.))
            with self.assertRaises(ValueError):
                book.refresh(Uniform(), CHAMPION, np.random.default_rng(0))
            # Draws follow train.opening_for's distribution: classes in proportion to their unordered cell pairs.
            draws = Counter(dense_openings.canonical(book.draw(seed))[0] for seed in range(4770))
            top = max(classes, key=classes.get)
            self.assertLess(abs(draws[top]-10*classes[top]), 4*math.sqrt(10*classes[top]))
            # Each draw is played in a seed-chosen orientation: every physical image of a class turns up.
            images = {frozenset(map(tuple, m[1:])) for m in map(book.draw, range(4770)) if dense_openings.canonical(m)[0] == top}
            self.assertEqual(len(images), classes[top])
            self.assertFalse(book.path.exists())                                # nothing written before a record
            book.record(pair(book.openings()[0]['moves'], 1), 'r')
            self.assertEqual(json.loads(book.path.read_text())['nodes'][0]['games'], 2)
            self.assertEqual(json.loads((dense_openings.FROZEN/'standard-v1.json').read_text())['nodes'][0]['games'], 0)

    def test_reconcile_counts_each_pair_of_the_own_suite_once(self):
        """A pair the report holds but the book missed (the evaluator stopped between the two writes) is counted on the
        next reconcile; recorded pairs are not counted twice; a frozen book adds no node and skips other suites."""
        with tempfile.TemporaryDirectory() as run:
            book = dense_openings.Book(run, dense_config.EvaluationSettings())
            inside = book.openings()[0]['moves']
            own = dict(id='r1', candidate='a', opponent='b', settings=dict(opening_suite='standard-v1'),
                       games=[dict(g, seed=1) for g in pair(inside, 2)]+[dict(g, seed=2) for g in pair([(0, 0), (7, 0), (8, 0)], 2)])
            other = dict(id='r2', candidate='a', opponent='c', settings=dict(opening_suite='book'),
                         games=[dict(g, seed=1) for g in pair(inside, 2)])
            self.assertEqual(book.reconcile([own, other]), 2)
            self.assertEqual(len(book.nodes), 50)
            root = lambda: book.nodes[dense_openings.canonical([(0, 0)])[0]]['pairs']
            self.assertEqual(root(), [0, 0, 0, 0, 2])
            late = [dict(g, seed=3) for g in pair(inside, 0)]
            own['games'] += late
            book.record(late, 'r1')                                            # written to both: counted once
            own['games'] += [dict(g, seed=4) for g in pair(inside, 1)]         # in the report only
            reopened = dense_openings.Book(run, dense_config.EvaluationSettings())
            self.assertEqual(reopened.reconcile([own, other]), 1)
            self.assertEqual(reopened.nodes[dense_openings.canonical([(0, 0)])[0]]['pairs'], [1, 0, 1, 0, 2])
            self.assertEqual(reopened.data['counted'], {'r1': 4})



class SummaryTests(unittest.TestCase):
    def test_colour_statistics_per_player_and_books(self):
        with tempfile.TemporaryDirectory() as run:
            book = dense_openings.Book(run, settings())
            node = opening(book, [(0, 0), (1, 0), (-1, 0)], (0, 0, 1, 0, 1))
            book.save()
            played = [dict(g, seed=1) for g in pair(node['moves'], 1.5)]
            report = dict(candidate='main/000020', opponent='seal', settings=asdict(settings()), games=played)
            out = dense_openings.summary(run, [report])
            self.assertEqual((out['games'], out['p1_wins'], out['p2_wins'], out['capped']), (2, 1, 0, 1))
            self.assertEqual(out['players']['main/000020'], dict(p1_games=1, p1_wins=1, p2_games=1, p2_wins=0,
                                                                 mean_abs_skew=abs(node['skew']['elo'])))
            self.assertEqual(out['players']['seal']['p2_games'], 1)
            self.assertEqual(set(out['books']), {'book'})
            self.assertEqual(out['books']['book']['openings'], 1)


    def test_reading_books_does_not_load_torch(self):
        code = 'import sys, dense_openings; sys.exit("torch" in sys.modules)'
        self.assertEqual(subprocess.run([sys.executable, '-c', code], cwd=Path(dense_openings.__file__).parent).returncode, 0)


class SettingsTests(unittest.TestCase):
    def test_book_flags_parse_and_validate(self):
        parser = argparse.ArgumentParser()
        dense_config.add_arguments(parser, dense_config.EvaluationSettings, 'eval_')
        args = parser.parse_args(['--eval-opening-suite', 'book', '--eval-book-plies', '7', '--eval-book-min-plies', '4',
                                  '--eval-book-temperature', '2', '--eval-book-sims', '8', '--eval-book-size', '256',
                                  '--eval-book-revisit-fraction', '.5', '--eval-book-refresh-hours', '2.5',
                                  '--eval-book-max-skew', '40', '--eval-book-min-games', '8',
                                  '--eval-book-short-min-games', '9', '--eval-book-short-skew-z', '3',
                                  '--eval-book-short-quantile', '.2', '--eval-book-min-prob', '1e-5',
                                  '--eval-book-weighting', 'least_played'])
        s = dense_config.override(dense_config.EvaluationSettings(), args, 'eval_')
        self.assertEqual((s.opening_suite, s.book_plies, s.book_min_plies, s.book_temperature, s.book_sims, s.book_size,
                          s.book_revisit_fraction, s.book_refresh_hours, s.book_max_skew, s.book_min_games, s.book_min_prob,
                          s.book_weighting), ('book', 7, 4, 2., 8, 256, .5, 2.5, 40., 8, 1e-5, 'least_played'))
        self.assertEqual((s.book_short_min_games, s.book_short_skew_z, s.book_short_quantile), (9, 3., .2))
        dense_openings.check(s)
        d = dense_config.EvaluationSettings()
        self.assertEqual((d.opening_suite, d.book_plies, d.book_min_plies, d.book_temperature, d.book_sims, d.book_size,
                          d.book_revisit_fraction, d.book_refresh_hours, d.book_max_skew, d.book_min_games, d.book_min_prob,
                          d.book_weighting, d.opening_book),
                         ('standard-v1', 5, 3, 1.5, 16, 512, .25, 6., 50., 16, 1e-4, 'uniform', ''))
        self.assertEqual((d.book_short_min_games, d.book_short_skew_z, d.book_short_quantile), (6, 2.5, .25))
        dense_openings.check(d)
        self.assertEqual(dense_openings.suites(), ('book', 'off-policy-107500-p2-ge47p5-v1', 'standard-v1'))
        for bad in (dict(opening_suite='mixed-v1'), dict(opening_book='abc'), dict(book_plies=0), dict(book_plies=256),
                    dict(book_min_plies=6), dict(book_min_plies=1), dict(book_plies=11), dict(book_temperature=0.), dict(book_sims=-1),
                    dict(book_size=0), dict(book_min_games=0), dict(book_short_min_games=0),
                    dict(book_short_skew_z=-1.), dict(book_short_quantile=1.5),
                    dict(book_revisit_fraction=1.5), dict(book_refresh_hours=0.),
                    dict(book_min_prob=1.), dict(book_max_skew=-1.), dict(book_weighting='other')):
            with self.assertRaises(ValueError, msg=bad):
                dense_openings.check(replace(d, **bad))
        data = asdict(dense_config.RunConfig())
        data['evaluation'] = {k: v for k, v in data['evaluation'].items() if not k.startswith('book_') and k != 'opening_book'}
        self.assertEqual(dense_config.from_dict(data).evaluation, dense_config.EvaluationSettings())


class CommandLineTests(unittest.TestCase):
    def test_refresh_stats_and_prune(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            config = dense_config.RunConfig(device='cpu', model=dense_config.ModelSettings(**{k: getattr(TINY, k) for k in (
                'blocks', 'channels', 'pool_every', 'line_length', 'value_hidden', 'head_channels')}))
            dense_config.save(run, config)
            path = run/'checkpoints'/'main'/'000010'
            path.mkdir(parents=True)
            hexnet.save_model(path/'ema.pt', hexnet.HexNet(TINY))
            (run/'champion.json').write_text(json.dumps(dict(checkpoint=CHAMPION)))

            def cli(*args):
                out = io.StringIO()
                with unittest.mock.patch('sys.argv', ['dense_openings.py', *args, '--run', str(run)]), contextlib.redirect_stdout(out):
                    dense_openings.main()
                return json.loads(out.getvalue())
            refreshed = cli('refresh', '--eval-book-size', '3', '--eval-book-sims', '0', '--eval-book-min-prob', '0')
            self.assertEqual((refreshed['openings'], refreshed['added']), (3, 3))
            self.assertEqual(cli('stats', '--eval-book-size', '3')['openings'], 3)
            self.assertEqual(len(cli('stats', '--nodes')['stats']['depths']), 1)
            self.assertEqual(cli('prune')['removed'], 0)
            self.assertEqual(cli('stats', '--suite', 'standard-v1')['openings'], 47)

    def test_stamp_gives_legacy_and_archived_reports_distinct_ids_once(self):
        """An archived report and its pairing's current report.json can hold the same games (a pairing reopened under
        another protocol restarts its pair numbering); each gets its own id, so reconcile counts both."""
        with tempfile.TemporaryDirectory() as run:
            folder = Path(run)/'evaluations'/'a-vs-b'
            folder.mkdir(parents=True)
            games = [dict(g, seed=1) for g in pair([(0, 0), (1, 0), (-1, 0)], 2)]
            for name in ('report.json', 'report-5.json'):
                (folder/name).write_text(json.dumps(dict(candidate='a', opponent='b', settings=dict(opening_suite='book'),
                                                         games=games)))
            first = dense_openings.stamp(run)
            self.assertEqual(len({r['id'] for r in first}), 2)
            self.assertEqual([r['id'] for r in dense_openings.stamp(run)], [r['id'] for r in first])
            book = dense_openings.Book(run, settings())
            self.assertEqual(book.reconcile(first), 2)

class Crash(Exception):
    """Stops a scripted pool mid-session, as a killed process would."""


class EvaluatorBookTests(unittest.TestCase):
    """dense_eval.Evaluator with opening books on a CPU run of TINY checkpoints and scripted games."""

    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, threads)
        torch.manual_seed(11)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)

    def start(self, **evaluation):
        values = dict(games=2, pool_games=2, sims=2, root_samples=2, max_plies=12, anchor_games=0, sprt_max_games=8,
                      sprt_elo1=400., extra_opponents=0, decision='sprt', sprt_min_games=2, idle_rematch=False,
                      idle_fill=False, opening_suite='book', book_size=4, book_sims=0, book_min_prob=0.)
        config = dense_config.RunConfig(
            device='cpu', model=dense_config.ModelSettings(**{k: getattr(TINY, k) for k in (
                'blocks', 'channels', 'pool_every', 'line_length', 'value_hidden', 'head_channels')}),
            actor=dense_config.ActorSettings(leaf_batch=64, cache_positions=256),
            evaluation=dense_config.EvaluationSettings(**{**values, **evaluation}))
        if not (self.run/'config.json').exists():
            dense_config.save(self.run, config)
        return dense_eval.Evaluator(self.run, config, config.evaluation, dense_eval.Pacer(1.))

    def export(self, *steps):
        for step in steps:
            path = self.run/'checkpoints'/'main'/f'{step:06d}'
            path.mkdir(parents=True)
            hexnet.save_model(path/'ema.pt', hexnet.HexNet(TINY))
            (path/'manifest.json').write_text(json.dumps(dict(variant='main', step=step, created_at=float(step))))

    def saved(self, name='openings.json'):
        return json.loads((self.run/name).read_text())

    def test_book_event_reports_nested_retirements(self):
        book = dense_openings.Book(self.run, settings(book_size=1, book_revisit_fraction=0.))
        line = [(0, 0), (1, 0), (-1, 0), (0, 1)]
        opening(book, line[:3])
        opening(book, line)
        book.save()
        self.export(10)
        evaluator = self.start(book_size=1, book_revisit_fraction=0.)
        evaluator.step()
        evaluator.refresh_openings()
        events = [json.loads(line) for line in (self.run/'events.jsonl').read_text().splitlines()]
        [event] = [e for e in events if e['kind'] == 'book']
        self.assertEqual(event['retired']['nested'], 1)
        self.assertIn('1 nested', event['message'])

    def test_games_draw_openings_and_write_their_results_to_every_node_passed(self):
        book = dense_openings.Book(self.run, settings())
        drawn = [opening(book, [(0, 0), (1, 0), (-1, 0)]), opening(book, [(0, 0), (1, 0), (1, -1), (2, 0)])]
        book.retire(opening(book, [(0, 0), (3, 0), (2, 1)]), 'skew', 0.)
        book.data.update(refreshed_by=CHAMPION, refreshed_at=time.time(), imported=True)
        book.save()
        self.export(10)
        evaluator = self.start()
        digest = evaluator.settings.opening_book
        self.assertEqual(digest, book.digest())
        self.assertTrue(evaluator.step())                                   # the first champion, unopposed
        self.export(20)
        with unittest.mock.patch.object(dense_eval, 'Pool', scripted(winner=lambda r: 0)):   # P1 always wins
            self.assertTrue(evaluator.step())
        report = json.loads(dense_eval.report_path(self.run, 'main/000020', CHAMPION).read_text())
        self.assertEqual(report['settings']['opening_book'], digest)       # not due: same champion, fresh refresh
        games = report['games']
        self.assertGreaterEqual(len(games), 2)
        self.assertLessEqual({dense_openings.canonical(g['opening'])[0] for g in games}, {n['key'] for n in drawn})
        nodes = {n['key']: n for n in self.saved()['nodes']}
        self.assertEqual(sum(nodes[n['key']]['games'] for n in drawn), len(games))
        self.assertEqual(nodes[dense_openings.canonical([(0, 0)])[0]]['p1_wins'], len(games))
        self.assertEqual(nodes[dense_openings.canonical([(0, 0), (1, 0)])[0]]['pairs'][4], len(games)//2)
        self.assertEqual(nodes[dense_openings.canonical([(0, 0), (3, 0), (2, 1)])[0]]['games'], 0)
        league = json.loads((self.run/'league.json').read_text())['openings']
        self.assertEqual((league['games'], league['p1_wins'], league['p2_wins']), (len(games), len(games), 0))
        self.assertEqual((league['books']['book']['openings'], league['books']['book']['retired']['skew']), (2, 1))
        seat = league['players']['main/000020']
        self.assertEqual((seat['p1_games']+seat['p2_games'], seat['p1_wins']), (len(games), seat['p1_games']))
        other = self.start(book_weighting='least_played')                 # another draw rule than config.json's
        self.assertNotEqual(other.settings.opening_book, digest)
        dense_eval.write_league(self.run, other.league, other.config)
        published = json.loads((self.run/'league.json').read_text())['openings']['books']['book']['digest']
        self.assertEqual(published, other.settings.opening_book)
    def test_a_promotion_refreshes_the_book_before_the_next_candidate(self):
        self.export(10)
        evaluator = self.start(sprt_max_games=40)
        self.assertEqual(evaluator.settings.opening_book, dense_openings.Book(self.run, settings()).digest())
        self.assertTrue(evaluator.step())                                   # the first champion, unopposed
        self.export(20)
        with unittest.mock.patch.object(dense_eval, 'Pool', scripted()):   # the candidate wins every game
            self.assertTrue(evaluator.step())                               # refresh by 10, then rate 20
        first = self.saved()
        self.assertEqual((first['refreshed_by'], sum(n['status'] == 'opening' for n in first['nodes'])), (CHAMPION, 4))
        report = dense_eval.report_path(self.run, 'main/000020', CHAMPION)
        state = json.loads(report.read_text())['settings']['opening_book']
        self.assertEqual(state, dense_openings.Book(self.run, settings()).digest())
        self.assertEqual(json.loads((self.run/'league.json').read_text())['champion'], 'main/000020')
        self.export(30)
        with unittest.mock.patch.object(dense_eval, 'Pool', scripted()):
            self.assertTrue(evaluator.step())                               # refresh by 20, then rate 30
        second = dense_openings.Book(self.run, settings())
        self.assertEqual(second.data['refreshed_by'], 'main/000020')
        self.assertEqual(sum(n['challenges'] is not None for n in second.openings()), 1)   # a quarter of four challenged
        later = json.loads(dense_eval.report_path(self.run, 'main/000030', 'main/000020').read_text())
        self.assertEqual(later['settings']['opening_book'], second.digest())
        self.assertNotEqual(second.digest(), state)
        self.assertEqual(evaluator.games('main/000020', CHAMPION), [])      # played under the earlier state
        events = [json.loads(line) for line in (self.run/'events.jsonl').read_text().splitlines()]
        self.assertEqual([e['checkpoint'] for e in events if e['kind'] == 'book'], [CHAMPION, 'main/000020'])

    def test_a_champion_crowned_on_review_refreshes_the_book_before_any_game(self):
        self.export(10)
        evaluator = self.start()
        evaluator.step()                                                    # the first champion, unopposed
        self.export(20)
        with unittest.mock.patch.object(dense_eval, 'Pool', scripted(winner=lambda r: -1)):
            evaluator.step()                                                # refresh by 10, 20 rated, not promoted
        self.assertEqual((self.saved()['refreshed_by'], json.loads((self.run/'league.json').read_text())['champion']),
                         (CHAMPION, CHAMPION))
        restarted = self.start()
        with unittest.mock.patch.object(restarted, 'review', lambda: restarted.promote('main/000020', CHAMPION)):
            self.assertFalse(restarted.step())                              # nothing else to play
        self.assertEqual(self.saved()['refreshed_by'], 'main/000020')
        self.assertEqual(restarted.settings.opening_book, dense_openings.Book(self.run, restarted.settings).digest())

    def test_a_timed_refresh_waits_for_a_resumed_variant_trial(self):
        settings = dict(decision='posterior', sprt_max_games=8, sprt_min_games=4, promote_confidence=.999999)
        self.export(10)
        evaluator = self.start(**settings)
        evaluator.step()                                                    # the first champion, unopposed
        variant = f'{CHAMPION}@x'
        dense_eval.register(self.run, CHAMPION, 'x', dict(sims=1))

        def crash(pool, steps):
            if steps == 3:
                raise Crash()
        with unittest.mock.patch.object(dense_eval, 'Pool', scripted(winner=lambda r: -1, hook=crash)), self.assertRaises(Crash):
            evaluator.step()                                                # refresh by 10, then a partial trial
        played = len(evaluator.games(variant, CHAMPION))
        self.assertGreater(played, 0)
        state = self.saved()
        state['refreshed_at'] -= 7*3600                                     # past book_refresh_hours
        (self.run/'openings.json').write_text(json.dumps(state))
        restarted = self.start(**settings)
        with unittest.mock.patch.object(dense_eval, 'Pool', scripted(winner=lambda r: -1)):
            self.assertTrue(restarted.step())                               # the trial resumes under the same book
        self.assertEqual(self.saved()['refreshed_at'], state['refreshed_at'])
        report = json.loads(dense_eval.report_path(self.run, variant, CHAMPION).read_text())
        self.assertEqual(len(report['games']), 8)
        self.assertEqual(list(dense_eval.report_path(self.run, variant, CHAMPION).parent.glob('report-*.json')), [])
        restarted.step()
        self.assertGreater(self.saved()['refreshed_at'], state['refreshed_at'])

    def test_a_timed_refresh_waits_for_a_resumed_candidate(self):
        self.export(10)
        evaluator = self.start(sprt_max_games=4)
        evaluator.step()
        self.export(20)

        def crash(pool, steps):
            if steps == 3:
                raise Crash()
        with unittest.mock.patch.object(dense_eval, 'Pool', scripted(winner=lambda r: -1, hook=crash)), self.assertRaises(Crash):
            evaluator.step()
        state = self.saved()
        state['refreshed_at'] -= 7*3600                                     # past book_refresh_hours
        (self.run/'openings.json').write_text(json.dumps(state))
        evaluator = self.start(sprt_max_games=4)
        with unittest.mock.patch.object(dense_eval, 'Pool', scripted(winner=lambda r: -1)):
            self.assertTrue(evaluator.step())                               # resumes 20 under the same book
        self.assertEqual(len(json.loads(dense_eval.report_path(self.run, 'main/000020', CHAMPION).read_text())['games']), 4)
        self.assertEqual(self.saved()['refreshed_at'], state['refreshed_at'])
        evaluator.step()
        self.assertGreater(self.saved()['refreshed_at'], state['refreshed_at'])

    def test_a_pair_the_book_missed_before_a_stop_is_counted_on_restart(self):
        self.export(10)
        evaluator = self.start(sprt_max_games=4)
        evaluator.step()
        self.export(20)
        with unittest.mock.patch.object(dense_eval, 'Pool', scripted(winner=lambda r: 0)), \
                unittest.mock.patch.object(dense_openings.Book, 'record', side_effect=Crash):
            with self.assertRaises(Crash):                                  # stopped after the report write
                evaluator.step()
        report = json.loads(dense_eval.report_path(self.run, 'main/000020', CHAMPION).read_text())
        self.assertEqual((len(report['games']), self.saved()['counted'].get(report['id'], 0)), (2, 0))
        published = json.loads((self.run/'league.json').read_text())['updated_at']
        restarted = self.start(sprt_max_games=4)
        root = lambda: restarted.openings.nodes[dense_openings.canonical([(0, 0)])[0]]
        self.assertEqual((root()['games'], root()['pairs'][4]), (2, 1))
        self.assertGreater(json.loads((self.run/'league.json').read_text())['updated_at'], published)    # republished
        with unittest.mock.patch.object(dense_eval, 'Pool', scripted(winner=lambda r: 0)):
            restarted.step()                                                # resumes the report and keeps its id
        report = json.loads(dense_eval.report_path(self.run, 'main/000020', CHAMPION).read_text())
        self.assertEqual((len(report['games']), self.saved()['counted'][report['id']], root()['games']), (4, 2, 4))

    def test_reports_archived_on_a_protocol_change_stay_in_the_pooled_league(self):
        self.export(10)
        evaluator = self.start(opening_suite='standard-v1')
        evaluator.step()
        self.export(20)
        with unittest.mock.patch.object(dense_eval, 'Pool', scripted()):
            evaluator.step()
        path = dense_eval.report_path(self.run, 'main/000020', CHAMPION)
        report = json.loads(path.read_text())
        report['settings']['sims'] = 99                                     # played under another protocol
        path.write_text(json.dumps(report))
        evaluator.open('main/000020', CHAMPION)
        self.assertEqual(len(list(path.parent.glob('report-*.json'))), 1)
        dense_eval.write_league(self.run, evaluator.league, evaluator.config)
        league = json.loads((self.run/'league.json').read_text())
        self.assertEqual(league['matrix']['main/000020'][CHAMPION]['games'], len(report['games']))
        self.assertIsNotNone(next(c for c in league['checkpoints'] if c['id'] == 'main/000020')['elo'])

    @slow
    @needs_seal
    def test_a_seal_anchor_owed_across_a_protocol_change_is_played_under_the_new_one(self):
        """The champion's Seal games count toward its anchor under every protocol; an anchor still owed after a
        change (such as a book refresh) archives the old report and continues under the new protocol."""
        self.export(10)
        evaluator = self.start(opening_suite='standard-v1', anchor_games=4, anchor_target_halfwidth=0.)
        with unittest.mock.patch.object(dense_eval, 'Pool', scripted()):
            evaluator.step()                                                # the first champion, unopposed
            self.assertEqual(evaluator.anchor()[3], 4)
            evaluator.session(lambda: {} if len(evaluator.games(CHAMPION, 'seal')) >= 2 else {(CHAMPION, 'seal', 'anchor'): 2}, 2)
        path = dense_eval.report_path(self.run, CHAMPION, 'seal')
        report = json.loads(path.read_text())
        report['settings']['sims'] = 99                                     # now another protocol's report
        path.write_text(json.dumps(report))
        self.assertEqual(evaluator.anchor()[3], 2)                          # its games still count
        with unittest.mock.patch.object(dense_eval, 'Pool', scripted()):
            self.assertTrue(evaluator.step())
        self.assertIsNone(evaluator.anchor())
        self.assertEqual(len(json.loads(path.read_text())['games']), 2)     # a new report under the current protocol
        self.assertEqual(len(list(path.parent.glob('report-*.json'))), 1)
        seal = json.loads((self.run/'league.json').read_text())['anchors']['seal']
        self.assertEqual((seal['games'], [m['checkpoint'] for m in seal['matches']]), (4, [CHAMPION]))   # one entry, summed
        self.assertEqual((seal['matches'][0]['games'], seal['matches'][0]['wins']), (4, 4))
        self.assertAlmostEqual(seal['latest_delta'], 400*math.log10(4.5/.5))
    def test_a_reign_begun_before_pooling_moves_its_archives_into_the_baseline_once(self):
        self.export(10)
        evaluator = self.start(opening_suite='standard-v1', anchor_games=4, anchor_target_halfwidth=0.)
        evaluator.step()                                                    # the first champion, unopposed
        folder = dense_eval.report_path(self.run, CHAMPION, 'seal').parent
        folder.mkdir(parents=True)
        played = dense_openings.Book(self.run, evaluator.settings).openings()[0]['moves']
        report = lambda n, sims: dense_eval.make_report(CHAMPION, 'seal', [dict(g, seed=k, pair=k) for k in range(n)
                                                                           for g in pair(played, 2)], {CHAMPION: 'c'*64},
                                                        replace(evaluator.settings, sims=sims))
        (folder/'report-1-old.json').write_text(json.dumps(report(10, 99)))  # archived before this reign
        (folder/'report.json').write_text(json.dumps(report(1, evaluator.settings.sims)))
        league = json.loads((self.run/'league.json').read_text())
        league.pop('reign_pooled')
        (self.run/'league.json').write_text(json.dumps(dict(league, reign_games=2)))   # counted on report.json alone
        restarted = self.start(opening_suite='standard-v1', anchor_games=4, anchor_target_halfwidth=0.)
        self.assertEqual((restarted.league['reign_games'], restarted.league['reign_pooled']), (22, True))
        self.assertEqual(json.loads((self.run/'league.json').read_text())['reign_games'], 22)
        self.assertEqual(restarted.anchor()[3], 4)                          # the archive's 20 games do not count
        (folder/'report-2-new.json').write_text(json.dumps(report(2, 98)))  # archived during the reign
        (folder/'report.json').unlink()                                     # a book change moved report.json aside
        self.assertEqual(self.start(opening_suite='standard-v1', anchor_games=4, anchor_target_halfwidth=0.).anchor()[3], 2)
        # A legacy baseline counted on a report archived during the reign: its prefix is not counted twice.
        league = json.loads((self.run/'league.json').read_text())
        league.pop('reign_pooled')
        (self.run/'league.json').write_text(json.dumps(dict(league, reign_games=20)))
        restarted = self.start(opening_suite='standard-v1', anchor_games=4, anchor_target_halfwidth=0.)
        self.assertEqual(restarted.league['reign_games'], 24)                # capped at all 24 Seal games
        self.assertEqual(restarted.anchor()[3], 4)

    def test_archives_of_one_pairing_never_overwrite_each_other(self):
        self.export(10)
        evaluator = self.start(opening_suite='standard-v1')
        path = dense_eval.report_path(self.run, CHAMPION, 'seal')
        path.parent.mkdir(parents=True)
        for sims in (97, 98):                                               # two archives created in the same second
            report = dense_eval.make_report(CHAMPION, 'seal', [dict(g, seed=5, pair=0) for g in pair(dense_openings.Book(
                self.run, evaluator.settings).openings()[0]['moves'], 2)], {CHAMPION: 'c'*64}, replace(evaluator.settings, sims=sims))
            path.write_text(json.dumps(dict(report, created_at=1000.)))
            evaluator.open(CHAMPION, 'seal')
            evaluator.book.clear()
        self.assertEqual(len(list(path.parent.glob('report-1000-*.json'))), 2)
        # An archive whose protocol matches again stays out of the decision inputs but pools into the league.
        self.assertEqual([r['settings']['sims'] for r in dense_eval.load_reports(self.run, replace(evaluator.settings, sims=97))], [])
        self.assertEqual(sorted(r['settings']['sims'] for r in dense_eval.load_reports(self.run)), [97, 98])

    def test_calibration_keeps_an_archive_that_matches_the_protocol_again(self):
        """A verdict decided on a report later archived (its protocol changed and was restored) still counts: the
        archive is matched by its prefix digest, and the pairing's new report.json is a later comparison."""
        s = dense_config.EvaluationSettings()
        games = lambda wins, offset=0: [dict(pair=offset+k, seed=offset+k, challenger_color=c, winner=c if w else 1-c, plies=9,
                                             opening=[[0, 0]]) for k, w in enumerate(wins) for c in (0, 1)]
        shas = {f'main/{k:06d}': 'c'*64 for k in (10, 20, 30, 40)}
        archive = dense_eval.make_report('main/000020', 'main/000010', games([1, 1, 0, 1]*2), shas, s)
        current = dense_eval.make_report('main/000020', 'main/000010', games([0, 1], 50), shas, s)
        later = [dense_eval.make_report('main/000030', 'main/000020', games([1, 0]*2), shas, s),
                 dense_eval.make_report('main/000020', 'main/000040', games([1, 0]*2), shas, s)]
        entry = lambda step: dict(id=f'main/{step:06d}', variant='main', step=step, elo=0.)
        snapshot = dict(opponent='main/000010', protocol={k: getattr(s, k) for k in dense_eval.PROTOCOL}, matchup_prior=30.,
                        reports={'main-000020-vs-main-000010': dict(games=16, digest=dense_eval.games_digest(archive['games']))})
        league = dict(checkpoints=[entry(10), dict(entry(20), verdict=dict(snapshot, model=dense_eval.MODEL, delta=10., delta_sd=40.)), entry(30), entry(40)])
        self.assertEqual(dense_eval.calibration(league, [archive, current]+later)['count'], 1)
        self.assertEqual(dense_eval.calibration(league, [current]+later)['count'], 0)       # the decided games are gone
        # Archives present at the verdict (listed as earlier) are neither later comparisons nor evidence now.
        league['checkpoints'][1]['verdict']['earlier'] = [later[0]['id'], later[1]['id']]
        self.assertEqual(dense_eval.calibration(league, [archive, current]+later)['count'], 0)
    def test_the_standard_suite_is_a_frozen_book_with_its_statistics_in_the_run(self):
        self.export(10)
        played = dense_openings.Book(self.run, dense_config.EvaluationSettings()).openings()[0]['moves']
        old = dense_eval.make_report(CHAMPION, 'seal', [dict(g, seed=5, pair=0) for g in pair(played, 2)], {CHAMPION: 'c'*64},
                                     dense_config.EvaluationSettings(max_plies=12, sims=2, root_samples=2))
        old['settings'].pop('opening_book')
        dense_eval.report_path(self.run, CHAMPION, 'seal').parent.mkdir(parents=True)
        dense_eval.report_path(self.run, CHAMPION, 'seal').write_text(json.dumps(old))
        evaluator = self.start(opening_suite='standard-v1')
        self.assertEqual(evaluator.settings.opening_book, '')
        self.assertTrue(dense_eval.same_protocol(old, evaluator.settings))   # written before opening_book existed
        counted = self.saved('openings-standard-v1.json')
        self.assertEqual(counted['counted'], {dense_openings.report_id(old): 1})
        self.assertEqual(next(n for n in counted['nodes'] if n['depth'] == 1)['pairs'], [0, 0, 0, 0, 1])
        self.assertTrue(evaluator.step())
        self.export(20)
        with unittest.mock.patch.object(dense_eval, 'Pool', scripted()):
            self.assertTrue(evaluator.step())
        games = json.loads(dense_eval.report_path(self.run, 'main/000020', CHAMPION).read_text())['games']
        keys = {n['key'] for n in dense_openings.Book(self.run, dense_config.EvaluationSettings()).openings()}
        self.assertLessEqual({dense_openings.canonical(g['opening'])[0] for g in games}, keys)
        self.assertEqual(next(n for n in self.saved('openings-standard-v1.json')['nodes'] if n['depth'] == 1)['games'],
                         2+len(games))
        self.assertFalse((self.run/'openings.json').exists())
        graph = dashboard.openings(self.run)
        self.assertEqual(set(graph), {'standard-v1'})
        self.assertEqual(graph['standard-v1']['stats']['openings'], 47)
        self.assertIn([dense_openings.canonical([(0, 0)])[0], dense_openings.canonical(played[:2])[0]], graph['standard-v1']['edges'])


if __name__ == '__main__':
    unittest.main()
