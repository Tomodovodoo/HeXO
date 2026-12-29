"""The search of whole turns, with a made-up network."""
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import native_dense
import neural_search
from hexo import Game
from turn_search import TurnSearch, ladder


class Answer:
    """What a network launch hands back: priors that like the neighbourhood of stones and values without a pattern."""
    event = None

    def __init__(self, rows):
        self.rows = rows

    def collect(self):
        for index, (side, count) in enumerate(self.rows.groups):
            height, width = (side, side) if isinstance(side, int) else side
            planes = np.zeros((count, 8, height, width), np.uint8)
            self.rows.pack(index, planes)
            stones = (planes[:, 0] | planes[:, 1]).astype(np.float32)
            near = sum(np.roll(stones, (dy, dx), (1, 2)) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
            seed = planes[:, 0].reshape(count, -1).argmax(1)*31+planes[:, 1].reshape(count, -1).sum(1)*7
            out = np.empty((count, height*width+2), np.float32)
            out[:, :-2] = near.reshape(count, -1)+np.sin(np.arange(height*width)+seed[:, None])
            out[:, -2], out[:, -1] = -3, np.sin(seed)
            self.rows.decode(index, 0, out)
        return self.rows

    def close(self):
        pass


# X has four in a row and it is O's turn: only turns that touch each of the three windows with room for six hold.
FOUR = [(0, 0), (0, 6), (3, 5), (1, 0), (2, 0), (0, 7), (4, 6), (3, 0), (8, 3)]


class TurnSearchTests(unittest.TestCase):
    def setUp(self):
        patched = patch.object(native_dense, 'submit', lambda evaluator, rows: Answer(rows))
        patched.start()
        self.addCleanup(patched.stop)

    def search(self, history, **limits):
        evaluator = SimpleNamespace(model_version='made up', max_batch=64, flat=None)
        search = TurnSearch(evaluator, 'made up', history, threads=3, graphs=8, finalists=3)
        self.addCleanup(search.close)
        game = Game(history)
        self.addCleanup(game.close)
        return search, search.search(history, game.player, game.remaining, **limits)

    def test_half_of_the_turns_climb_each_time(self):
        self.assertEqual(ladder(72, 6), [72, 36, 18, 9, 6])
        self.assertEqual(ladder(4, 6), [4])

    def test_a_turn_costs_about_the_simulations_it_may(self):
        search, found = self.search([(0, 0)], simulations=3000)
        self.assertEqual(len(found.stones), 2)
        self.assertTrue(3000 <= found.spent < 3600, found.spent)
        rungs = [sum(turn.rung >= rung for turn in found.turns) for rung in range(4)]
        self.assertTrue(rungs[0] > rungs[1] > rungs[2] >= 3, rungs)
        # The next turn goes on with the same graphs.
        history = [(0, 0), *map(tuple, found.stones), (1, 2), (2, 1)]
        game = Game(history)
        self.addCleanup(game.close)
        later = search.search(history, game.player, game.remaining, simulations=1500)
        self.assertEqual(len(later.stones), 2)
        for stone in later.stones:
            game.play(*stone)

    def test_the_only_move_takes_no_time(self):
        started = time.monotonic()
        _, found = self.search([], end=started+30)
        self.assertEqual((found.stones, found.exact_winner), ([[0, 0]], -1))
        self.assertLess(time.monotonic()-started, 5)

    def test_the_clock_ends_a_turn(self):
        started = time.monotonic()
        _, found = self.search([(0, 0), (1, 1), (2, 1)], end=started+.6)
        self.assertLess(time.monotonic()-started, 1.5)
        self.assertEqual(len(found.stones), 2)
        cancelled = threading.Event()
        cancelled.set()
        _, found = self.search([(0, 0), (1, 1), (2, 1)], end=time.monotonic()+60, stopped=lambda race: cancelled.is_set())
        self.assertIsNone(found.stones)

    def test_a_win_on_the_spot_and_the_last_stone_of_a_turn(self):
        for history in ([*FOUR, (0, 8), (4, 7)], [*FOUR, (0, 8), (4, 7), (4, 0)]):
            _, found = self.search(history, simulations=500)
            game = Game(history)
            side = game.player
            self.assertEqual((found.exact_winner, len(found.stones), found.plies), (side, game.remaining, game.remaining))
            for stone in found.stones:
                game.play(*stone)
            self.assertEqual(game.winner, side)
            game.close()
        _, found = self.search([*FOUR, (-1, 0)], simulations=800)    # O has blocked with one stone and has one left
        self.assertIn(found.stones, ([[4, 0]], [[5, 0]]))

    def test_a_forced_win_knows_its_length(self):
        # X makes two open fours out of two threes; O can block one of them.
        _, found = self.search([(0, 0), (-5, 3), (6, -2), (1, 0), (2, 0), (-5, 8), (6, 4), (0, 5), (1, 5), (8, 1), (-3, -4),
                                (2, 5), (-8, 1), (4, -6), (7, -7)], simulations=2000)
        self.assertEqual((found.exact_winner, found.plies, found.value), (0, 6, 1.))
        self.assertEqual({r for _, r in found.stones}, {0, 5})

    def test_the_solver_takes_turns_out_of_the_race_and_finds_the_win(self):
        history, solve = [(0, 0), (1, 1), (2, 1)], neural_search.threats
        nothing = neural_search.Threats(-1, 0, [], 0, [], 1)
        _, before = self.search(history, simulations=3000)
        poisoned = {tuple(stone) for stone in before.stones}

        def loses(stones, attack=0, threat=0, defence=0):
            """The opponent wins after every turn with one of these stones."""
            if len(stones) == 5 and poisoned & set(map(tuple, stones[3:])):
                return nothing._replace(winner=1, plies=10)
            return nothing

        with patch.object(neural_search, 'threats', loses):
            _, after = self.search(history, simulations=3000)
        self.assertFalse(poisoned & set(map(tuple, after.stones)))
        self.assertTrue(all(turn.distance == 12 and poisoned & set(map(tuple, turn.stones)) for turn in after.lost))

        def threatened(stones, attack=0, threat=0, defence=0):
            return nothing._replace(refuted=8, keep=[[-1, 2]]) if len(stones) == 3 else nothing

        with patch.object(neural_search, 'threats', threatened):
            _, after = self.search(history, simulations=3000)
        self.assertIn([-1, 2], after.stones)

        def wins(stones, attack=0, threat=0, defence=0):
            return nothing._replace(winner=0, plies=18, turn=[[3, 3], [4, 4]]) if len(stones) == 3 else solve(stones, attack)

        with patch.object(neural_search, 'threats', wins):
            _, after = self.search(history, end=time.monotonic()+20)
        self.assertEqual((after.stones, after.exact_winner, after.plies), ([[3, 3], [4, 4]], 0, 18))

    def test_a_cap_and_a_clock_hold_together(self):
        started = time.monotonic()
        _, found = self.search([(0, 0), (1, 1), (2, 1)], end=started+60, simulations=1500)
        self.assertTrue(1500 <= found.spent < 2100, found.spent)
        _, found = self.search([(0, 0), (1, 1), (2, 1)], end=time.monotonic()+.4, simulations=10**9)
        self.assertLess(time.monotonic()-started, 30)
        self.assertEqual(len(found.stones), 2)

    def test_the_turns_that_lose_drop_out(self):
        _, found = self.search(FOUR, simulations=2000)
        blocked = {q for q, r in found.stones if r == 0}
        self.assertTrue(blocked & {-2, -1} and blocked & {-1, 4} and blocked & {4, 5}, found.stones)

    def test_a_lost_position_has_no_turn(self):
        history = [*FOUR[:-1], (3, 1), (-1, 0), (5, 0), (0, 1), (1, 1), (9, 0), (9, 1), (2, 1), (0, 2), (-7, 0), (-7, 1),
                   (1, 2), (2, 2)]
        _, found = self.search(history, simulations=500)
        game = Game(history)
        self.addCleanup(game.close)
        self.assertEqual((found.stones, found.exact_winner), (None, 1-game.player))


if __name__ == '__main__':
    unittest.main()
