"""The Elo history: its fit finds known strengths, and the committed pictures and table are those of its data."""
import re
import unittest

import numpy as np

from tools import elo_history


class EloHistory(unittest.TestCase):
    def test_fit_finds_the_strengths_behind_the_games(self):
        true, networks = {100000: -300, 200000: 0, 300000: 40}, []
        for a, b in ((100000, 200000), (100000, 300000), (200000, 300000)):
            p = 1/(1+10**((true[b]-true[a])/400))
            networks.append([a, b, [round(4000*x) for x in ((1-p)**2, 0, 2*p*(1-p), 0, p*p)]])
        data = dict(networks=networks, compare=200000, searches={'old': {'from': 0}, 'new': {'from': 300000}},
                    six=[dict(search='old', steps=[200000], won=2400, lost=7600), dict(search='new', steps=[300000], won=7597, lost=2403)])
        rows = {row['step']: row for row in elo_history.fit(data)}
        for step, against_six in ((100000, -500), (200000, -200), (300000, 200)):
            self.assertAlmostEqual(rows[step]['network'], true[step], delta=5)
            self.assertAlmostEqual(rows[step]['elo'], against_six, delta=5)

    def test_committed_pictures_and_table_follow_from_the_data(self):
        def parts(text):
            return re.sub(r'-?\d[\d.]*', '#', text), np.array([float(x) for x in re.findall(r'-?\d+(?:\.\d+)?', text)])
        for file, text in elo_history.drawn().items():
            words, numbers = parts(text)
            committed, there = parts(file.read_text(encoding='utf-8'))
            self.assertEqual(words, committed, file.name)
            np.testing.assert_allclose(numbers, there, atol=1.01 if file.suffix == '.md' else .11, err_msg=file.name)


if __name__ == '__main__':
    unittest.main()
