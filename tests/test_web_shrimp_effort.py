"""The effort browser Shrimp is asked for is the effort it searches, saves and shows (no network or wasm needed)."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which('node')


@unittest.skipUnless(NODE, 'needs node')
class ShrimpEffort(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        done = subprocess.run([NODE, str(ROOT/'tests'/'web'/'shrimp-effort.mjs')], capture_output=True, text=True,
                              encoding='utf-8', timeout=120)
        if done.returncode:
            raise RuntimeError(done.stderr)
        cls.out = json.loads(done.stdout)

    # Defects: these fail without the fix.
    def test_a_small_search_is_not_saved_or_shown_as_a_large_one(self):
        self.assertEqual(self.out['low']['saved'], [[1024, 1024], [128, 128]])
        self.assertEqual(self.out['low']['shown'], 1024)

    def test_a_large_search_is_not_saved_or_hidden_as_a_small_one(self):
        self.assertEqual(self.out['high']['saved'], [[1024, 1024], [4096, 4096]])
        self.assertEqual(self.out['high']['shown'], 4096)

    def test_an_old_mislabelled_record_ranks_by_its_visits_after_a_reload(self):
        self.assertEqual(self.out['legacy']['shown'], 1024)

    def test_a_new_result_replaces_a_mislabelled_one_of_equal_visits(self):
        self.assertEqual(self.out['tie'], dict(sent=[128], shown=dict(visits=128, simulations=128)))

    def test_a_saved_choice_keeps_the_visits_that_ran(self):
        same = dict(visits=128, simulations=128)
        self.assertEqual(self.out['choices'], dict(seat=same, analysis=same))

    def test_an_unequal_budget_kept_by_a_running_match_is_saved_by_its_visits(self):
        self.assertEqual(self.out['kept'], [128, 128])

    def test_the_form_has_one_amount_and_editing_it_sets_the_search(self):
        self.assertEqual(self.out['form']['shrimp'], ['Visits'])
        self.assertEqual(self.out['form']['edited'], dict(visits=700, simulations=700))

    def test_the_strength_marker_follows_the_visits(self):
        self.assertEqual(self.out['marker']['mislabelled'], 2)

    # Controls: these pass with and without the fix.
    def test_control_the_search_gets_the_visits(self):
        self.assertEqual(self.out['low']['sent'], [1024, 128])
        self.assertEqual(self.out['high']['sent'], [1024, 4096])

    def test_control_presets_keep_their_budgets_keys_and_labels(self):
        visits = dict(lightning=16, quick=32, standard=128, strong=512, deep=1024, dangerous=4096)
        self.assertEqual(self.out['presets'], {name: [f'{{"visits":{n},"simulations":{n}}}', True, n] for name, n in visits.items()})

    def test_control_loading_leaves_old_evaluations_and_games_as_saved(self):
        self.assertTrue(self.out['legacy']['evaluations_unchanged'])
        self.assertTrue(self.out['legacy']['game_unchanged'])

    def test_control_a_record_without_a_budget_keeps_its_own_label(self):
        self.assertEqual(self.out['legacy']['unknown'], 512)

    def test_control_invalid_visits_are_refused(self):
        self.assertEqual(self.out['invalid'], [400, 400])

    def test_control_other_engines_keep_their_fields_and_effort(self):
        self.assertEqual(self.out['strix'], dict(budget=dict(simulations=300), saved=[300, 800], shown=800))
        self.assertEqual(self.out['reported'], 77)
        self.assertEqual(self.out['form']['strix'], ['Search'])
        self.assertEqual(self.out['form']['bubble'], ['Nodes', 'Time ms'])

    def test_control_markers_of_presets_and_other_records(self):
        marker = self.out['marker']
        self.assertEqual([marker[k] for k in ('deep', 'bubble', 'budgetless', 'none')], [4, 2, 3, -1])


if __name__ == '__main__':
    unittest.main()
