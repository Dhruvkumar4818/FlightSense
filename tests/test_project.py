"""Focused checks for temporal leakage, saved inference and functional UI paths."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing import DATA, FEATURES, build_history, make_features, split_dates
from predict import load_model, predict_flight


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.d = pd.DataFrame({'flight_date': pd.date_range('2024-01-01', periods=5),
                              'airline': ['UA'] * 5, 'origin': ['EWR'] * 5,
                              'destination': ['ORD'] * 5, 'distance': [719.] * 5,
                              'scheduled_hhmm': [1200] * 5, 'delayed': [0, 1, 1, 0, 1]})

    def test_future_and_yesterday_labels_do_not_change_features(self):
        query = self.d.iloc[[3]]  # Jan 4 can only see Jan 1-2
        before = make_features(query, build_history(self.d))
        changed = self.d.copy(); changed.loc[2:, 'delayed'] = 1 - changed.loc[2:, 'delayed']
        after = make_features(query, build_history(changed))
        pd.testing.assert_frame_equal(before, after)

    def test_eligible_past_label_changes_history(self):
        query = self.d.iloc[[3]]
        before = make_features(query, build_history(self.d))
        changed = self.d.copy(); changed.loc[0, 'delayed'] = 1
        after = make_features(query, build_history(changed))
        self.assertGreater(after.global_history.iloc[0], before.global_history.iloc[0])

    def test_first_day_fixed_prior(self):
        x = make_features(self.d.iloc[[0]], build_history(self.d))
        self.assertEqual(x.global_history.iloc[0], .2)
        self.assertEqual(x.origin_history.iloc[0], .2)

    def test_midnight_encoding_and_feature_allowlist(self):
        q = self.d.iloc[[0]].copy(); q['scheduled_hhmm'] = 2400
        a = make_features(q, build_history(self.d)); q['scheduled_hhmm'] = 0
        b = make_features(q, build_history(self.d))
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(a.columns.tolist(), FEATURES)
        self.assertNotIn('delay_minutes', a.columns)


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_model()

    def test_saved_prediction_and_unseen_categories(self):
        r = predict_flight('UA', 'EWR', 'ORD', '2024-01-27', '14:30', 719, self.bundle)
        self.assertTrue(0 <= r['probability'] <= 1)
        self.assertEqual(r['history_cutoff'], self.bundle['training_end'])
        unknown = predict_flight('NEW', 'XXX', 'YYY', '2026-12-15', '00:00', 200, self.bundle)
        self.assertTrue(np.isfinite(unknown['probability']))
        self.assertGreater(len(unknown['warnings']), 0)

    def test_invalid_inputs(self):
        for args in [('UA', 'EWR', 'EWR', '2024-01-27', '14:30', 719),
                     ('UA', 'EWR', 'ORD', '2024-01-27', '25:00', 719),
                     ('UA', 'EWR', 'ORD', '2024-01-27', '14:30', -1)]:
            with self.assertRaises(ValueError): predict_flight(*args, bundle=self.bundle)

    def test_disjoint_dates_and_frozen_history(self):
        d = pd.read_parquet(DATA / 'processed.parquet')
        val, test = split_dates(d)
        self.assertLess(d[d.flight_date < val].flight_date.max(), d[d.flight_date >= val].flight_date.min())
        self.assertLess(d[d.flight_date < test].flight_date.max(), d[d.flight_date >= test].flight_date.min())
        for entries in self.bundle['history'].values():
            for dates, _, _ in entries.values():
                self.assertLessEqual(dates.max(), np.datetime64(self.bundle['training_end']))

    def test_recorded_predictions_reproduce(self):
        from preprocessing import RESULTS
        a = pd.read_csv(RESULTS / 'sample_predictions.csv', parse_dates=['flight_date'])
        actual = self.bundle['pipeline'].predict_proba(make_features(a, self.bundle['history']))[:, 1]
        np.testing.assert_allclose(actual, a.delay_probability, rtol=1e-10)


class StreamlitTests(unittest.TestCase):
    def test_pages_form_and_filters(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=60)
        self.assertEqual(len(app.exception), 0)
        app.button[0].click().run(timeout=60)
        self.assertEqual(app.radio[0].value, 'Predict Flight')
        app.button[0].click().run(timeout=60)
        self.assertEqual(len(app.exception), 0)
        self.assertIn('last_prediction', app.session_state)
        app.selectbox[2].select('EWR'); app.button[0].click().run(timeout=60)
        self.assertGreater(len(app.error), 0)
        app.radio[0].set_value('Flight Analytics').run(timeout=60)
        self.assertEqual(len(app.exception), 0)
        app.multiselect[0].set_value(['UA']).run(timeout=60)
        self.assertEqual(len(app.exception), 0)
        for page in ['Model Performance', 'About', 'Home']:
            app.radio[0].set_value(page).run(timeout=60)
            self.assertEqual(len(app.exception), 0, page)


if __name__ == '__main__':
    unittest.main(verbosity=2)
