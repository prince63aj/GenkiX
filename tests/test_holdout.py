"""Synthetic-only verification of frozen holdout scoring."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fatigue.models.holdout import KEY, predict, score


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(dict(SubjectID=[1, 2, 3, 4] + [5] * 67, day=range(71),
                                       extra_trees=4., ridge=3., median=5., mean=4.5))
        self.labels = self.frame[KEY].assign(Q1_fatigue=4.)

    def test_equal_people_and_bootstrap(self):
        self.frame.loc[4:, "extra_trees"] = 7
        result = score(self.frame, self.labels.iloc[::-1])
        self.assertAlmostEqual(result["gain"], 0.4)
        self.assertAlmostEqual(result["metrics"]["extra_trees"]["macro_rmse"], 0.6)
        self.assertIsNone(result["metrics"]["median"]["pooled_r2"])
        self.assertFalse(result["positive_evidence"])
        self.assertEqual(result, score(self.frame, self.labels))

    def test_positive_and_tie(self):
        result = score(self.frame, self.labels)
        self.assertTrue(result["positive_evidence"])
        self.assertEqual(result["ci95"], [1., 1.])
        self.assertFalse(score(self.frame.assign(extra_trees=5.), self.labels)["positive_evidence"])

    def test_reject_bad_keys_and_missing_scores(self):
        for bad in (self.frame.iloc[:-1], self.frame.assign(mean=np.nan),
                    self.frame.assign(day=1), self.frame.assign(day=range(1, 72))):
            with self.assertRaises(ValueError):
                score(bad, self.labels)

    @patch("fatigue.models.holdout.advanced.make_model")
    def test_fit_once_without_outcomes(self, factory):
        X = pd.DataFrame(np.ones((318, 128)))
        y = np.arange(318) % 10 + 1
        held = X.iloc[:71].copy()
        factory.return_value.predict.return_value = np.ones(71)
        out = predict(X, y, held)
        self.assertEqual(factory.call_count, 2)
        self.assertEqual(factory.return_value.fit.call_count, 2)
        for call in factory.return_value.fit.call_args_list:
            self.assertIs(call.args[0], X)
            self.assertIs(call.args[1], y)
        self.assertTrue(out["mean"].eq(y.mean()).all())
        self.assertTrue(out["median"].eq(np.median(y)).all())
        with self.assertRaises(ValueError):
            predict(X, y, held.assign(Q1_fatigue=1))
