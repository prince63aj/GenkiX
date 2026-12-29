"""Phase 9 structural, isolation and aggregate checks."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from tests.validation_support import requires_cohort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fatigue.models import optimization as opt


class OptimizationTests(unittest.TestCase):
    def test_grid_bound_and_weight_pairs(self):
        self.assertEqual(len(opt.GRID), 24)
        self.assertEqual(len(set(opt.GRID)), 24)
        for model in opt.MODELS:
            for view in opt.VIEWS:
                paired = [{c.setting for c in opt.GRID if (c.model, c.view, c.weighting)
                           == (model, view, w)} for w in opt.WEIGHTS]
                self.assertEqual(paired[0], paired[1])
                self.assertTrue(paired[0])

    def test_equal_total_training_weight(self):
        g = np.array([1, 1, 1, 2, 3, 3])
        w = opt.participant_weights(g)
        self.assertAlmostEqual(w.mean(), 1)
        np.testing.assert_allclose([w[g == i].sum() for i in (1, 2, 3)], 2)

    def test_inner_and_outer_isolation(self):
        groups = np.repeat(np.arange(10), 2)
        folds = groups % 5
        y = np.arange(len(groups), dtype=float)
        calls = []

        def fake(c, views, target, g, train, valid):
            self.assertFalse(set(g[train]) & set(g[valid]))
            calls.append(len(set(g[train]) | set(g[valid])))
            return np.full(len(valid), target[train].mean() + c.setting / 100)

        with patch.object(opt, "predict", side_effect=fake):
            pred, choices = opt.nested_predictions({}, y, groups, folds)
            self.assertEqual(calls.count(8), 5 * 3 * 24)
            y[folds == 0] += 10000
            changed, new_choices = opt.nested_predictions({}, y, groups, folds)
        for key in pred:
            self.assertEqual(choices[key][0], new_choices[key][0])
            np.testing.assert_array_equal(pred[key][folds == 0], changed[key][folds == 0])
        folds[0] = 1
        with self.assertRaises(ValueError):
            opt.nested_predictions({}, y, groups, folds)

    def test_training_only_preprocessing(self):
        x = np.array([[1.], [2.], [np.nan], [4.], [3.], [5.]])
        args = (opt.GRID[0], {"original": x}, np.arange(6.), np.arange(6),
                np.arange(4), np.array([4, 5]))
        before = opt.predict(*args)
        x[-1] = 1e8
        self.assertAlmostEqual(before[0], opt.predict(*args)[0])

    def test_paired_macro_sign_and_uncertainty(self):
        y = np.array([1., 2., 3., 4.])
        g = np.array([1, 1, 1, 2])
        scores = opt.summarize(y, g, y + 1, {"bad": y + [1, 1, 1, 5], "perfect": y})
        self.assertEqual(scores["bad"]["improvement"], -2)
        self.assertEqual(scores["perfect"]["ci95"], [1., 1.])
        self.assertEqual(scores["perfect"]["pooled_r2"], 1)

    @requires_cohort
    def test_saved_predictions_match_source_views(self):
        views, meta = opt.load_data()
        saved = pd.read_parquet(opt.OUTPUT)
        pd.testing.assert_frame_equal(saved[meta.columns], meta)
        self.assertEqual([x.shape for x in views.values()], [(318, 128), (318, 161), (318, 36)])

    @unittest.skipUnless(opt.OUTPUT.exists(), "Run Phase 9 first")
    def test_saved_oof_and_privacy(self):
        saved = pd.read_parquet(opt.OUTPUT)
        report = json.loads(opt.REPORT.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(len(report["selected"]), 9)
        for name, indices in report["selected"].items():
            self.assertEqual(len(indices), 5)
            for i in indices:
                c = opt.GRID[i]
                self.assertIn(name, ("nested", c.view, c.weighting, c.model))
        predictions = {name: saved[name].to_numpy() for name in report["selected"]}
        metrics = opt.summarize(saved.y_true.to_numpy(), saved.SubjectID.to_numpy(),
                                saved.pred_dummy_median.to_numpy(), predictions)
        self.assertEqual(report["metrics"], metrics)
        self.assertEqual(metrics["dummy_median"]["participant_macro_mae"], 2.064)
        for suffix in (".md", ".json"):
            public = opt.REPORT.with_suffix(suffix).read_text(encoding="utf-8")
            for key in ("SubjectID", "y_true", "2018-", "pred_dummy_median"):
                self.assertNotIn(key, public)
