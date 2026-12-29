"""Lightweight automated tests for the Phase 6 grouped baseline regression models.

Run with the stdlib runner:

    python -m unittest discover -s tests -v

* **Unit tests** on metric helpers, model construction and the OOF loop
  (fold isolation, exactly-once prediction) using tiny synthetic frames.
* **Integration tests** on the *saved* OOF predictions / report; they are skipped
  automatically before ``scripts/train_baselines.py`` has been run.

They assert the Phase-6 guarantees: OOF predictions use only other folds, every
development assessment is predicted exactly once, metrics are correct, the
holdout is excluded, and results are reproducible.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests.validation_support import requires_cohort

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fatigue.models.baselines import (  # noqa: E402
    MODEL_ORDER,
    OOF_PARQUET,
    REPORT_JSON,
    load_dev_set,
    make_model,
    oof_predict,
    participant_macro_metrics,
    regression_metrics,
)
from fatigue.models.preprocessing import GROUP_COLUMN  # noqa: E402


class TestMetrics(unittest.TestCase):
    def test_perfect_prediction(self):
        m = regression_metrics(np.array([1.0, 2, 3]), np.array([1.0, 2, 3]))
        self.assertEqual(m["mae"], 0.0)
        self.assertEqual(m["rmse"], 0.0)
        self.assertEqual(m["r2"], 1.0)

    def test_constant_mean_prediction(self):
        m = regression_metrics(np.array([1.0, 2, 3]), np.array([2.0, 2, 2]))
        self.assertAlmostEqual(m["mae"], 2 / 3, places=9)
        self.assertAlmostEqual(m["rmse"], np.sqrt(2 / 3), places=9)
        self.assertAlmostEqual(m["r2"], 0.0, places=9)

    def test_participant_macro_weights_participants_equally(self):
        g = np.array([1, 1, 2])
        y = np.array([1.0, 2, 3])
        p = np.array([2.0, 2, 4])
        m = participant_macro_metrics(y, p, g)
        self.assertAlmostEqual(m["mae"], (0.5 + 1.0) / 2, places=9)
        self.assertAlmostEqual(m["rmse"], (np.sqrt(0.5) + 1.0) / 2, places=9)


class TestModelConstruction(unittest.TestCase):
    def test_every_model_is_a_pipeline_with_a_model_step(self):
        for name in MODEL_ORDER:
            pipe = make_model(name)
            self.assertIn("model", dict(pipe.named_steps))
            self.assertIn("impute", dict(pipe.named_steps))

    def test_linear_models_are_scaled_dummies_are_not(self):
        self.assertIn("scale", dict(make_model("ridge").named_steps))
        self.assertNotIn("scale", dict(make_model("dummy_mean").named_steps))
        self.assertRaises(ValueError, make_model, "nope")


class TestOOFIsolation(unittest.TestCase):
    def test_prediction_uses_only_other_folds(self):
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
        y = np.array([1.0, 2.0, 3.0, 4.0])
        folds = np.array([0, 0, 1, 1])
        oof, train_mae, _ = oof_predict("dummy_mean", X, y, folds, n_folds=2)
        self.assertTrue(np.isfinite(oof).all())           # exactly once, no gaps
        self.assertAlmostEqual(oof[0], 3.5)               # fold 0 <- fold 1 only
        self.assertAlmostEqual(oof[2], 1.5)               # fold 1 <- fold 0 only
        self.assertEqual(train_mae.shape, (2,))

    def test_linear_pipeline_produces_finite_oof(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(12, 4)), columns=list("abcd"))
        y = X["a"].to_numpy() * 2 + 1
        folds = np.array([0, 1, 2] * 4)
        oof, _, _ = oof_predict("linear", X, y, folds, n_folds=3)
        self.assertTrue(np.isfinite(oof).all())


# =============================================================================
# Integration tests - saved Phase 6 outputs
# =============================================================================
@unittest.skipUnless(OOF_PARQUET.exists(), "OOF predictions not built (run scripts/train_baselines.py)")
class TestSavedOutputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oof = pd.read_parquet(OOF_PARQUET)

    def test_oof_is_complete_and_once_per_assessment(self):
        self.assertEqual(len(self.oof), 318)
        self.assertEqual(int(self.oof.duplicated([GROUP_COLUMN, "day"]).sum()), 0)
        for name in MODEL_ORDER:
            self.assertFalse(self.oof[f"pred_{name}"].isna().any())

    @requires_cohort
    def test_holdout_participants_are_absent(self):
        _, _, groups, _, _, parts, _ = load_dev_set()
        self.assertEqual(set(np.unique(groups)) & set(int(s) for s in parts["holdout"]), set())
        self.assertEqual(set(self.oof[GROUP_COLUMN].unique()) & set(int(s) for s in parts["holdout"]), set())

    def test_report_flags_and_best_model(self):
        if not REPORT_JSON.exists():
            self.skipTest("phase6 report not generated")
        r = json.loads(REPORT_JSON.read_text("utf-8"))
        self.assertTrue(r["summary"]["reproducible"])
        self.assertEqual(r["summary"]["n_dev_assessments"], 318)
        self.assertEqual(r["summary"]["n_holdout_assessments_excluded"], 71)
        self.assertIn(r["summary"]["best_model"], MODEL_ORDER)
        self.assertEqual(set(r["models"]), set(MODEL_ORDER))
        for name in MODEL_ORDER:
            self.assertIn("participant_macro_mae", r["models"][name])
            self.assertIn("per_fold", r["models"][name])


if __name__ == "__main__":
    unittest.main(verbosity=2)
