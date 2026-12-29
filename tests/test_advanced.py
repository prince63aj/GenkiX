"""Lightweight automated tests for the Phase 7 advanced regression models.

Run with the stdlib runner:

    python -m unittest discover -s tests -v

* **Unit tests** on the domain-informed subset, model construction and the OOF
  loop (fold isolation, exactly-once prediction) using tiny synthetic frames.
* **Integration tests** on the *saved* OOF predictions / report; they are skipped
  automatically before ``scripts/train_advanced.py`` has been run.

They assert the Phase-7 guarantees: the compact subset is a fixed, target-free
subset of the predictors; OOF predictions use only other folds; every development
assessment is predicted exactly once; the holdout is excluded; results are
reproducible.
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

from fatigue.data.features import NON_PREDICTOR_COLUMNS, feature_dictionary, predictor_columns
from fatigue.models.advanced import (  # noqa: E402
    LINEAR_MODELS,
    OOF_PARQUET,
    REPORT_JSON,
    available_models,
    domain_feature_subset,
    load_dev_set,
    make_model,
    oof_predict,
)
from fatigue.models.preprocessing import GROUP_COLUMN  # noqa: E402


class TestDomainSubset(unittest.TestCase):
    def test_subset_is_deterministic_nonempty_and_predictor_only(self):
        cols = predictor_columns(pd.DataFrame(columns=list(feature_dictionary())))
        self.assertEqual(len(cols), 128)
        sub = domain_feature_subset(cols)
        self.assertTrue(sub)
        self.assertEqual(sub, domain_feature_subset(cols))          # deterministic
        self.assertTrue(set(sub).issubset(set(cols)))               # strict subset
        self.assertLess(len(sub), len(cols))                        # compact
        self.assertFalse(set(sub) & set(NON_PREDICTOR_COLUMNS))     # no ids/target/metadata
        # subset does not depend on the target at all
        self.assertNotIn("Q1_fatigue", sub)

    @requires_cohort
    def test_domain_matches_saved_schema(self):
        X, *_ = load_dev_set()
        self.assertEqual(set(X), set(feature_dictionary()) - set(NON_PREDICTOR_COLUMNS))
        self.assertEqual(domain_feature_subset(list(X)), domain_feature_subset(list(feature_dictionary())))


class TestModelConstruction(unittest.TestCase):
    def test_every_model_is_a_pipeline_with_expected_preprocessing(self):
        for name in available_models():
            steps = dict(make_model(name).named_steps)
            self.assertIn("model", steps)
            self.assertIn("impute", steps)
            scaled = "scale" in steps
            self.assertEqual(scaled, name in LINEAR_MODELS)

    def test_unknown_model_raises(self):
        self.assertRaises(ValueError, make_model, "nope")


class TestOOFIsolation(unittest.TestCase):
    def test_oof_of_a_fold_is_independent_of_its_own_labels(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(8, 3)), columns=list("abc"))
        y = X["a"].to_numpy() * 2.0 + 1.0
        folds = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        base = oof_predict("ridge", X, y, folds, n_folds=2)[0]
        # perturb ONLY fold-0 labels. Fold-0 OOF predictions come from a model
        # trained on fold 1 only, so they must be unchanged; fold-1 OOF
        # predictions (trained on fold 0) must change.
        y2 = y.copy()
        y2[folds == 0] *= 3.0
        perturbed = oof_predict("ridge", X, y2, folds, n_folds=2)[0]
        np.testing.assert_allclose(base[folds == 0], perturbed[folds == 0])
        self.assertFalse(np.allclose(base[folds == 1], perturbed[folds == 1]))

    def test_every_assessment_predicted_exactly_once(self):
        rng = np.random.default_rng(1)
        X = pd.DataFrame(rng.normal(size=(15, 4)), columns=list("abcd"))
        y = X["b"].to_numpy()
        folds = np.array([0, 1, 2] * 5)
        oof, train_mae, _ = oof_predict("random_forest", X, y, folds, n_folds=3)
        self.assertTrue(np.isfinite(oof).all())
        self.assertEqual(train_mae.shape, (3,))


# =============================================================================
# Integration tests - saved Phase 7 outputs
# =============================================================================
@unittest.skipUnless(OOF_PARQUET.exists(), "OOF predictions not built (run scripts/train_advanced.py)")
class TestSavedOutputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oof = pd.read_parquet(OOF_PARQUET)
        cls.report = json.loads(REPORT_JSON.read_text("utf-8")) if REPORT_JSON.exists() else {}

    def test_oof_is_complete_and_once_per_assessment(self):
        self.assertEqual(len(self.oof), 318)
        self.assertEqual(int(self.oof.duplicated([GROUP_COLUMN, "day"]).sum()), 0)
        pred_cols = [c for c in self.oof.columns if c.startswith("pred_")]
        self.assertTrue(pred_cols)
        for c in pred_cols:
            self.assertFalse(self.oof[c].isna().any())

    @requires_cohort
    def test_holdout_participants_are_absent(self):
        _, _, groups, _, _, parts, _ = load_dev_set()
        holdout = set(int(s) for s in parts["holdout"])
        self.assertEqual(set(np.unique(groups)) & holdout, set())
        self.assertEqual(set(self.oof[GROUP_COLUMN].unique()) & holdout, set())

    def test_report_structure_and_benchmark_comparison(self):
        if not self.report:
            self.skipTest("phase7 report not generated")
        s = self.report["summary"]
        self.assertEqual(s["n_dev_assessments"], 318)
        self.assertEqual(s["n_holdout_assessments_excluded"], 71)
        self.assertTrue(s["reproducible"])
        self.assertIn(s["best_model"], self.report["models"])
        for key, r in self.report["models"].items():
            self.assertIn("participant_macro_mae", r)
            self.assertIn("beats_dummy_baseline", r)
            self.assertIn("per_fold", r)
            self.assertLessEqual(len(r["per_fold"]), s["n_folds"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
