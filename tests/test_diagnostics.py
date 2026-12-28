"""Lightweight tests for the Phase 7.1 performance diagnostics.

Run with the stdlib runner:

    python -m unittest discover -s tests -v

* **Unit tests** exercise the diagnostic functions on small synthetic data with
  known answers (variance split, associations, paired bootstrap, residuals).
* **Integration tests** validate the *saved* aggregate report; they are skipped
  automatically before ``scripts/run_diagnostics.py`` has been run.

They assert the Phase-7.1 guarantees: development data only, no participant
identifiers in the public report, the paired comparison is honest about
uncertainty, and permutation importance is correctly deferred.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fatigue.models.diagnostics import (  # noqa: E402
    REPORT_JSON,
    feature_associations,
    paired_bootstrap,
    permutation_importance_status,
    residual_diagnostics,
    target_distribution,
    variance_decomposition,
)


class TestVarianceDecomposition(unittest.TestCase):
    def test_all_between_variance(self):
        # two participants, constant within each -> all variance is between
        y = np.array([1.0, 1.0, 5.0, 5.0])
        groups = np.array([1, 1, 2, 2])
        v = variance_decomposition(y, groups)
        self.assertAlmostEqual(v["between_fraction"], 1.0, places=4)
        self.assertAlmostEqual(v["within_fraction"], 0.0, places=4)
        self.assertAlmostEqual(v["between_fraction"] + v["within_fraction"], 1.0, places=6)

    def test_all_within_variance(self):
        # both participants share the same mean -> variance is within
        y = np.array([1.0, 5.0, 1.0, 5.0])
        groups = np.array([1, 1, 2, 2])
        v = variance_decomposition(y, groups)
        self.assertAlmostEqual(v["between_fraction"], 0.0, places=4)
        self.assertAlmostEqual(v["within_fraction"], 1.0, places=4)


class TestTargetDistribution(unittest.TestCase):
    def test_known_values(self):
        t = target_distribution(np.array([1.0, 2.0, 3.0, 4.0, 10.0]))
        self.assertEqual(t["n"], 5)
        self.assertEqual(t["min"], 1.0)
        self.assertEqual(t["max"], 10.0)
        self.assertEqual(t["median"], 3.0)


class TestFeatureAssociations(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.groups = np.repeat([1, 2], 10)
        self.y = self.groups.astype(float) + rng.normal(scale=0.01, size=20)
        self.X = pd.DataFrame({
            "perfect": self.groups.astype(float),          # between-participant signal
            "noise": rng.normal(size=20),
        })

    def test_pooled_and_within_structure(self):
        a = feature_associations(self.X, self.y, self.groups)
        self.assertEqual(a["n_predictors"], 2)
        self.assertLessEqual(len(a["pooled_top"]), 10)
        # a between-participant feature is strongly associated while pooled
        self.assertGreaterEqual(a["pooled_max_abs_rho"], 0.8)
        self.assertEqual(a["pooled_top"][0]["feature"], "perfect")
        # ...but not within-participant once demeaned
        self.assertLess(a["within_max_abs_rho"], a["pooled_max_abs_rho"])
        self.assertIn("not causal", a["note"].lower())


class TestPairedBootstrap(unittest.TestCase):
    def test_perfect_model_excludes_zero_and_is_reproducible(self):
        groups = np.array([1, 1, 2, 2, 3, 3])
        y = np.array([1.0, 2.0, 5.0, 6.0, 9.0, 10.0])
        pred_et = y.copy()                       # perfect -> MAE 0
        pred_dummy = np.full_like(y, y.mean())   # poor -> MAE > 0
        p1 = paired_bootstrap(y, pred_et, pred_dummy, groups, n_boot=500)
        p2 = paired_bootstrap(y, pred_et, pred_dummy, groups, n_boot=500)
        self.assertEqual(p1["participant_macro_mae_extra_trees"], 0.0)
        self.assertGreater(p1["paired_difference_dummy_minus_et"], 0.0)
        self.assertEqual(p1["paired_difference_pct"], 100.0)
        self.assertTrue(p1["excludes_zero"])
        self.assertEqual(p1["bootstrap_ci95_low"], p2["bootstrap_ci95_low"])  # seeded
        self.assertIn("optimistic", p1["post_selection_bias"].lower())

    def test_equal_models_gap_straddles_zero(self):
        groups = np.array([1, 1, 2, 2])
        y = np.array([2.0, 8.0, 3.0, 7.0])
        p = paired_bootstrap(y, y.copy(), y.copy(), groups, n_boot=300)
        self.assertEqual(p["paired_difference_dummy_minus_et"], 0.0)
        self.assertIsNone(p["paired_difference_pct"])
        self.assertFalse(p["excludes_zero"])

    def test_perfect_dummy_preserves_negative_absolute_gap(self):
        y = np.array([2.0, 8.0, 3.0, 7.0])
        p = paired_bootstrap(y, y + 1, y, np.array([1, 1, 2, 2]), n_boot=300)
        self.assertIsNone(p["paired_difference_pct"])
        self.assertEqual(p["paired_difference_dummy_minus_et"], -1.0)


class TestResidualDiagnostics(unittest.TestCase):
    def test_structure(self):
        groups = np.array([1, 1, 2, 2])
        y = np.array([2.0, 8.0, 3.0, 7.0])
        pred = np.array([3.0, 7.0, 3.0, 7.0])
        X = pd.DataFrame({"pre_assessment_coverage": [0.1, 0.2, 0.8, 0.9],
                          "missing_frac_continuous": [0.9, 0.8, 0.2, 0.1]})
        res, per = residual_diagnostics(y, pred, groups, X)
        self.assertIn("by_fatigue_score", res)
        self.assertIn("by_coverage_quantile", res)
        self.assertEqual(len(per), 2)                      # one row per participant
        self.assertAlmostEqual(res["pooled_mae"], 0.5, places=6)


class TestPermutationImportance(unittest.TestCase):
    def test_deferred_without_persisted_models(self):
        s = permutation_importance_status()
        self.assertIn(s["status"], {"deferred", "available"})
        if not s["has_fitted_fold_models"]:
            self.assertEqual(s["status"], "deferred")
            self.assertIn("no fitted", s["reason"].lower())


@unittest.skipUnless(REPORT_JSON.exists(), "diagnostics report not built (run scripts/run_diagnostics.py)")
class TestSavedReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = REPORT_JSON.read_text("utf-8")
        cls.report = json.loads(cls.text)

    def test_public_report_is_aggregate_only(self):
        for ident in ("SubjectID", "subject_id", "participant_id"):
            self.assertNotIn(ident, self.text)
        self.assertEqual(self.report["scope"]["n_dev_assessments"], 318)
        self.assertEqual(self.report["scope"]["n_holdout_assessments_excluded"], 71)
        self.assertFalse(self.report["scope"]["holdout_touched"])
        self.assertFalse(self.report["scope"]["models_retrained"])

    def test_uncertainty_is_reported_honestly(self):
        p = self.report["paired_vs_dummy_median"]
        self.assertLessEqual(p["bootstrap_ci95_low"], p["bootstrap_ci95_high"])
        self.assertIn("post_selection_bias", p)

    def test_recommendations_present_and_causal_caveat(self):
        self.assertTrue(self.report["recommendations"])
        blob = " ".join(self.report["caveats"]).lower()
        self.assertIn("association", blob)


if __name__ == "__main__":
    unittest.main(verbosity=2)
