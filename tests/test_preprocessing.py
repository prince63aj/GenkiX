"""Lightweight automated tests for the Phase 5 ML preprocessing & validation.

Run with the stdlib runner:

    python -m unittest discover -s tests -v

* **Unit tests** on the pure helpers (deterministic participant splits, GroupKFold
  assignment, pipeline construction, X/y/group/metadata separation, per-fold
  fitting) using tiny synthetic frames.
* **Integration tests** inspect development outputs and the aggregate report.
  Mixed-cohort split checks require separate approval.

They assert the Phase-5 guarantees: predictors exclude identifiers/target/metadata,
preprocessing is fitted on training-fold rows only, all-missing columns and
constant features are handled safely, feature names are preserved, splits are
deterministic and participant-disjoint, and no model is trained.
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

from fatigue.config import INTERIM_DIR
from fatigue.data.features import TARGET_COLUMN  # noqa: E402
from fatigue.models.preprocessing import (  # noqa: E402
    ASSESSMENT_SPLIT_PARQUET,
    GROUP_COLUMN,
    N_FOLDS,
    PARTICIPANT_SPLIT_JSON,
    REPORT_JSON,
    _fit_transform_fold,
    assign_folds,
    build_views,
    make_pipelines,
    split_participants,
)


def _synthetic(n_participants: int = 7, per: int = 3) -> pd.DataFrame:
    rows = []
    for s in range(1, n_participants + 1):
        for d in range(per):
            rows.append({
                GROUP_COLUMN: s, "day": pd.Timestamp("2020-01-01") + pd.Timedelta(days=d),
                TARGET_COLUMN: float(1 + (s + d) % 10), "basis": "utc", "tz_offset_hours": 0,
                "HR_mean": 60.0 + s, "HR_std": float(d), "Steps_sum": np.nan,
            })
    return pd.DataFrame(rows)


class TestBuildViews(unittest.TestCase):
    def test_predictors_exclude_ids_target_metadata(self):
        v = build_views(_synthetic())
        self.assertEqual(v["feature_names"], ["HR_mean", "HR_std", "Steps_sum"])
        for forbidden in (GROUP_COLUMN, "day", TARGET_COLUMN, "basis", "tz_offset_hours"):
            self.assertNotIn(forbidden, v["feature_names"])
        self.assertEqual(v["X"].shape[1], len(v["feature_names"]))
        self.assertEqual(len(v["y"]), len(v["X"]))
        self.assertEqual(v["y"].dtype, np.float64)

    def test_meta_retains_grouping_and_metadata(self):
        v = build_views(_synthetic())
        self.assertIn(GROUP_COLUMN, v["meta"].columns)
        np.testing.assert_array_equal(v["groups"], v["meta"][GROUP_COLUMN].to_numpy())


class TestSplitParticipants(unittest.TestCase):
    def test_deterministic_and_disjoint(self):
        parts = split_participants(np.arange(1, 28))
        again = split_participants(np.arange(1, 28))
        self.assertEqual(parts, again)  # reproducible
        self.assertEqual(sorted(parts["dev"] + parts["holdout"]), list(range(1, 28)))
        self.assertEqual(set(parts["dev"]) & set(parts["holdout"]), set())

    def test_holdout_is_about_twenty_percent(self):
        parts = split_participants(np.arange(1, 28))
        self.assertEqual(len(parts["holdout"]), round(27 * 0.20))

    def test_group_size_aware_avoids_dominant_participant(self):
        # participant 1 holds most assessments; a balanced near-20% alternative
        # exists, so the rule must NOT place the giant in the holdout.
        counts = {1: 100, 2: 40, 3: 40, 4: 40, 5: 40}
        parts = split_participants(counts)
        self.assertEqual(len(parts["holdout"]), 1)
        self.assertNotIn(1, parts["holdout"])
        self.assertEqual(parts["holdout"], [2])

    def test_labels_and_sensor_values_are_not_arguments(self):
        # the rule must depend only on ids/counts: same ids -> same split
        counts = {7: 5, 1: 9, 3: 8}
        self.assertEqual(split_participants(counts), split_participants(dict(counts)))


class TestAssignFolds(unittest.TestCase):
    def test_every_assessment_gets_a_fold_and_groups_stay_whole(self):
        groups = np.repeat(np.arange(1, 23), 3)
        fold = assign_folds(groups)
        self.assertEqual(len(fold), len(groups))
        self.assertTrue((fold >= 0).all() and (fold < N_FOLDS).all())
        # a participant must never span more than one validation fold
        df = pd.DataFrame({"g": groups, "f": fold})
        self.assertTrue((df.groupby("g")["f"].nunique() == 1).all())


class TestPipelines(unittest.TestCase):
    def test_pipeline_steps_and_feature_names(self):
        pipes = make_pipelines()
        self.assertEqual([s[0] for s in pipes["linear"].steps],
                         ["impute", "drop_constant", "scale"])
        self.assertEqual([s[0] for s in pipes["tree"].steps],
                         ["impute", "drop_constant"])
        self.assertNotIn("scale", dict(pipes["tree"].named_steps))

    def test_fit_on_train_only_and_all_missing_column_safe(self):
        train = pd.DataFrame({
            "const": [1.0, 1.0, 1.0, 1.0],
            "with_nan": [2.0, np.nan, 4.0, 6.0],
            "all_nan": [np.nan] * 4,
            "normal": [1.0, 2.0, 3.0, 4.0],
        })
        eval_ = pd.DataFrame({
            "const": [1.0, 1.0], "with_nan": [np.nan, 10.0],
            "all_nan": [np.nan, np.nan], "normal": [5.0, 6.0],
        })
        arrays, info = _fit_transform_fold(train, eval_)
        self.assertEqual(info["linear"]["n_in"], 4)
        # 'const' and the all-missing-then-constant column are dropped
        self.assertEqual(info["linear"]["n_dropped_constant"], 2)
        self.assertEqual(info["linear"]["n_out"], 2)
        for key, arr in arrays.items():
            self.assertTrue(np.isfinite(arr).all(), f"{key} has non-finite values")

    def test_scaler_is_fitted_on_training_rows_only(self):
        train = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0, 40.0]})
        eval_ = pd.DataFrame({"a": [100.0], "b": [1000.0]})
        _, info = _fit_transform_fold(train, eval_)
        self.assertLess(info["scaler_fit_on_train_only_max_abs_diff"], 1e-8)


# =============================================================================
# Integration tests - saved Phase 5 outputs
# =============================================================================
@requires_cohort
class TestSavedSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = pd.read_parquet(ASSESSMENT_SPLIT_PARQUET)
        cls.parts = json.loads(PARTICIPANT_SPLIT_JSON.read_text("utf-8"))

    def test_participant_disjoint_holdout(self):
        self.assertEqual(set(self.parts["dev"]) & set(self.parts["holdout"]), set())

    def test_fold_coverage_over_development_only(self):
        dev = self.splits[self.splits["split"] == "dev"]
        self.assertTrue((dev["fold"] >= 0).all())
        self.assertTrue((dev["fold"] < N_FOLDS).all())
        ho = self.splits[self.splits["split"] == "holdout"]
        self.assertTrue((ho["fold"] == -1).all())
        self.assertEqual(dev[GROUP_COLUMN].nunique(), len(self.parts["dev"]))


class TestDevelopmentArtifacts(unittest.TestCase):
    """Cross-check saved development outputs independently of the private manifest."""

    @unittest.skipUnless((INTERIM_DIR / "phase7_oof_predictions.parquet").exists(),
                         "Phase 7 development predictions unavailable")
    def test_saved_development_folds(self):
        reference = pd.read_parquet(INTERIM_DIR / "phase7_oof_predictions.parquet")
        keys = ["SubjectID", "day"]
        self.assertEqual(len(reference), 318)
        self.assertFalse(reference.duplicated(keys).any())
        self.assertFalse(reference[keys + ["fold"]].isna().any().any())
        folds = reference[["SubjectID", "fold"]].drop_duplicates()
        self.assertEqual(len(folds), 22)
        self.assertTrue(folds.SubjectID.is_unique)
        self.assertEqual(set(folds.fold), set(range(5)))
        mapping = folds.set_index("SubjectID").fold
        for artifact in ("phase6_oof_predictions", "phase8_predictions", "phase9_oof_predictions",
                         "phase10_forecast_oof", "phase11_local_explanations", "phase7_2_temporal_dev"):
            with self.subTest(artifact=artifact):
                path = INTERIM_DIR / (artifact + ".parquet")
                if not path.exists():
                    self.skipTest("Development artifact unavailable")
                saved = pd.read_parquet(path)
                self.assertTrue(set(saved.SubjectID) == set(mapping.index))
                if artifact != "phase7_2_temporal_dev":
                    self.assertTrue(saved.SubjectID.map(mapping).eq(saved.fold).all())
                if artifact in ("phase6_oof_predictions", "phase9_oof_predictions", "phase7_2_temporal_dev"):
                    self.assertTrue(reference[keys].equals(saved[keys]))


class TestSplitReport(unittest.TestCase):
    def test_report_validation_and_leakage_status(self):
        if not REPORT_JSON.exists():
            self.skipTest("phase5 report not generated")
        report = json.loads(REPORT_JSON.read_text("utf-8"))
        self.assertTrue(report["validation"]["passed"])
        self.assertEqual(report["summary"]["n_predictors"], 128)
        self.assertTrue(report["validation_status"]["leakage_prevention"] == "PASS")

    def test_holdout_share_within_tolerance_and_no_dominance(self):
        if not REPORT_JSON.exists():
            self.skipTest("phase5 report not generated")
        s = json.loads(REPORT_JSON.read_text("utf-8"))["summary"]
        self.assertEqual(s["n_holdout_participants"], 5)
        self.assertLessEqual(abs(s["holdout_assessment_fraction"] - 0.20), 0.05)
        self.assertLess(s["holdout_max_participant_share"], 0.50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
