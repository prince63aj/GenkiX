"""Lightweight automated tests for the Phase 4 feature engineering pipeline.

Run with the stdlib runner (no extra dependency required):

    python -m unittest discover -s tests -v

* **Unit tests** on the pure helpers (statistics, sums, recent-window
  sufficiency, predictor separation, dictionary coverage, content hashing).
* **Integration tests** that inspect the mixed-cohort feature table and
  report require separate approval.

They assert the scientifically important Phase-4 guarantees: exactly **389**
unique assessment rows from **27** participants, a valid 1-10 Q1 target, **no
participant ids or questionnaire answers among the predictors**, missing values
preserved (never globally imputed), and a reproducible, deterministic artifact.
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

from fatigue.data.features import (  # noqa: E402
    CONTINUOUS_CHANNELS,
    FEATURE_PARQUET,
    FEATURE_REPORT_JSON,
    NON_PREDICTOR_COLUMNS,
    TARGET_COLUMN,
    _assessment_feature_row,
    _content_hash,
    _recent_mean,
    _stats,
    _sum,
    feature_dictionary,
    predictor_columns,
    validate_features,
)


class TestStatisticsHelpers(unittest.TestCase):
    def test_stats_basic_moments(self):
        s = _stats(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        self.assertEqual(s["mean"], 3.0)
        self.assertEqual(s["median"], 3.0)
        self.assertEqual(s["min"], 1.0)
        self.assertEqual(s["max"], 5.0)
        self.assertEqual(s["iqr"], 2.0)
        self.assertAlmostEqual(s["std"], float(np.std([1, 2, 3, 4, 5], ddof=1)), places=6)

    def test_stats_ignores_nan_and_inf(self):
        s = _stats(np.array([1.0, np.nan, 3.0, np.inf, 5.0]))
        self.assertEqual(s["mean"], 3.0)

    def test_stats_empty_is_nan(self):
        s = _stats(np.array([np.nan, np.nan]))
        self.assertTrue(np.isnan(s["mean"]) and np.isnan(s["iqr"]))

    def test_sum_ignores_nan_all_nan_is_nan(self):
        self.assertEqual(_sum(np.array([1.0, np.nan, 2.0])), 3.0)
        self.assertTrue(np.isnan(_sum(np.array([np.nan, np.nan]))))


class TestRecentWindowSuffiency(unittest.TestCase):
    def test_insufficient_coverage_returns_nan(self):
        # 1 h window needs >= 12 rows; only 5 present -> NaN (missing preserved)
        self.assertTrue(np.isnan(_recent_mean(np.arange(5.0), 60)))

    def test_sufficient_coverage_returns_mean(self):
        v = np.arange(60.0)  # 60 rows >= 12
        self.assertAlmostEqual(_recent_mean(v, 60), float(v.mean()), places=6)


class TestPredictorSeparation(unittest.TestCase):
    def test_ids_and_target_are_not_predictors(self):
        df = pd.DataFrame(
            {"SubjectID": [1], "day": [pd.Timestamp("2020-01-01")],
             TARGET_COLUMN: [3.0], "basis": ["utc"], "tz_offset_hours": [1],
             "HR_mean": [70.0]}
        )
        preds = predictor_columns(df)
        self.assertEqual(preds, ["HR_mean"])
        for c in NON_PREDICTOR_COLUMNS:
            self.assertNotIn(c, preds)


class TestFeatureDictionary(unittest.TestCase):
    def test_synthetic_assessment_schema_cutoff_and_validation(self):
        day = pd.Timestamp("2020-01-01")
        times = pd.date_range(day, periods=122, freq="min").to_numpy(dtype="datetime64[us]")
        channels = {c: np.arange(len(times), dtype=float) for c in CONTINUOUS_CHANNELS}
        channels["HRV"][:] = np.nan
        assessment = pd.Series(dict(SubjectID=1, day=day, cutoff_utc=day + pd.Timedelta(hours=2),
                                    value=1, tz_offset_hours=0))
        row = _assessment_feature_row(times, times.astype("datetime64[D]"), channels,
                                      np.ones(len(times)), assessment)
        frame = pd.DataFrame([row])
        self.assertEqual(set(row), set(feature_dictionary()))
        self.assertEqual(len(predictor_columns(frame)), 128)
        self.assertEqual(row["HR_max"], 120)
        self.assertTrue(np.isnan(row["HRV_mean_1h"]))
        self.assertTrue(validate_features(frame, expected_rows=1, expected_subjects=1)["passed"])
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            validate_features(pd.concat([frame, frame]), expected_rows=2, expected_subjects=1)
        with self.assertRaisesRegex(RuntimeError, "out-of-scale"):
            validate_features(frame.assign(Q1_fatigue=11), expected_rows=1, expected_subjects=1)

    def test_dictionary_covers_channels_and_activity(self):
        d = feature_dictionary()
        for c in ("HR", "HRV", "Steps"):
            for k in ("mean", "median", "std", "min", "max", "iqr", "cv", "range"):
                self.assertIn(f"{c}_{k}", d)
            self.assertIn(f"{c}_mean_1h", d)
            self.assertIn(f"{c}_mean_3h", d)
        self.assertIn("ActivityClass_active_frac", d)

    def test_dictionary_marks_the_target(self):
        self.assertEqual(feature_dictionary()[TARGET_COLUMN]["leakage"], "TARGET")

    def test_cv_is_ratio_scale_only(self):
        d = feature_dictionary()
        self.assertIn("HR_cv", d)              # ratio scale (bpm)
        self.assertNotIn("SkinTemperature_cv", d)  # interval scale (degC)


class TestContentHash(unittest.TestCase):
    def test_hash_is_deterministic_and_order_sensitive(self):
        a = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
        b = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
        c = pd.DataFrame({"x": [2.0, 1.0], "y": [4.0, 3.0]})
        self.assertEqual(_content_hash(a), _content_hash(b))
        self.assertNotEqual(_content_hash(a), _content_hash(c))


# =============================================================================
# Integration tests - saved Phase 4 outputs
# =============================================================================
@requires_cohort
class TestSavedFeatureTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_parquet(FEATURE_PARQUET)

    def test_shape_and_counts(self):
        self.assertEqual(len(self.df), 389)
        self.assertEqual(self.df["SubjectID"].nunique(), 27)
        self.assertTrue(validate_features(self.df)["passed"])

    def test_unique_assessment_rows(self):
        self.assertEqual(int(self.df.duplicated(["SubjectID", "day"]).sum()), 0)

    def test_target_is_valid_q1(self):
        self.assertEqual(int(self.df[TARGET_COLUMN].notna().sum()), 389)
        self.assertTrue(self.df[TARGET_COLUMN].between(1, 10).all())

    def test_no_questionnaire_or_id_leakage_in_predictors(self):
        preds = set(predictor_columns(self.df))
        for forbidden in ("SubjectID", "day", TARGET_COLUMN, "basis", "tz_offset_hours",
                          "Q2_trend", "Q3_physical_ord", "Q4_mental_ord", "Q5_sport"):
            self.assertNotIn(forbidden, preds)

    def test_missing_values_are_preserved_not_imputed(self):
        # recent-window features must carry NaN where coverage is insufficient
        recent = [c for c in predictor_columns(self.df) if c.endswith("_1h")]
        self.assertTrue(any(self.df[c].isna().any() for c in recent))

    def test_dictionary_documents_every_predictor(self):
        documented = set(feature_dictionary())
        missing = [c for c in predictor_columns(self.df) if c not in documented]
        self.assertEqual(missing, [])

    def test_no_future_observations_in_recent_features(self):
        # recent-window row counts can never exceed the full pre-window row count
        for o in ("1h", "3h"):
            self.assertTrue((self.df[f"n_rows_{o}"] <= self.df["n_window_rows"]).all())

    def test_artifact_is_reproducible_against_report_hash(self):
        if not FEATURE_REPORT_JSON.exists():
            self.skipTest("phase4 report not generated")
        report = json.loads(FEATURE_REPORT_JSON.read_text("utf-8"))
        self.assertEqual(report["summary"]["content_hash"], _content_hash(self.df))


if __name__ == "__main__":
    unittest.main(verbosity=2)
