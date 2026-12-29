"""Next-day alignment, inference boundaries and paired development evaluation."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests.validation_support import requires_cohort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fatigue.models import forecasting as f


class ForecastTests(unittest.TestCase):
    def setUp(self):
        t = pd.to_datetime(["2020-01-01 19:00", "2020-01-01 20:00", "2020-01-01 22:00",
                            "2020-01-02 09:00", "2020-01-02 21:00", "2020-01-04 18:00",
                            "2020-01-03 12:00"])
        self.pro = pd.DataFrame(dict(SubjectID=[1]*6+[2], DateTime=t, local_date=t.date,
                                     question="Q1", tz="CET", Q1_value=[2, 4, 11, 5, 6, 8, 9]))
        self.base = pd.DataFrame(dict(SubjectID=[1], day=[t[0].normalize()],
                                      tz_offset_hours=[1], window_minutes=[19*60]))

    def test_calendar_gap_isolation_and_last_valid(self):
        daily, pairs = f.calendar_pairs(self.pro)
        self.assertEqual(len(daily), 4)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs.persistence.iloc[0], 4)
        self.assertEqual(pairs.y_true.iloc[0], 6)
        self.assertEqual(pairs.target_time.iloc[0].hour, 21)

    def test_future_labels_never_change_origin(self):
        def align():
            return f.align_origins(self.base, *f.calendar_pairs(self.pro), {1: 0})
        before = align()
        self.pro.loc[4, "Q1_value"] = 10
        after = align()
        self.assertEqual(after.y_true.iloc[0], 10)
        pd.testing.assert_frame_equal(before.drop(columns="y_true"), after.drop(columns="y_true"))
        self.base["window_minutes"] += 1
        with self.assertRaisesRegex(ValueError, "cutoff"):
            align()

    def test_missing_fold_and_crossing_participant(self):
        rows = pd.DataFrame(dict(SubjectID=[1, 2, 3, 4], fold=range(4), y_true=range(4)))
        support, feasible = f.fold_support(rows)
        self.assertFalse(feasible)
        self.assertIsNone(support[0]["valid_rows"])
        rows.loc[1, "SubjectID"] = 1
        with self.assertRaisesRegex(ValueError, "crosses"):
            f.fold_support(rows)

    def test_unknown_timezone_rejected(self):
        self.pro.loc[1, "tz"] = "unknown"
        with self.assertRaises(ValueError):
            f.calendar_pairs(self.pro)

    def test_notebook_uses_aggregate_report_only(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/07_forecasting_analysis.ipynb"
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        self.assertIn('REPORT.with_suffix(".json")', code)
        for token in ("read_parquet", "run_forecast(", ".fit(", "SubjectID", "oof_predict"):
            self.assertNotIn(token, code)
        for cell in cells:
            for output in cell.get("outputs", []):
                self.assertIn(output["output_type"], ("display_data", "stream"))
                if output["output_type"] == "display_data":
                    self.assertEqual(set(output["data"]), {"image/png"})
                else:
                    self.assertIn("pooled_rmse", "".join(output["text"]))
                    self.assertNotIn("SubjectID", "".join(output["text"]))

    @requires_cohort
    def test_saved_predictions_match_source_and_manifest(self):
        X, rows, audit = f.audit()
        self.assertTrue(audit["feasible"])
        self.assertEqual(len(rows), audit["eligible_origins"] - audit["no_next_label"])
        self.assertEqual(len(rows), audit["consecutive_pairs"] - audit["pairs_without_origin_features"])
        self.assertFalse(set(X) & set(rows))
        self.assertEqual(X.shape, (244, 36))
        saved = pd.read_parquet(f.OUTPUT)
        pd.testing.assert_frame_equal(saved[rows.columns.intersection(saved)],
                                      rows[rows.columns.intersection(saved)])
        self.assertTrue(saved.SubjectID.map(f.development_folds()).equals(saved.fold))
        report = json.loads(f.REPORT.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(report["audit"], audit)

    @unittest.skipUnless(f.OUTPUT.exists(), "Run forecast_q1.py first")
    def test_saved_predictions_and_aggregate_metrics(self):
        saved = pd.read_parquet(f.OUTPUT)
        self.assertEqual(len(saved), 244)
        for k, valid in saved.groupby("fold"):
            train = saved.loc[saved.fold != k, "y_true"]
            np.testing.assert_allclose(valid.dummy_mean, train.mean())
            np.testing.assert_allclose(valid.dummy_median, train.median())
        pred = {c: saved[c].to_numpy() for c in ("dummy_mean", "persistence", "ridge", "extra_trees")}
        self.assertTrue(np.isfinite(np.column_stack(list(pred.values()))).all())
        report = json.loads(f.REPORT.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(report["metrics"], f.summarize(saved.y_true.to_numpy(),
                         saved.SubjectID.to_numpy(), saved.dummy_median.to_numpy(), pred))
        for suffix in (".json", ".md"):
            text = f.REPORT.with_suffix(suffix).read_text(encoding="utf-8")
            for field in ("SubjectID", "cutoff_utc", "2018-", "y_true"):
                self.assertNotIn(field, text)
