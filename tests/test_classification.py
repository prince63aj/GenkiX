"""Phase 8 cutoff, fold, score and privacy checks."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fatigue.models.classification import (
    CLASSES, CONTINUOUS_CHANNELS, OUTPUT, REPORT, build_target_day_table,
    classifiers, development_folds, evaluate, metrics, sensor_features, support,
)


class ClassificationTests(unittest.TestCase):
    def test_own_cutoff_and_future_perturbation(self):
        day = pd.Timestamp("2020-01-01")
        pro = pd.DataFrame(dict(SubjectID=1, question=["Q2", "Q2", "Q3", "Q4"],
                                DateTime=day + pd.to_timedelta([2, 3, 4, 5], unit="h"),
                                local_date=day.date(), tz="CET",
                                PROanswer_choice=["Better", "Same", "Often", "Never"]))
        rows = pd.concat([build_target_day_table(pro, q) for q in CLASSES], ignore_index=True)
        self.assertEqual(rows.value.tolist(), ["Same", "Often", "Never"])
        sensor = pd.DataFrame({"Timestamp": pd.date_range(day, periods=300, freq="min"),
                               "SubjectID": 1, "ActivityClass": 1})
        for c in CONTINUOUS_CHANNELS:
            sensor[c] = np.arange(len(sensor), dtype=float)
        before = sensor_features(sensor, rows)
        self.assertEqual(before.shape, (3, 161))
        self.assertEqual(before.HR_max.tolist(), [120, 180, 240])
        self.assertFalse(set(before) & {"value", "Q1_fatigue", "SubjectID", "day", "fold"})
        sensor.loc[121:, "HR"] = 999
        after = sensor_features(sensor, rows.assign(value="changed"))
        pd.testing.assert_series_equal(before.iloc[0], after.iloc[0])
        self.assertEqual(after.HR_max.iloc[1], 999)
        sensor.loc[:120, list(CONTINUOUS_CHANNELS)] = np.nan
        self.assertNotIn(0, sensor_features(sensor, rows).index)

    def test_support_and_infeasible_targets(self):
        rows = pd.DataFrame(dict(SubjectID=range(5), fold=range(5), value=["Better"] * 5))
        self.assertTrue(support(rows, CLASSES["Q2"])["skipped"])
        rows["value"] = ["Same", "Better", "Worse", "Better", "Same"]
        audit = support(rows, CLASSES["Q2"])
        self.assertIn("Worse", audit["absent_train"])
        self.assertTrue(support(rows.iloc[:-1], CLASSES["Q2"])["skipped"])

    def test_ordinal_and_equal_participant_weight(self):
        rows = pd.DataFrame(dict(SubjectID=[1, 1, 2], value=["Never", "Often", "Always"]))
        m = metrics("Q3", rows, np.array(["Never", "Often", "Never"]))
        self.assertEqual(m["participant_macro_accuracy"], 0.5)
        self.assertEqual(m["ordinal_mae"], 1.3333)
        self.assertEqual(m["confusion"][4][0], 1)
        self.assertEqual(m["balanced_accuracy"], 0.6667)

    def test_reject_participant_crossing_folds(self):
        with self.assertRaisesRegex(ValueError, "crosses"):
            evaluate(None, pd.DataFrame(dict(SubjectID=[1, 1], fold=[0, 1])), "Q2")

    @unittest.skipUnless(OUTPUT.exists(), "Run Phase 8 first")
    def test_frozen_predictions_and_reports(self):
        folds = development_folds()
        pred = pd.read_parquet(OUTPUT)
        self.assertTrue(pred.SubjectID.map(folds).equals(pred.fold))
        self.assertFalse(pred.duplicated(["question", "SubjectID", "day"]).any())
        report = json.loads(REPORT.with_suffix(".json").read_text(encoding="utf-8"))
        for suffix in (".md", ".json"):
            public = REPORT.with_suffix(suffix).read_text(encoding="utf-8")
            for key in ("SubjectID", "cutoff_utc", "Q1_fatigue", "2018-"):
                self.assertNotIn(key, public)
        for q, a in report["targets"].items():
            rows = pred[pred.question == q]
            self.assertEqual(len(rows), a["eligible"])
            self.assertEqual(rows.SubjectID.nunique(), 22)
            for name in classifiers():
                self.assertTrue(rows[name].isin(CLASSES[q]).all())
                self.assertEqual(metrics(q, rows, rows[name].to_numpy()), a["models"][name])
