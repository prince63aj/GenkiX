"""Phase 7.2 cutoff, history, quality and frozen development checks."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from tests.validation_support import requires_cohort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fatigue.data.temporal import (CHANNELS, KEY, OUTPUT, REPORT, build_temporal,
                                   development_rows, participant_features)


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.day = pd.Timestamp("2020-04-05")
        self.assess = pd.DataFrame({"SubjectID": [1], "day": [self.day], "window_minutes": [179]})
        times = pd.date_range(self.day - pd.Timedelta(days=4), periods=6 * 1440, freq="min")
        self.sensor = pd.DataFrame({"Timestamp": times, "SubjectID": 1})
        for c in CHANNELS:
            self.sensor[c] = (times - self.day).total_seconds() / 60

    def features(self, sensor):
        return participant_features(sensor, self.assess).iloc[0]

    def test_cutoff_inclusive_and_future_invariant(self):
        expected = self.features(self.sensor)
        self.assertAlmostEqual(expected.HR_delta_1h, 60)
        self.assertAlmostEqual(expected.HR_std_1h, np.std(np.arange(60), ddof=1))
        cutoff = self.day + pd.Timedelta(minutes=179)
        self.sensor.loc[self.sensor.Timestamp > cutoff, CHANNELS] = 999999
        self.assess["Q1_fatigue"] = 10
        pd.testing.assert_series_equal(expected, self.features(self.sensor))
        self.sensor.loc[self.sensor.Timestamp == cutoff, "HR"] += 60
        self.assertAlmostEqual(self.features(self.sensor).HR_delta_1h, 61)

    def test_elapsed_slope_and_gap(self):
        t = self.sensor.Timestamp
        keep = ~t.between(self.day + pd.Timedelta(minutes=60), self.day + pd.Timedelta(minutes=99))
        r = self.features(self.sensor[keep])
        self.assertAlmostEqual(r.HR_slope_3h, 60)
        self.assertEqual(r.longest_gap_3h_min, 40)
        self.assertAlmostEqual(r.HR_coverage_3h, 140 / 180)
        self.assertTrue(np.isnan(r.HR_delta_1h))

    def test_personal_reference_and_missing_calendar_day(self):
        r = self.features(self.sensor)
        self.assertAlmostEqual(r.HR_prev_day_mean, -720.5)
        self.assertAlmostEqual(r.HR_dev_3d, 89.5 + 2160.5)
        for lag in (1, 2, 3):
            missing = self.day - pd.Timedelta(days=lag)
            r = self.features(self.sensor[self.sensor.Timestamp.dt.normalize() != missing])
            self.assertEqual(r.history_streak_days, lag - 1)
            self.assertTrue(np.isnan(r.HR_dev_3d))
            self.assertEqual(np.isnan(r.HR_prev_day_mean), lag == 1)

    def test_insufficient_history_and_channel_coverage(self):
        sensor = self.sensor[self.sensor.Timestamp >= self.day - pd.Timedelta(minutes=287)].copy()
        sensor.loc[sensor.Timestamp >= self.day, "HR"] = np.nan
        r = self.features(sensor)
        self.assertTrue(np.isnan(r.RESP_prev_day_mean))
        self.assertTrue(np.isnan(r.RESP_dev_3d))
        self.assertTrue(np.isnan(r.HR_slope_3h))
        self.assertTrue(np.isnan(r.HR_std_1h))
        self.assertEqual(r.HR_coverage_3h, 0)
        self.assertAlmostEqual(r.RESP_slope_3h, 60)

    def test_short_day_does_not_borrow_yesterday(self):
        self.assess["window_minutes"] = 28
        r = self.features(self.sensor)
        self.assertTrue(np.isnan(r.HR_std_1h))
        self.assertTrue(np.isnan(r.HR_delta_1h))
        self.assertTrue(np.isnan(r.HR_slope_3h))
        r = self.features(self.sensor[self.sensor.Timestamp < self.day])
        self.assertEqual(r.longest_gap_3h_min, 29)
        self.assertTrue(np.isnan(r.last_seen_3h_min))
        self.assertTrue(np.isnan(r.HR_dev_3d))

    def test_participant_isolation(self):
        self.sensor.loc[0, "SubjectID"] = 2
        with self.assertRaisesRegex(ValueError, "Mixed"):
            self.features(self.sensor)
        self.sensor["SubjectID"] = 1
        with self.assertRaisesRegex(ValueError, "Mixed"):
            participant_features(self.sensor, pd.concat([self.assess, self.assess.assign(SubjectID=2)]))

    def test_only_development_files_read_and_reproducible(self):
        base = pd.concat([self.assess, self.assess.assign(SubjectID=3)], ignore_index=True)
        def read(path, **kwargs):
            sid = int(path.stem.split("_")[1])
            self.assertIn(sid, [1, 3])
            return self.sensor.assign(SubjectID=sid, HR=float(sid))
        with patch("fatigue.data.temporal.pd.read_parquet", side_effect=read):
            a = build_temporal(base)
            b = build_temporal(base.iloc[::-1]).sort_index()
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(a.HR_prev_day_mean.tolist(), [1, 3])

    @requires_cohort
    def test_extension_matches_source_rows(self):
        base = development_rows()
        saved = pd.read_parquet(OUTPUT)
        self.assertNotIn("Q1_fatigue", base)
        pd.testing.assert_frame_equal(saved[KEY], base[KEY])
        self.assertEqual(set(saved).intersection(base), set(KEY))

    @unittest.skipUnless(OUTPUT.exists(), "Build Phase 7.2 first")
    def test_saved_extension_and_aggregate_report(self):
        saved = pd.read_parquet(OUTPUT)
        self.assertEqual(saved.shape, (318, 35))
        self.assertFalse(saved.duplicated(KEY).any())
        self.assertNotIn("Q1_fatigue", saved)
        report = json.loads(REPORT.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(report["missing_counts"], saved.drop(columns=KEY).isna().sum().to_dict())
        self.assertNotIn("SubjectID", json.dumps(report))
        self.assertNotIn("Q1_fatigue", json.dumps(report))
