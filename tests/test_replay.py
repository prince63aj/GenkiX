"""Event-time boundaries, isolation, inference gates and private replay artifacts."""
import json
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fatigue.monitoring.replay import Assessment, CAPACITY, Inference, Replay, SensorEvent
from fatigue.monitoring.simulation import LOG, REPORT


class ReplayTests(unittest.TestCase):
    start = datetime(2020, 1, 1)

    def row(self, minute, sid=1, **readings):
        return SensorEvent(sid, self.start + timedelta(minutes=minute), readings)

    def marker(self, minute, sid=1):
        return Assessment(sid, self.start + timedelta(minutes=minute))

    def test_event_time_speed_and_interleaving(self):
        for speed in (1, 60, 600):
            replay = Replay([1, 2], speed)
            for i in range(11):
                for sid in (1, 2):
                    event, _ = replay.process(self.row(i, sid, HR=60 * sid + i))
                    self.assertEqual(event.status, "observed")
                    self.assertIsNone(event.prediction)
            for sid in (1, 2):
                event, X = replay.process(self.marker(10, sid))
                self.assertEqual(event.elapsed_seconds, 600 / speed)
                self.assertEqual(X.HR_mean.iloc[0], 60 * sid + 5)
                self.assertEqual(X.HR_max.iloc[0], 60 * sid + 10)
                self.assertEqual(X.shape, (1, 161))
                self.assertNotIn("Q1_fatigue", X)
                json.dumps(event.to_dict(), allow_nan=False)
        for value in (0, -1, True, np.inf, np.nan):
            with self.assertRaises(ValueError):
                Replay([1], value)

    def test_duplicates_invalid_delayed_and_closed_cutoffs(self):
        replay = Replay([1])
        replay.process(self.row(1, HR=70))
        for event, reason in [
            (self.row(1, HR=90), "duplicate"), (self.row(0), "delayed"),
            (self.row(2, 2), "unknown_participant"), (self.row(2, HR=np.inf), "invalid_reading"),
            (self.row(2, Steps=-1), "invalid_reading"), (self.row(2, Q1=9), "invalid_reading"),
            (self.row(2, HR=True), "invalid_reading"), (self.row(2.5), "off_grid"),
            (SensorEvent(1, self.start.replace(tzinfo=timezone.utc), {}), "invalid_timestamp"),
            (Assessment(1, self.start + timedelta(hours=23), 2), "invalid_assessment")]:
            self.assertEqual(replay.process(event)[0].reason, reason)
        self.assertEqual(replay.elapsed_seconds, 0)
        first, X = replay.process(self.marker(2))
        self.assertEqual(X.HR_mean.iloc[0], 70)
        self.assertEqual(replay.process(self.row(2, HR=999))[0].reason, "closed_cutoff")
        self.assertEqual(replay.process(self.marker(2))[0].reason, "duplicate")
        replay.process(self.row(3, HR=999))
        self.assertEqual(replay.process(self.marker(4))[0].reason, "duplicate_assessment_day")
        self.assertEqual(X.HR_mean.iloc[0], 70)
        self.assertEqual(first.timestamp, self.marker(2).timestamp)

    def test_history_expiration_gaps_and_capacity(self):
        replay = Replay([1])
        for i in range(CAPACITY + 10):
            replay.process(self.row(i, HR=70))
        samples = replay.states[1].samples
        self.assertLessEqual(len(samples), CAPACITY)
        self.assertEqual(samples[0][0], self.start + timedelta(days=1))
        _, X = replay.process(self.marker(CAPACITY + 9))
        self.assertEqual(X.HR_dev_3d.iloc[0], 0)
        for i in (0, 1, 4):
            replay.process(self.row(6 * 1440 + i, HR=75))
        _, X = replay.process(self.marker(6 * 1440 + 4))
        self.assertTrue(np.isnan(X.HR_prev_day_mean.iloc[0]))
        self.assertEqual(X.longest_gap_3h_min.iloc[0], 2)

    def test_empty_missing_and_quality_gate(self):
        spy = Mock(feature_names_in_=np.array(["HR_mean"]))
        replay = Replay([1, 2], inference=Inference(spy, "approved_for_assessment"))
        event, _ = replay.process(self.row(1, HR=0))
        self.assertEqual(event.reason, "missing")
        replay.process(self.row(2, HR=85))
        for sid in [1, 2]:
            result, features = replay.process(self.marker(60, sid))
            self.assertIsNone(features)
            self.assertEqual(result.reason, "insufficient_coverage")
            self.assertEqual(result.status, "abstained")
        spy.predict.assert_not_called()

    def test_model_contract_and_abstention(self):
        for reliability, output, reason in [("weak", 9, "unreliable_model"),
                                            ("unknown", 9, "unreliable_model"),
                                            ("approved_for_assessment", 5, "assessment_only"),
                                            ("approved_for_assessment", np.nan, "invalid_prediction")]:
            spy = Mock(feature_names_in_=np.array(["HR_mean"]))
            spy.predict.return_value = [output]
            engine = Replay([1], inference=Inference(spy, reliability, "Aggregate only"))
            engine.process(self.row(1, HR=75))
            spy.predict.assert_not_called()
            result, _ = engine.process(self.marker(2))
            self.assertEqual(result.reason, reason)
            self.assertEqual(result.prediction, 5 if reason == "assessment_only" else None)
            self.assertEqual(result.recommendations[0].status, "abstained")
            self.assertEqual(result.explanation, "Aggregate only")
            self.assertEqual(spy.predict.call_count, int(reliability == "approved_for_assessment"))

    @unittest.skipUnless(LOG.exists(), "Run replay_wearables.py first")
    def test_saved_parity_and_privacy(self):
        report = json.loads(REPORT.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(report["parity"]["rows"], 318)
        self.assertEqual(report["parity"]["predictors"], 161)
        self.assertEqual(report["parity"]["maximum_absolute_error"], 0)
        logs = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(logs), 318)
        times = [r["timestamp"] for r in logs]
        self.assertEqual(times, sorted(times))
        self.assertTrue(all(r["prediction"] is None and r["status"] == "abstained" for r in logs))
        for ext in (".json", ".md"):
            public = REPORT.with_suffix(ext).read_text(encoding="utf-8")
            for field in ("SubjectID", "2018-", "Q1_fatigue", "y_true"):
                self.assertNotIn(field, public)
