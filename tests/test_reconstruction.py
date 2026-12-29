"""Synthetic timestamp checks without loading study records or running models."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fatigue.models.holdout import verify_reconstruction


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.source = pd.DataFrame({
            "day": np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[s]"),
            "window_minutes": [60., 90.], "HR_mean": [70., np.nan],
        })
        self.stored = self.source.astype({"day": "datetime64[ms]"})

    def test_precision_only_preserves_inputs(self):
        left, right = self.source.copy(), self.stored.copy()
        self.assertFalse(left.equals(right))
        verify_reconstruction(left, right)
        verify_reconstruction(right, left)
        verify_reconstruction(right, right)
        self.assertTrue(left.equals(self.source) and right.equals(self.stored))

    def test_lossy_conversion(self):
        self.stored.loc[0, "day"] += pd.Timedelta(milliseconds=1)
        with self.assertRaisesRegex(ValueError, "lossy"):
            verify_reconstruction(self.stored, self.source)

    def test_changed_date(self):
        self.source.loc[0, "day"] += pd.Timedelta(days=1)
        with self.assertRaisesRegex(ValueError, "day mismatch"):
            verify_reconstruction(self.source, self.stored)

    def test_invalid_day_schema(self):
        for day in (self.source.day.dt.tz_localize("UTC"), self.source.day.astype("datetime64[ns]"),
                    self.source.day.mask([True, False]), self.source.day + pd.Timedelta(hours=1)):
            with self.subTest(dtype=day.dtype), self.assertRaises(ValueError):
                frame = self.source.assign(day=day)
                verify_reconstruction(frame, frame)

    def test_predictor_and_cutoff_changes(self):
        for column in ("HR_mean", "window_minutes"):
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "reconstruction"):
                changed = self.source.copy()
                changed.loc[0, column] = np.nextafter(changed.loc[0, column], np.inf)
                verify_reconstruction(changed, self.stored)

    def test_missingness_positions(self):
        with self.assertRaisesRegex(ValueError, "reconstruction"):
            verify_reconstruction(self.source.assign(HR_mean=[np.nan, 70.]), self.stored)

    def test_other_dtypes_and_order_remain_strict(self):
        for changed in (self.source.astype({"HR_mean": "float32"}), self.source.iloc[:, ::-1]):
            with self.assertRaisesRegex(ValueError, "reconstruction"):
                verify_reconstruction(changed, self.stored)
