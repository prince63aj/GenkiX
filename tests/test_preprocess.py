"""Lightweight automated tests for the Phase 2 preprocessing pipeline.

Run with the stdlib runner (no extra dependency required):

    python -m unittest discover -s tests -v

Tests are split into:

* **Unit tests** on the pure preprocessing functions, using synthetic
  in-memory data (fast, no raw-data dependency).
* **Integration / integrity tests** that inspect the *saved* Phase 2 outputs.
  Checks on raw or mixed-cohort artifacts require separate approval.

The tests assert the scientifically important guarantees:
schema harmonisation never fabricates values, zeros follow the documented
per-channel policy, the questionnaire label policy is the last valid Q1 of the
day, and **no sensor observation after the assessment cutoff is ever eligible**.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd

from tests.validation_support import requires_cohort

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fatigue.config import INTERIM_DIR, PROCESSED_DIR, RAW_DIR  # noqa: E402
from fatigue.data.preprocess import (  # noqa: E402
    CANONICAL_CHANNELS,
    CONTINUOUS_CHANNELS,
    PRE_ASSESSMENT_COVERAGE_MIN,
    TZ_OFFSET_HOURS,
    align_sensor_to_assessments,
    apply_zero_rules,
    build_day_assessments,
    build_day_coverage,
    build_target_day_table,
    clean_sensor_file,
    count_out_of_device_range,
    harmonize_schema,
)


def _sensor_frame(rows: list[dict]) -> pd.DataFrame:
    """Build a synthetic sensor DataFrame with a parsed Timestamp column."""
    df = pd.DataFrame(rows)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    return df


class TestSchemaHarmonisation(unittest.TestCase):
    def test_renames_skin_temperature_variant(self):
        df = _sensor_frame([{"Timestamp": "2019-03-14 10:00", "SkinTemperature.Value": 33.0}])
        out, added = harmonize_schema(df)
        self.assertIn("SkinTemperature", out.columns)
        self.assertNotIn("SkinTemperature.Value", out.columns)
        self.assertEqual(out["SkinTemperature"].iloc[0], 33.0)

    def test_missing_channel_added_as_nan_not_fabricated(self):
        # Subject-1 style: ActivityClass absent.
        df = _sensor_frame([{"Timestamp": "2019-03-14 10:00", "HR": 70.0}])
        out, added = harmonize_schema(df)
        self.assertIn("ActivityClass", added)
        self.assertTrue(out["ActivityClass"].isna().all())

    def test_canonical_schema_is_uniform(self):
        df = _sensor_frame([{"Timestamp": "2019-03-14 10:00", "HR": 70.0}])
        out, _ = harmonize_schema(df)
        self.assertEqual(list(out.columns), ["Timestamp", *CANONICAL_CHANNELS])


class TestZeroRules(unittest.TestCase):
    def test_impossible_zeros_become_missing(self):
        df = pd.DataFrame({ch: [0.0] for ch in ("HR", "HRV", "RESP", "BloodPerfusion", "BloodPulseWave")})
        converted = apply_zero_rules(df)
        self.assertEqual(sum(converted.values()), 5)
        for ch in ("HR", "HRV", "RESP", "BloodPerfusion", "BloodPulseWave"):
            self.assertTrue(pd.isna(df[ch].iloc[0]), ch)

    def test_legitimate_zeros_preserved(self):
        df = pd.DataFrame({"Steps": [0.0], "ActivityClass": [0.0], "SkinTemperature": [0.0]})
        apply_zero_rules(df)
        self.assertEqual(df["Steps"].iloc[0], 0.0)
        self.assertEqual(df["ActivityClass"].iloc[0], 0.0)
        self.assertEqual(df["SkinTemperature"].iloc[0], 0.0)

    def test_nonzero_values_untouched(self):
        df = pd.DataFrame({"HR": [72.0, 0.0, 65.0]})
        apply_zero_rules(df)
        self.assertEqual(df["HR"].iloc[0], 72.0)
        self.assertTrue(pd.isna(df["HR"].iloc[1]))
        self.assertEqual(df["HR"].iloc[2], 65.0)

    def test_masking_is_configurable_and_reversible(self):
        # disabling masking must retain the suspected zeros (retain-vs-mask check);
        # counts are still returned so the (avoided) effect stays auditable.
        df = pd.DataFrame({"HR": [0.0], "BloodPulseWave": [0.0]})
        converted = apply_zero_rules(df, enabled=False)
        self.assertEqual(converted, {"HR": 1, "BloodPulseWave": 1})
        self.assertEqual(df["HR"].iloc[0], 0.0)
        self.assertEqual(df["BloodPulseWave"].iloc[0], 0.0)


class TestDeviceRange(unittest.TestCase):
    def test_counts_but_does_not_modify(self):
        df = pd.DataFrame({"SkinTemperature": [-5.0, 22.0, 70.0]})
        flagged = count_out_of_device_range(df)
        self.assertEqual(flagged["SkinTemperature"], 2)
        # values must be unchanged (flagging only)
        self.assertEqual(df["SkinTemperature"].tolist(), [-5.0, 22.0, 70.0])


class TestDayCoverage(unittest.TestCase):
    def test_coverage_computed_before_dropping_empty_rows(self):
        rows = []
        for minute in range(10):
            rows.append({"Timestamp": f"2019-03-14 10:{minute:02d}", "HR": 60.0})
        # 5 fully-empty rows later that day (presumed non-wear)
        for minute in range(5):
            rows.append({"Timestamp": f"2019-03-14 11:{minute:02d}"})
        df = _sensor_frame(rows)
        df, _ = harmonize_schema(df)
        raw_empty = df[list(CANONICAL_CHANNELS)].isna().all(axis=1).to_numpy()
        cov = build_day_coverage(df, subject_id=7, raw_empty=raw_empty)
        self.assertEqual(len(cov), 1)
        self.assertEqual(int(cov["n_rows"].iloc[0]), 15)          # empty rows still counted
        self.assertEqual(int(cov["n_rows_with_data"].iloc[0]), 10)
        self.assertEqual(int(cov["SubjectID"].iloc[0]), 7)


class TestCleanSensorFile(unittest.TestCase):
    def _write(self, text: str) -> Path:
        d = self.enterContext(tempfile.TemporaryDirectory())
        p = Path(d) / "subjectID_99.csv"
        p.write_text(text, encoding="utf-8")
        return p

    def test_end_to_end_cleaning(self):
        header = "Timestamp,HR,Steps,ActivityClass"
        lines = [
            "01.01.19 10:00,70,0,1",   # data row, legitimate Steps zero
            "01.01.19 10:01,,,",       # fully empty -> presumed non-wear
            "01.01.19 10:02,0,5,1",    # HR zero -> impossible -> NaN
            "01.01.19 10:03,80,0,0",   # Steps/ActClass zeros preserved
        ]
        path = self._write("\n".join([header, *lines]) + "\n")
        cleaned, stats, coverage = clean_sensor_file(path)
        pd.testing.assert_frame_equal(cleaned, clean_sensor_file(path)[0])

        self.assertEqual(stats["n_rows_raw"], 4)
        self.assertEqual(stats["n_rows_empty"], 1)
        self.assertEqual(stats["n_rows_stored"], 3)
        self.assertEqual(stats["n_duplicate_timestamps"], 0)
        self.assertEqual(stats["zeros_to_nan"]["HR"], 1)
        self.assertTrue(stats["is_chronological"])

        # IDs preserved and uniform schema
        self.assertTrue((cleaned["SubjectID"] == 99).all())
        self.assertIn("ActivityClass", cleaned.columns)

        # legitimate zeros survive; impossible zero removed
        self.assertEqual(int((cleaned["Steps"] == 0).sum()), 2)
        self.assertTrue(cleaned["HR"].isna().sum() == 1)

        # dtype discipline (memory efficiency)
        self.assertEqual(str(cleaned["HR"].dtype), "float32")
        self.assertEqual(str(cleaned["ActivityClass"].dtype), "Int16")


class TestLabelPolicy(unittest.TestCase):
    def _pro(self) -> pd.DataFrame:
        d1 = pd.Timestamp("2019-03-14").date()
        d2 = pd.Timestamp("2019-03-15").date()

        def row(q, dt, q1=None, choice=None, q3=None, q4=None, day=d1):
            return {"SubjectID": 3, "DateTime": pd.Timestamp(dt), "tz": "UTC",
                    "local_date": day, "question": q, "Q1_value": q1,
                    "Q3_ord": q3, "Q4_ord": q4, "PROanswer_choice": choice}

        rows = [
            # day 1: two conflicting Q1 answers -> last (7) wins
            row("Q1", "2019-03-14 09:00", q1=3.0),
            row("Q1", "2019-03-14 20:00", q1=7.0),
            # secondary questions are separate rows (as in the raw long format)
            row("Q2", "2019-03-14 20:00", choice="Worse"),
            row("Q3", "2019-03-14 20:00", choice="Regularly", q3=2.0, q4=2.0),
            row("Q4", "2019-03-14 20:00", choice="Sometimes", q3=1.0, q4=1.0),
            row("Q5", "2019-03-14 20:00", choice="Yes"),
            # day 2: single valid Q1
            row("Q1", "2019-03-15 08:00", q1=5.0, day=d2),
        ]
        return pd.DataFrame(rows)

    def test_last_valid_q1_is_primary(self):
        pro = self._pro()
        assessments, audit = build_day_assessments(pro)
        d1 = assessments[assessments["day"] == pd.Timestamp("2019-03-14")].iloc[0]
        self.assertEqual(d1["Q1_fatigue"], 7.0)
        self.assertEqual(d1["Q1_valid"], True)
        self.assertEqual(d1["n_Q1_answers"], 2)
        self.assertEqual(d1["Q1_conflict"], True)
        # sensitivity alternatives retained
        self.assertEqual(d1["Q1_first"], 3.0)
        self.assertAlmostEqual(d1["Q1_mean"], 5.0)
        # cutoff == the chosen (last) answer's timestamp
        self.assertEqual(d1["cutoff_local"], pd.Timestamp("2019-03-14 20:00"))
        # audit records the repeated day locally
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit[0]["chosen_value"], 7.0)

    def test_secondary_targets_attached(self):
        assessments, _ = build_day_assessments(self._pro())
        d1 = assessments[assessments["day"] == pd.Timestamp("2019-03-14")].iloc[0]
        self.assertEqual(d1["Q2_trend"], "Worse")
        self.assertEqual(d1["Q3_physical_ord"], 2.0)
        self.assertEqual(d1["Q4_mental_ord"], 1.0)
        self.assertEqual(d1["Q5_sport"], "Yes")

    def test_synthetic_q1_boundaries(self):
        from fatigue.data.preprocess import Q1_PREFIX, clean_pro

        rows = pd.DataFrame(dict(
            SubjectID=1, DateTime=pd.date_range("2020-01-01", periods=5),
            Timezone="UTC", PROquestion=Q1_PREFIX, PROanswer_choice=None,
            PROanswer_value=[0, 1, 10, 11, "invalid"],
        ))
        with patch("fatigue.data.preprocess.load_pro", return_value=rows):
            pro, stats = clean_pro()
        self.assertEqual(pro.Q1_value.dropna().tolist(), [1, 10])
        self.assertEqual(stats["questions"]["Q1"]["invalid_or_missing"], 3)

    @requires_cohort
    def test_clean_pro_enforces_q1_range(self):
        from fatigue.data.preprocess import clean_pro

        pro, stats = clean_pro(RAW_DIR)
        q1 = pro[pro["question"] == "Q1"]["Q1_value"].dropna()
        self.assertTrue(q1.between(1, 10).all())
        # every row is classified into one of the five question types
        self.assertTrue(pro["question"].isin(["Q1", "Q2", "Q3", "Q4", "Q5"]).all())
        self.assertEqual(stats["questions"]["Q1"]["valid_numeric"], int(len(q1)))


class TestTemporalAlignment(unittest.TestCase):
    def _cleaned_day(self, start_hour: int, n_minutes: int) -> pd.DataFrame:
        base = pd.Timestamp("2019-03-14") + pd.Timedelta(hours=start_hour)
        ts = [base + pd.Timedelta(minutes=m) for m in range(n_minutes)]
        df = pd.DataFrame({"Timestamp": ts, "SubjectID": np.int16(1)})
        for ch in CONTINUOUS_CHANNELS:
            df[ch] = 60.0
        df["ActivityClass"] = np.int16(1)
        return df

    def _assessment(self, cutoff_local: str, tz: str = "UTC") -> pd.DataFrame:
        cutoff = pd.Timestamp(cutoff_local)
        offset = {"UTC": 0, "CET": 1, "CEST": 2}[tz]
        return pd.DataFrame([{
            "SubjectID": np.int16(1),
            "day": pd.Timestamp("2019-03-14"),
            "cutoff_local": cutoff,
            "tz": tz,
            "tz_offset_hours": offset,
            "cutoff_utc": cutoff - pd.Timedelta(hours=offset),
        }])

    def test_only_pre_cutoff_rows_are_eligible(self):
        cleaned = self._cleaned_day(0, 1440)          # whole day, minute resolution
        assess = self._assessment("2019-03-14 20:00")
        res = align_sensor_to_assessments(cleaned, assess)
        # rows from 00:00 to 20:00 inclusive == 1201
        self.assertEqual(int(res["n_eligible_rows"].iloc[0]), 1201)
        self.assertEqual(float(res["pre_window_minutes"].iloc[0]), 1200.0)

    def test_no_post_assessment_rows_when_data_starts_after_cutoff(self):
        cleaned = self._cleaned_day(21, 120)          # data only after 20:00
        assess = self._assessment("2019-03-14 20:00")
        res = align_sensor_to_assessments(cleaned, assess)
        self.assertEqual(int(res["n_eligible_rows"].iloc[0]), 0)
        self.assertEqual(int(res["n_eligible_valid_rows"].iloc[0]), 0)

    def test_timezone_offset_moves_the_cutoff(self):
        # CET cutoff 20:00 local -> 19:00 UTC, so the naive 19:00-20:00 rows
        # are excluded from eligibility.
        cleaned = self._cleaned_day(0, 1440)
        assess = self._assessment("2019-03-14 20:00", tz="CET")
        res = align_sensor_to_assessments(cleaned, assess)
        self.assertEqual(int(res["n_eligible_rows"].iloc[0]), 19 * 60 + 1)

    def test_low_coverage_day_is_below_eligibility_threshold(self):
        cleaned = self._cleaned_day(19, 60)           # 1h of data at 19:00
        assess = self._assessment("2019-03-14 20:00")
        res = align_sensor_to_assessments(cleaned, assess)
        cov = float(res["pre_assessment_coverage"].iloc[0])
        self.assertLess(cov, PRE_ASSESSMENT_COVERAGE_MIN)


class TestTimezoneSensitivity(unittest.TestCase):
    """The sensor clock is unlabelled. At the **observation (row) level** the UTC
    basis selects no more rows than the local basis (it is the stricter window),
    and BOTH remain leak-free. At the *assessment* level the two eligible sets
    are NOT nested - see ``TestTimezoneReconciliation``."""

    def _cleaned_full_day(self) -> pd.DataFrame:
        ts = [pd.Timestamp("2019-03-14") + pd.Timedelta(minutes=m) for m in range(1440)]
        df = pd.DataFrame({"Timestamp": ts, "SubjectID": np.int16(1)})
        for ch in CONTINUOUS_CHANNELS:
            df[ch] = 60.0
        df["ActivityClass"] = np.int16(1)
        return df

    def _assess(self, tz: str, cutoff_local: str = "2019-03-14 20:00") -> pd.DataFrame:
        cutoff = pd.Timestamp(cutoff_local)
        off = TZ_OFFSET_HOURS[tz]
        return pd.DataFrame([{
            "SubjectID": np.int16(1),
            "day": pd.Timestamp("2019-03-14"),
            "cutoff_local": cutoff,
            "tz": tz,
            "tz_offset_hours": off,
            "cutoff_utc": cutoff - pd.Timedelta(hours=off),
        }])

    def test_utc_basis_is_stricter_and_local_basis_is_superset(self):
        cleaned = self._cleaned_full_day()
        expected = {"UTC": 20 * 60 + 1, "CET": 19 * 60 + 1, "CEST": 18 * 60 + 1}
        for tz, exp in expected.items():
            res = align_sensor_to_assessments(cleaned, self._assess(tz))
            self.assertEqual(int(res["n_eligible_rows"].iloc[0]), exp, tz)
            # local basis always uses the full local window (upper bound)
            self.assertEqual(int(res["local_n_eligible_rows"].iloc[0]), 20 * 60 + 1, tz)
            self.assertGreaterEqual(
                int(res["local_n_eligible_rows"].iloc[0]),
                int(res["n_eligible_rows"].iloc[0]),
            )

    def test_no_row_after_utc_cutoff_is_ever_eligible(self):
        cleaned = self._cleaned_full_day()
        res = align_sensor_to_assessments(cleaned, self._assess("CEST"))
        # CEST 20:00 local -> 18:00 UTC; the naive 18:00 row is eligible, 18:01 is not
        self.assertEqual(int(res["n_eligible_rows"].iloc[0]), 18 * 60 + 1)

    def test_zero_offset_tz_makes_both_bases_identical(self):
        cleaned = self._cleaned_full_day()
        res = align_sensor_to_assessments(cleaned, self._assess("UTC"))
        self.assertEqual(
            int(res["n_eligible_rows"].iloc[0]),
            int(res["local_n_eligible_rows"].iloc[0]),
        )


class TestDstAndMidnightBoundaries(unittest.TestCase):
    def test_dst_transition_shifts_the_utc_cutoff(self):
        d_cet = pd.Timestamp("2018-03-24").date()   # last CET day in the archive
        d_cest = pd.Timestamp("2018-03-26").date()  # first CEST day
        rows = [
            {"SubjectID": 23, "question": "Q1", "local_date": d_cet,
             "DateTime": pd.Timestamp("2018-03-24 20:00"), "tz": "CET",
             "Q1_value": 5.0, "PROanswer_choice": None},
            {"SubjectID": 23, "question": "Q1", "local_date": d_cest,
             "DateTime": pd.Timestamp("2018-03-26 20:00"), "tz": "CEST",
             "Q1_value": 4.0, "PROanswer_choice": None},
        ]
        t = build_target_day_table(pd.DataFrame(rows), "Q1").sort_values("day")
        self.assertEqual(t["tz_offset_hours"].tolist(), [1, 2])  # CET=+1, CEST=+2
        self.assertEqual(t["cutoff_utc"].iloc[0], pd.Timestamp("2018-03-24 19:00"))
        self.assertEqual(t["cutoff_utc"].iloc[1], pd.Timestamp("2018-03-26 18:00"))

    def test_midnight_transition_excludes_previous_day_rows(self):
        ts = [pd.Timestamp("2019-03-13 23:50")]                      # previous day
        ts += [pd.Timestamp("2019-03-14") + pd.Timedelta(minutes=m) for m in range(31)]
        df = pd.DataFrame({"Timestamp": ts, "SubjectID": np.int16(1)})
        for ch in CONTINUOUS_CHANNELS:
            df[ch] = 60.0                                            # prev-day row has data too
        df["ActivityClass"] = np.int16(1)
        assess = pd.DataFrame([{
            "SubjectID": np.int16(1), "day": pd.Timestamp("2019-03-14"),
            "cutoff_local": pd.Timestamp("2019-03-14 00:30"), "tz": "UTC",
            "tz_offset_hours": 0,
            "cutoff_utc": pd.Timestamp("2019-03-14 00:30"),
        }])
        res = align_sensor_to_assessments(df, assess)
        # only the 14th's rows count (31), the previous-day row is date-excluded
        self.assertEqual(int(res["n_eligible_rows"].iloc[0]), 31)
        self.assertEqual(float(res["pre_window_minutes"].iloc[0]), 30.0)


class TestTargetSpecificAlignment(unittest.TestCase):
    def _pro(self) -> pd.DataFrame:
        d = pd.Timestamp("2019-03-14").date()
        rows = [
            {"SubjectID": 5, "question": "Q1", "local_date": d,
             "DateTime": pd.Timestamp("2019-03-14 20:00"), "tz": "UTC",
             "Q1_value": 6.0, "PROanswer_choice": None},
            {"SubjectID": 5, "question": "Q2", "local_date": d,
             "DateTime": pd.Timestamp("2019-03-14 21:30"), "tz": "UTC",
             "Q1_value": None, "PROanswer_choice": "Worse"},
        ]
        return pd.DataFrame(rows)

    def test_each_target_uses_its_own_timestamp_and_scale(self):
        pro = self._pro()
        q1 = build_target_day_table(pro, "Q1")
        q2 = build_target_day_table(pro, "Q2")
        self.assertEqual(q1["cutoff_local"].iloc[0], pd.Timestamp("2019-03-14 20:00"))
        self.assertEqual(q2["cutoff_local"].iloc[0], pd.Timestamp("2019-03-14 21:30"))
        self.assertEqual(float(q1["value"].iloc[0]), 6.0)   # original 1-10 scale
        self.assertEqual(q2["value"].iloc[0], "Worse")       # original ordinal label

    def test_q1_cutoff_is_not_reused_for_other_targets(self):
        pro = self._pro()
        q1_cut = build_target_day_table(pro, "Q1")["cutoff_local"].iloc[0]
        q2_cut = build_target_day_table(pro, "Q2")["cutoff_local"].iloc[0]
        self.assertGreater(q2_cut, q1_cut)  # Q2 answered later -> later cutoff


@requires_cohort
class TestDeterminism(unittest.TestCase):
    def test_sensor_cleaning_is_deterministic(self):
        path = RAW_DIR / "subjectID_1.csv"
        a, _, _ = clean_sensor_file(path)
        b, _, _ = clean_sensor_file(path)
        pd.testing.assert_frame_equal(a, b)


@requires_cohort
class TestOutputIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pday = pd.read_parquet(PROCESSED_DIR / "participant_day.parquet")
        cls.report = json.loads(
            (PROJECT_ROOT / "reports" / "phase2_preprocessing_report.json").read_text("utf-8")
        )

    def test_one_row_per_subject_day(self):
        dup = self.pday.duplicated(subset=["SubjectID", "day"]).sum()
        self.assertEqual(int(dup), 0)

    def test_eligible_rows_are_fully_consistent(self):
        el = self.pday[self.pday["ELIGIBLE"]]
        self.assertTrue(el["Q1_valid"].all())
        self.assertTrue(el["has_sensor_day"].all())
        self.assertTrue((el["pre_assessment_coverage"] >= PRE_ASSESSMENT_COVERAGE_MIN).all())
        self.assertFalse(el["Q1_fatigue"].isna().any())

    def test_eligible_targets_in_valid_range(self):
        el = self.pday[self.pday["ELIGIBLE"]]
        self.assertTrue(el["Q1_fatigue"].between(1, 10).all())

    def test_report_matches_outputs(self):
        n_el = int(self.pday["ELIGIBLE"].sum())
        self.assertEqual(self.report["summary"]["n_eligible_assessments"], n_el)
        self.assertEqual(
            self.report["summary"]["n_eligible_subjects"],
            int(self.pday.loc[self.pday["ELIGIBLE"], "SubjectID"].nunique()),
        )

    def test_final_count_is_not_forced(self):
        n_el = int(self.pday["ELIGIBLE"].sum())
        # honesty check: the count is emergent, not pinned to the paper's numbers
        self.assertNotIn(n_el, (405, 406))

    def test_all_participant_outputs_present(self):
        sensor_files = sorted((INTERIM_DIR / "sensor_clean").glob("subjectID_*.parquet"))
        self.assertEqual(len(sensor_files), 28)
        for p in (INTERIM_DIR / "pro_clean.parquet", INTERIM_DIR / "day_coverage.parquet"):
            self.assertTrue(p.exists(), p)


@unittest.skipUnless(
    (PROJECT_ROOT / "reports" / "phase2_preprocessing_report.json").exists(),
    "Phase 2 report not generated yet (run scripts/preprocess_dataset.py)",
)
class TestTimezoneReconciliation(unittest.TestCase):
    """Task 1: the two eligible sets are reconciled set-theoretically, and the
    primary (UTC-normalised cutoff) selection is verified to be contained in the
    local selection at the observation (row) level - i.e. the sensor observations
    the primary cut keeps satisfy BOTH timezone interpretations, not merely that
    the assessment counts are lower."""

    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(
            (PROJECT_ROOT / "reports" / "phase2_preprocessing_report.json").read_text("utf-8")
        )
        cls.tz = cls.report["timezone"]

    def test_reconciled_counts_are_arithmetically_consistent(self):
        tz = self.tz
        # both + only_xxx must partition each interpretation's eligible total.
        self.assertEqual(
            tz["eligible_both_interpretations"] + tz["eligible_only_utc"],
            tz["eligible_sensor_as_utc"],
        )
        self.assertEqual(
            tz["eligible_both_interpretations"] + tz["eligible_only_local"],
            tz["eligible_sensor_as_local"],
        )
        # net difference is defined as local - utc.
        self.assertEqual(
            tz["net_difference_local_minus_utc"],
            tz["eligible_sensor_as_local"] - tz["eligible_sensor_as_utc"],
        )
        # the subset flag must agree with the only-UTC residual.
        self.assertEqual(tz["utc_is_subset_of_local"], tz["eligible_only_utc"] == 0)

    @requires_cohort
    def test_report_reconciles_with_saved_outputs(self):
        self.pday = pd.read_parquet(PROCESSED_DIR / "participant_day.parquet")
        utc = self.pday["ELIGIBLE"].to_numpy()
        local = self.pday["ELIGIBLE_LOCAL"].to_numpy()
        self.assertEqual(int(utc.sum()), self.tz["eligible_sensor_as_utc"])
        self.assertEqual(int(local.sum()), self.tz["eligible_sensor_as_local"])
        self.assertEqual(int((utc & local).sum()), self.tz["eligible_both_interpretations"])
        self.assertEqual(int((utc & ~local).sum()), self.tz["eligible_only_utc"])
        self.assertEqual(int((local & ~utc).sum()), self.tz["eligible_only_local"])

    @requires_cohort
    def test_sets_not_nested_but_rowwise_contained(self):
        self.pday = pd.read_parquet(PROCESSED_DIR / "participant_day.parquet")
        # At the assessment level the sets are NOT nested (the coverage
        # denominator differs between bases) ...
        self.assertFalse(self.tz["utc_is_subset_of_local"])
        # ... yet at the observation level the UTC basis never selects more rows
        # nor a longer window than the local basis: every sensor observation the
        # primary cut keeps is pre-assessment under BOTH interpretations.
        ok = (
            self.pday["pre_window_minutes"].notna()
            & self.pday["local_pre_window_minutes"].notna()
        )
        self.assertTrue(
            (self.pday.loc[ok, "n_eligible_rows"]
             <= self.pday.loc[ok, "local_n_eligible_rows"]).all()
        )
        self.assertTrue(
            (self.pday.loc[ok, "pre_window_minutes"]
             <= self.pday.loc[ok, "local_pre_window_minutes"]).all()
        )


# Tokens that must never appear in a *public* report (participant-level detail).
# NOTE: references to the *generic* local audit filenames
# (e.g. `data/interim/phase1_participant_audit.json`) are allowed - they document
# where the detail lives and are not participant-identifying.
_FORBIDDEN_PUBLIC_TOKENS: tuple[str, ...] = (
    "subjectID_", '"subjects"', "days_per_subject", "pro_timezone_by_subject",
    "columns_added_by_file", "alignment_by_subject", "integrity_files",
)


class TestPublicReportPrivacy(unittest.TestCase):
    """Task 3: the public reports are aggregate-only, for BOTH Phase 1 and
    Phase 2, while the aggregate statistics and findings are preserved."""

    P1_JSON = PROJECT_ROOT / "reports" / "phase1_dataset_profile.json"
    P2_JSON = PROJECT_ROOT / "reports" / "phase2_preprocessing_report.json"

    def _public_files(self) -> list[Path]:
        return [
            self.P1_JSON,
            PROJECT_ROOT / "reports" / "phase1_dataset_profile.md",
            self.P2_JSON,
            PROJECT_ROOT / "reports" / "phase2_preprocessing_report.md",
        ]

    def test_no_participant_identifiers_in_public_reports(self):
        for path in self._public_files():
            if not path.exists():
                self.skipTest(f"{path.name} not generated")
            text = path.read_text("utf-8")
            for token in _FORBIDDEN_PUBLIC_TOKENS:
                self.assertNotIn(token, text, f"{token!r} leaked into {path.name}")

    def test_public_reports_preserve_aggregate_statistics(self):
        if not (self.P1_JSON.exists() and self.P2_JSON.exists()):
            self.skipTest("reports not generated")
        p1 = json.loads(self.P1_JSON.read_text("utf-8"))
        p2 = json.loads(self.P2_JSON.read_text("utf-8"))

        # Phase 1: aggregate integrity + PRO views kept, per-subject detail dropped.
        self.assertIn("integrity", p1)
        self.assertIn("pro", p1)
        self.assertNotIn("subjects", p1)

        # Phase 2: reconciliation keys kept, per-subject detail dropped.
        self.assertNotIn("subjects", p2)
        self.assertIn("timezone", p2)
        for key in (
            "eligible_both_interpretations", "eligible_only_utc",
            "eligible_only_local", "net_difference_local_minus_utc",
        ):
            self.assertIn(key, p2["timezone"])
        # headline scientific findings preserved.
        self.assertGreater(p2["summary"]["n_eligible_assessments"], 0)
        # TestOutputIntegrity.test_report_matches_outputs checks the private table.
        self.assertEqual(p2["summary"]["n_eligible_assessments"],
                         p2["timezone"]["eligible_sensor_as_utc"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
