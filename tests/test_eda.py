"""Lightweight automated tests for the Phase 3 EDA pipeline.

Run with the stdlib runner (no extra dependency required):

    python -m unittest discover -s tests -v

The suite mirrors ``tests/test_preprocess.py``:

* **Unit tests** on the pure numeric helpers (describe / correlations /
  BH-FDR / ICC / participant-clustered bootstrap) using synthetic in-memory
  data - fast and raw-data independent.
* **Integration tests** that inspect the *saved* Phase 3 outputs. They are
  skipped automatically when the pipeline has not been run yet.

The tests assert the scientifically important Phase-3 guarantees: the analysis
still targets **389 eligible assessments from 27 participants**, per-target
alignment feasibility is reported separately from valid labels, the timezone
sensitivity sets are reconciled (and are NOT nested), missingness covers the
categorical ``ActivityClass`` as well as the continuous channels, and the
**public reports remain aggregate-only** (no participant identifiers).
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fatigue.data.eda import (  # noqa: E402
    bh_adjust,
    bootstrap_spearman_ci,
    describe,
    icc_oneway,
    pearson,
    spearman,
)

PHASE3_JSON = PROJECT_ROOT / "reports" / "phase3_eda_report.json"
PHASE3_MD = PROJECT_ROOT / "reports" / "phase3_eda_report.md"


# =============================================================================
# Unit tests - numeric helpers
# =============================================================================
class TestDescribe(unittest.TestCase):
    def test_basic_moments_use_sample_std(self):
        d = describe([1, 2, 3, 4, 5])
        self.assertEqual(d["n"], 5)
        self.assertEqual(d["mean"], 3.0)
        self.assertEqual(d["median"], 3.0)
        self.assertEqual(d["q1"], 2.0)
        self.assertEqual(d["q3"], 4.0)
        self.assertEqual(d["iqr"], 2.0)
        # sample (ddof=1) std, not the population std
        self.assertAlmostEqual(d["std"], float(np.std([1, 2, 3, 4, 5], ddof=1)), places=3)

    def test_symmetric_sample_has_zero_skew(self):
        self.assertAlmostEqual(describe([1, 2, 3, 4, 5])["skew"], 0.0, places=3)

    def test_right_skew_is_positive(self):
        self.assertGreater(describe([1, 1, 1, 1, 1, 2, 10])["skew"], 0.0)

    def test_nan_and_inf_are_ignored(self):
        d = describe([1.0, np.nan, 3.0, np.inf, 5.0])
        self.assertEqual(d["n"], 3)
        self.assertEqual(d["mean"], 3.0)

    def test_empty_sample_is_json_safe(self):
        d = describe([])
        self.assertEqual(d["n"], 0)
        for k, v in d.items():
            if k != "n":
                self.assertIsNone(v, k)


class TestCorrelations(unittest.TestCase):
    def test_spearman_perfect_monotonic(self):
        rho, p = spearman([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
        self.assertAlmostEqual(rho, 1.0, places=6)
        self.assertLess(p, 1e-3)

    def test_pearson_perfect_linear(self):
        r, _ = pearson([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
        self.assertAlmostEqual(r, 1.0, places=6)

    def test_negative_association_sign(self):
        rho, _ = spearman([1, 2, 3, 4, 5], [10, 8, 6, 4, 2])
        self.assertAlmostEqual(rho, -1.0, places=6)

    def test_constant_vector_returns_nan(self):
        rho, p = spearman([1, 1, 1, 1], [1, 2, 3, 4])
        self.assertTrue(np.isnan(rho))
        self.assertTrue(np.isnan(p))

    def test_pairwise_missing_is_dropped(self):
        rho, _ = spearman([1, np.nan, 3, 4, 5], [2, 4, 6, np.nan, 10])
        # only 3 finite pairs remain -> still a valid perfect monotone
        self.assertAlmostEqual(rho, 1.0, places=6)


class TestMultipleComparisonCorrection(unittest.TestCase):
    def test_bh_adjust_is_monotone_and_bounded(self):
        # order must be preserved and adjusted p-values never decrease with rank
        adj = bh_adjust([0.04, 0.01, 0.03])
        self.assertAlmostEqual(adj[1], 0.03, places=6)  # smallest p, rank 1
        self.assertAlmostEqual(adj[2], 0.04, places=6)  # 0.03 stays >= previous
        self.assertAlmostEqual(adj[0], 0.04, places=6)  # largest p
        self.assertTrue((adj >= 0).all() and (adj <= 1).all())

    def test_bh_adjust_preserves_nan(self):
        adj = bh_adjust([0.01, np.nan, 0.02])
        self.assertTrue(np.isnan(adj[1]))
        self.assertTrue(np.isfinite(adj[0]) and np.isfinite(adj[2]))


class TestICC(unittest.TestCase):
    def test_perfectly_separated_groups_give_icc_near_one(self):
        # zero within-group variance -> ICC(1,1) == 1
        groups = ["a"] * 5 + ["b"] * 5
        values = [0.0] * 5 + [10.0] * 5
        out = icc_oneway(values, groups)
        self.assertIsNotNone(out)
        self.assertAlmostEqual(out["icc_1_1"], 1.0, places=3)

    def test_single_group_returns_none(self):
        self.assertIsNone(icc_oneway([1, 2, 3], ["a", "a", "a"]))


class TestParticipantClusteredBootstrap(unittest.TestCase):
    def _frame(self):
        rng = np.random.default_rng(0)
        subjects, x, y = [], [], []
        for s in range(5):
            base = s * 0.5
            for _ in range(8):
                subjects.append(s)
                x.append(base + rng.normal())
                y.append(base + rng.normal())
        return np.array(x), np.array(y), np.array(subjects)

    def test_ci_is_ordered_and_reproducible(self):
        x, y, subs = self._frame()
        a = bootstrap_spearman_ci(x, y, subs, b=100, seed=7)
        b = bootstrap_spearman_ci(x, y, subs, b=100, seed=7)
        self.assertEqual(a, b)  # deterministic for a fixed seed
        self.assertLessEqual(a["ci_low"], a["ci_high"])

    def test_too_few_participants_returns_empty(self):
        x = np.array([1.0, 2.0, 3.0])
        out = bootstrap_spearman_ci(x, x, np.array([1, 1, 1]), b=50)
        self.assertEqual(out["n_boot"], 0)


# =============================================================================
# Integration tests - saved Phase 3 outputs
# =============================================================================
@unittest.skipUnless(PHASE3_JSON.exists(), "Phase 3 report not generated (run scripts/run_eda.py)")
class TestPrerequisitesAndTargets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(PHASE3_JSON.read_text("utf-8"))

    def test_prerequisites_passed_with_expected_counts(self):
        pre = self.report["prerequisites"]
        self.assertTrue(pre["passed"])
        self.assertEqual(pre["n_eligible_assessments"], 389)
        self.assertEqual(pre["n_eligible_subjects"], 27)
        self.assertEqual(pre["n_cleaned_sensor_files"], 28)

    def test_q1_target_is_on_the_original_1_10_scale(self):
        q1 = self.report["targets"]["Q1"]["eligible_days"]
        self.assertEqual(q1["n"], 389)
        self.assertTrue(q1["within_scale_1_10"])
        self.assertGreaterEqual(q1["min"], 1)
        self.assertLessEqual(q1["max"], 10)
        # frequency table must account for every eligible day
        self.assertEqual(sum(q1["frequency"].values()), q1["n"])

    def test_alignment_feasibility_is_reported_separately_from_valid_labels(self):
        feas = self.report["targets"]["alignment_feasibility"]
        for q in ("Q1", "Q2", "Q3", "Q4", "Q5"):
            self.assertIn(q, feas)
            blk = feas[q]
            self.assertEqual(
                blk["valid_label_rows"] + blk["invalid_or_missing_label_rows"],
                blk["subject_days_with_answer"],
            )


@unittest.skipUnless(PHASE3_JSON.exists(), "Phase 3 report not generated (run scripts/run_eda.py)")
class TestMissingnessAndSensitivity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(PHASE3_JSON.read_text("utf-8"))

    def test_missingness_covers_continuous_channels_and_activity_class(self):
        miss = self.report["missingness"]["per_channel_missingness"]
        # the categorical ActivityClass must be present (regression guard for the
        # earlier KeyError that iterated the continuous-only channel dict)
        self.assertIn("ActivityClass", miss)
        for c in ("HR", "HRV", "RESP", "Steps", "SkinTemperature"):
            self.assertIn(c, miss)

    def test_timezone_sets_reconcile_and_are_not_nested(self):
        tz = self.report["sensitivity"]["timezone"]
        # arithmetic reconciliation of the two leak-free interpretations
        self.assertEqual(tz["both"] + tz["only_utc"], tz["eligible_utc"])
        self.assertEqual(tz["both"] + tz["only_local"], tz["eligible_local"])
        self.assertEqual(tz["eligible_utc"], 389)
        self.assertEqual(tz["eligible_local"], 399)
        self.assertEqual(tz["only_utc"], 1)
        self.assertEqual(tz["only_local"], 11)
        # not nested: both residual sets are non-empty
        self.assertGreater(tz["only_utc"], 0)
        self.assertGreater(tz["only_local"], 0)

    def test_coverage_threshold_flags_20pct_as_primary(self):
        rows = self.report["sensitivity"]["coverage_threshold"]["rows"]
        primary = [r for r in rows if r["is_primary"]]
        self.assertEqual(len(primary), 1)
        self.assertAlmostEqual(primary[0]["threshold"], 0.20, places=6)


_FORBIDDEN_PUBLIC_TOKENS: tuple[str, ...] = (
    "subjectID_", '"subject_id"', "days_per_subject", "pro_timezone_by_subject",
    "alignment_by_subject", "columns_added_by_file", "integrity_files",
)


class TestPublicReportPrivacy(unittest.TestCase):
    """The Phase 3 public reports are aggregate-only: no participant identifiers
    leak, while the aggregate scientific headline is preserved."""

    def test_no_participant_identifiers_in_public_reports(self):
        for path in (PHASE3_JSON, PHASE3_MD):
            if not path.exists():
                self.skipTest(f"{path.name} not generated")
            text = path.read_text("utf-8")
            for token in _FORBIDDEN_PUBLIC_TOKENS:
                self.assertNotIn(token, text, f"{token!r} leaked into {path.name}")

    def test_public_report_preserves_aggregate_findings(self):
        if not PHASE3_JSON.exists():
            self.skipTest("Phase 3 report not generated")
        report = json.loads(PHASE3_JSON.read_text("utf-8"))
        self.assertEqual(report["summary"]["n_eligible_assessments"], 389)
        self.assertEqual(report["summary"]["n_eligible_subjects"], 27)
        self.assertTrue(report["summary"]["raw_checksums_all_verified"])
        self.assertEqual(report["validation_status"]["privacy_public_aggregate_only"], "PASS")
        # participant-level detail must live outside the public report: the public
        # block holds aggregates only, never the per-participant records
        self.assertIn("local_artifacts", report)
        pub = json.dumps(report["participant_level"])
        self.assertNotIn('"per_participant"', pub)
        self.assertNotIn('"subject_id"', pub)


if __name__ == "__main__":
    unittest.main(verbosity=2)
