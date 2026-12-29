"""Validation-only explanation contracts and public aggregate boundaries."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd

from tests.validation_support import requires_cohort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fatigue.explain import regression as xai


class ExplanationTests(unittest.TestCase):
    def test_joint_shuffle_preserves_channel_relationships(self):
        X = pd.DataFrame({"HR_mean": np.arange(12.), "HR_max": np.arange(12.) + 2})
        original = X.copy()
        pipe = Mock()
        pipe.predict.side_effect = lambda v: (v.HR_max - v.HR_mean).to_numpy()
        blocks = {"joint": list(X), "single": ["HR_mean"]}
        args = (pipe, X, np.full(12, 2.), np.arange(12) % 3, blocks, 42)
        result = xai.permutation_scores(*args)
        self.assertAlmostEqual(result["joint"], 0)
        self.assertGreater(result["single"], 0)
        self.assertEqual(result, xai.permutation_scores(*args))
        pd.testing.assert_frame_equal(X, original)

    def test_signed_stability_and_participant_weighting(self):
        s = xai.stability([{"a": 1, "b": -1}, {"a": -1, "b": 1}], [1, 3])
        self.assertEqual(s["mean_rank_correlation"], -1)
        self.assertEqual(s["importance"]["a"]["delta_mae"], -0.5)
        self.assertEqual(s["importance"]["a"]["positive_folds"], 1)

    def test_probe_grid_comes_only_from_training(self):
        train = pd.DataFrame({c: np.arange(101.) for c in xai.PROBES})
        valid = pd.DataFrame({c: [-100., 1000.] for c in xai.PROBES})
        pipe = Mock()
        pipe.predict.side_effect = lambda frame: frame.HR_mean.to_numpy()
        curves = xai.sensitivity(pipe, train, valid)
        np.testing.assert_allclose(curves["HR_mean"], [xai.QUANTILES] * 2)
        np.testing.assert_allclose(curves["SkinTemperature_mean"][:, 0], valid.HR_mean)

    def test_participant_overlap_fails_before_fitting(self):
        meta = pd.DataFrame(dict(SubjectID=[1, 1], fold=[0, 1], y_true=[3, 4]))
        meta["pred_ridge@full"] = 3
        with self.assertRaisesRegex(ValueError, "overlapping"):
            xai.explain_model("ridge", pd.DataFrame({"HR_mean": [1, 2]}), meta)

    @requires_cohort
    def test_explanations_match_frozen_manifest(self):
        data = pd.read_parquet(xai.PRIVATE)
        self.assertTrue(data.SubjectID.map(xai.development_folds()).equals(data.fold))

    @unittest.skipUnless(xai.PRIVATE.exists(), "Build Phase 11 first")
    def test_oof_identity_shap_and_sensitivity(self):
        data = pd.read_parquet(xai.PRIVATE)
        report = xai.load_report()
        saved = pd.read_parquet(xai.INTERIM_DIR / "phase7_oof_predictions.parquet")
        self.assertEqual(len(data), 636)
        for name in xai.MODELS:
            part = data.loc[data.model == name].reset_index(drop=True)
            pd.testing.assert_frame_equal(part[xai.KEY], saved[xai.KEY])
            np.testing.assert_allclose(part.prediction, saved[f"pred_{name}@full"])
            shap = part.filter(regex="^shap_")
            self.assertEqual(shap.shape, (318, 128))
            self.assertTrue(np.isfinite(shap).all().all())
            np.testing.assert_allclose(part.expected + shap.sum(axis=1), part.prediction, atol=1e-6)
            for c in xai.PROBES:
                delta = part["sensitivity_" + c].abs().groupby(part.SubjectID).mean().mean()
                self.assertAlmostEqual(delta, report["models"][name]["mean_absolute_sensitivity"][c], 6)

    @unittest.skipUnless(xai.REPORT.with_suffix(".json").exists(), "Build Phase 11 first")
    def test_aggregate_interface_and_notebook(self):
        r = xai.load_report()
        features = [c for cols in r["feature_groups"].values() for c in cols]
        self.assertEqual(len(features), 128)
        self.assertEqual(len(set(features)), 128)
        for m in r["models"].values():
            self.assertEqual(set(m["features"]["importance"]), set(features))
            self.assertEqual(set(m["groups"]["importance"]), set(r["feature_groups"]))
            self.assertEqual(set(m["mean_absolute_shap"]), set(features))
        for ext in (".md", ".json"):
            text = xai.REPORT.with_suffix(ext).read_text(encoding="utf-8")
            for field in ("SubjectID", "y_true", "2018-", "pred_ridge@full"):
                self.assertNotIn(field, text)
        path = Path(__file__).resolve().parents[1] / "notebooks/08_explainable_ai.ipynb"
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        code = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        self.assertIn("load_report()", code)
        for term in ("read_parquet", "run_explanations(", ".fit(", "PRIVATE"):
            self.assertNotIn(term, code)
