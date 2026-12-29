"""Frozen Phase 16 Q1 checks, outcome-blind prediction and aggregate scoring."""
import json

import numpy as np
import pandas as pd

from fatigue.data import features
from fatigue.models import advanced, preprocessing
from fatigue.models.baselines import participant_macro_metrics, regression_metrics

KEY = ["SubjectID", "day"]
MODELS = ("extra_trees", "ridge")
METHODS = (*MODELS, "median", "mean")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_reconstruction(rebuilt, stored):
    """Allow only lossless seconds/milliseconds alignment of the Phase 4 day key."""
    units = (np.dtype("datetime64[s]"), np.dtype("datetime64[ms]"))
    for frame in (rebuilt, stored):
        require(frame.columns.is_unique and "day" in frame and frame.day.dtype in units
                and frame.day.notna().all(), "invalid Phase 4 day schema")
    aligned = rebuilt.day.astype(stored.day.dtype)
    require(aligned.astype(rebuilt.day.dtype).equals(rebuilt.day), "lossy day conversion")
    require(aligned.equals(stored.day) and aligned.equals(aligned.dt.normalize()),
            "Phase 4 day mismatch")
    comparison = rebuilt.copy()
    comparison["day"] = aligned
    require(comparison.equals(stored), "Phase 4 reconstruction")


def verified_inputs():
    """Rebuild in memory for parity only. Never assign splits or export labels."""
    splits = pd.read_parquet(preprocessing.ASSESSMENT_SPLIT_PARQUET)
    summary = json.loads(preprocessing.REPORT_JSON.read_text("utf-8"))["summary"]
    require(preprocessing._content_hash(splits.fold.to_numpy()) == summary["fold_assignment_hash"],
            "Phase 5 assignment hash")
    table = preprocessing.load_features()
    require(table[KEY].equals(splits[KEY]) and not table.duplicated(KEY).any()
            and not table[KEY].isna().any().any(), "assessment keys")
    require(table.basis.eq("utc").all() and features.PRIMARY_COVERAGE == 0.2, "sensor basis")
    for path in features.cleaned_file_list():
        ids = pd.read_parquet(path, columns=["SubjectID"]).SubjectID
        require(len(ids) and ids.eq(int(path.stem.split("_")[-1])).all(), "sensor identity")
    rebuilt = features.build_features()
    verify_reconstruction(rebuilt, table)
    X, y, groups, folds, meta, parts, excluded = advanced.load_dev_set()
    dev = splits.loc[splits.split == "dev"].reset_index(drop=True)
    test = splits.loc[splits.split == "holdout"].reset_index(drop=True)
    require(parts["frozen"] and parts["split_rule"] == preprocessing.SPLIT_RULE
            and len(dev) == 318 and len(test) == excluded == 71
            and len(parts["dev"]) == dev.SubjectID.nunique() == 22
            and len(parts["holdout"]) == test.SubjectID.nunique() == 5
            and set(parts["dev"]) == set(groups) == set(dev.SubjectID)
            and set(parts["holdout"]) == set(test.SubjectID)
            and not set(groups).intersection(test.SubjectID)
            and set(folds) == set(range(5)) and np.array_equal(dev.fold, folds)
            and test.fold.eq(-1).all() and dev[KEY].equals(meta[KEY]), "frozen cohort")
    require(list(X) == features.predictor_columns(rebuilt) and X.shape == (318, 128)
            and set(X) == set(features.feature_dictionary()) - set(features.NON_PREDICTOR_COLUMNS),
            "feature schema")
    saved = pd.read_parquet(advanced.OOF_PARQUET)
    require(saved[KEY + ["fold"]].equals(dev[KEY + ["fold"]])
            and np.array_equal(y, saved.y_true), "Phase 7 development rows")
    for name in MODELS:
        model = advanced.make_model(name)
        params = model.named_steps["model"].get_params()
        expected = (dict(n_estimators=300, max_depth=4, min_samples_leaf=5,
                         max_features="sqrt", random_state=42, n_jobs=2)
                    if name == "extra_trees" else dict(alpha=100))
        require(all(params[k] == v for k, v in expected.items())
                and model.named_steps["impute"].strategy == "median"
                and model.named_steps["drop_constant"].threshold == 0
                and ("scale" in model.named_steps) == (name == "ridge"), "Phase 7 configuration")
        oof = advanced.oof_predict(name, X, y, folds, n_folds=5)[0]
        require(np.isfinite(oof).all() and np.allclose(
            oof, saved[f"pred_{name}@full"], rtol=0, atol=1e-10), "Phase 7 OOF mismatch")
    predictors = table.loc[splits.split == "holdout", list(X)].astype("float64").reset_index(drop=True)
    return X, y, test[KEY].copy(), predictors


def predict(X, y, predictors):
    require(X.columns.equals(predictors.columns) and X.shape == (318, 128)
            and len(y) == 318 and len(predictors) == 71
            and not set(X).intersection(features.NON_PREDICTOR_COLUMNS), "prediction inputs")
    result = pd.DataFrame(index=range(71))
    for name in MODELS:
        pipeline = advanced.make_model(name)
        pipeline.fit(X, y)
        result[name] = pipeline.predict(predictors)
    result["median"] = np.median(y)
    result["mean"] = np.mean(y)
    require(np.isfinite(result.to_numpy()).all(), "nonfinite predictions")
    return result


def score(frozen, labels):
    require(list(frozen) == KEY + list(METHODS) and len(frozen) == len(labels) == 71
            and frozen.SubjectID.nunique() == 5 and not frozen.duplicated(KEY).any()
            and not frozen[KEY].isna().any().any()
            and np.isfinite(frozen[list(METHODS)].to_numpy()).all(), "prediction contract")
    data = frozen.merge(labels, on=KEY, validate="one_to_one")
    require(len(data) == 71 and data.Q1_fatigue.between(1, 10).all(), "outcome alignment")
    y, groups = data.Q1_fatigue.to_numpy(), data.SubjectID.to_numpy()
    metrics = {}
    for name in METHODS:
        pred = data[name].to_numpy()
        macro = participant_macro_metrics(y, pred, groups)
        pooled = regression_metrics(y, pred)
        metrics[name] = dict(macro_mae=macro["mae"], macro_rmse=macro["rmse"],
                             pooled_rmse=pooled["rmse"],
                             pooled_r2=pooled["r2"] if np.isfinite(pooled["r2"]) else None)
    errors = data[["median", "extra_trees"]].sub(y, axis=0).abs().groupby(groups).mean()
    differences = (errors["median"] - errors["extra_trees"]).to_numpy()
    draws = np.random.default_rng(42).choice(differences, size=(5000, 5), replace=True)
    ci = np.percentile(draws.mean(axis=1), [2.5, 97.5], method="linear").tolist()
    gain = metrics["median"]["macro_mae"] - metrics["extra_trees"]["macro_mae"]
    return dict(metrics=metrics, gain=gain, ci95=ci, positive_evidence=gain > 0 and ci[0] > 0)
