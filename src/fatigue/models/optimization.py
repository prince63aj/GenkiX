"""Phase 9: bounded nested grouped regression on frozen development rows."""
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

from ..config import INTERIM_DIR, RANDOM_STATE, REPORTS_DIR
from ..data.features import FEATURE_PARQUET, TARGET_COLUMN, predictor_columns
from ..data.preprocess import _process_peak_rss_mb
from ..data.temporal import KEY, OUTPUT as TEMPORAL
from .advanced import domain_feature_subset
from .baselines import OOF_PARQUET, participant_macro_metrics, regression_metrics
from .classification import development_folds
from .preprocessing import N_FOLDS, make_pipelines

OUTPUT = INTERIM_DIR / "phase9_oof_predictions.parquet"
REPORT = REPORTS_DIR / "phase9_optimization_report"
MODELS = ("Ridge", "ExtraTrees", "RandomForest")
VIEWS = ("original", "combined", "compact")
WEIGHTS = ("unweighted", "balanced")


@dataclass(frozen=True)
class Candidate:
    model: str
    view: str
    weighting: str
    setting: int  # Ridge alpha or tree minimum leaf size


GRID = tuple(Candidate(model, view, weight, setting)
             for model in MODELS for view in VIEWS for weight in WEIGHTS
             for setting in ((100, 1000) if model == "Ridge" else (5, 15))
             [:2 if view == "combined" else 1])


def load_data():
    folds = development_folds()
    base = pd.read_parquet(FEATURE_PARQUET, filters=[("SubjectID", "in", list(folds))])
    extra = pd.read_parquet(TEMPORAL)
    meta = pd.read_parquet(OOF_PARQUET, columns=KEY + ["fold", "y_true", "pred_dummy_median"])
    if not (len(meta) == 318 and not meta.duplicated(KEY).any()
            and meta[KEY].equals(base[KEY]) and meta[KEY].equals(extra[KEY])
            and meta.SubjectID.map(folds).equals(meta.fold)
            and np.array_equal(meta.y_true, base[TARGET_COLUMN])):
        raise ValueError("Development keys, targets or folds differ from frozen inputs")
    original = base[predictor_columns(base)]
    combined = pd.concat([original, extra.drop(columns=KEY)], axis=1, verify_integrity=True)
    compact = original[domain_feature_subset(original.columns)]
    views = dict(original=original, combined=combined, compact=compact)
    if [x.shape[1] for x in views.values()] != [128, 161, 36]:
        raise ValueError("Unexpected feature dimensions")
    return {name: x.to_numpy(dtype=float) for name, x in views.items()}, meta


def participant_weights(groups):
    _, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return len(groups) / (len(counts) * counts[index])


def predict(candidate, views, y, groups, train, valid):
    linear = candidate.model == "Ridge"
    if linear:
        estimator = Ridge(alpha=candidate.setting)
    else:
        tree = ExtraTreesRegressor if candidate.model == "ExtraTrees" else RandomForestRegressor
        estimator = tree(n_estimators=80, max_features="sqrt", min_samples_leaf=candidate.setting,
                         random_state=RANDOM_STATE, n_jobs=1)
    pipe = make_pipeline(make_pipelines()["linear" if linear else "tree"], estimator)
    kwargs = {}
    if candidate.weighting == "balanced":
        kwargs[pipe.steps[-1][0] + "__sample_weight"] = participant_weights(groups[train])
    X = views[candidate.view]
    pipe.fit(X[train], y[train], **kwargs)
    return pipe.predict(X[valid])


def inner_scores(views, y, groups, train):
    splits = list(GroupKFold(n_splits=3).split(train, groups=groups[train]))
    scores = []
    for candidate in GRID:
        pred = np.full(len(train), np.nan)
        for fit, check in splits:
            pred[check] = predict(candidate, views, y, groups, train[fit], train[check])
        scores.append(participant_macro_metrics(y[train], pred, groups[train])["mae"])
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete inner predictions")
    return scores


def nested_predictions(views, y, groups, folds):
    if set(folds) != set(range(N_FOLDS)) or any(
            len(np.unique(folds[groups == g])) != 1 for g in np.unique(groups)):
        raise ValueError("Expected five participant-disjoint outer folds")
    pools = {"nested": list(range(len(GRID)))}
    for field, names in (("model", MODELS), ("view", VIEWS), ("weighting", WEIGHTS)):
        for name in names:
            pools[name] = [i for i, c in enumerate(GRID) if getattr(c, field) == name]
    output = {name: np.full(len(y), np.nan) for name in pools}
    selected = {name: [] for name in pools}
    for k in range(N_FOLDS):
        train, valid = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        scores = inner_scores(views, y, groups, train)
        cache = {}
        for name, pool in pools.items():
            best = min(pool, key=scores.__getitem__)
            selected[name].append(best)
            if best not in cache:
                cache[best] = predict(GRID[best], views, y, groups, train, valid)
            output[name][valid] = cache[best]
    if not all(np.isfinite(v).all() for v in output.values()):
        raise ValueError("Incomplete outer predictions")
    return output, selected


def summarize(y, groups, dummy, predictions):
    """Paired bootstrap over participant MAE differences, conditional on fixed OOF fits."""
    ids = np.unique(groups)
    draws = np.random.default_rng(RANDOM_STATE).integers(len(ids), size=(5000, len(ids)))
    results = {}
    for name, pred in {"dummy_median": dummy, **predictions}.items():
        pooled = regression_metrics(y, pred)
        macro = participant_macro_metrics(y, pred, groups)
        diff = np.abs(y - dummy) - np.abs(y - pred)
        paired = np.array([diff[groups == g].mean() for g in ids])
        ci = np.quantile(paired[draws].mean(axis=1), [0.025, 0.975])
        results[name] = dict(participant_macro_mae=round(macro["mae"], 4),
                             participant_macro_rmse=round(macro["rmse"], 4),
                             pooled_rmse=round(pooled["rmse"], 4), pooled_r2=round(pooled["r2"], 4),
                             improvement=round(float(paired.mean()), 4), ci95=ci.round(4).tolist())
    return results


def markdown(r):
    lines = ["# Phase 9 — Nested Q1 regression", "",
             "318 assessments from 22 development participants. The five frozen outer folds "
             "evaluate a search repeated independently in each training partition. Three inner "
             "GroupKFold splits choose the lowest participant-macro MAE across inner predictions. "
             "Ties follow grid order. The nested row is primary. Other rows restrict the same "
             "inner search to a model, feature set or weighting strategy. They are exploratory.", "",
             "The 24 configurations cross three models, original 128, combined 161 or fixed "
             "Phase 7 domain 36 predictors, and two weighting schemes. All views use Ridge "
             "alpha 100 or minimum leaf size 5. Only combined also tests alpha 1000 or leaf "
             "size 15, giving it more search opportunities. Forests use 80 trees, sqrt features, "
             "seed 42 and one worker. Median imputation, constant removal and Ridge scaling "
             "fit inside each training split. Balanced fits give each participant equal total "
             "estimator weight with mean row weight one. Preprocessing stays unweighted.", "",
             "Positive gain means lower participant-macro MAE than the fold training median. "
             "Intervals resample 22 paired participant errors 5,000 times (seed 42). They condition "
             "on the fitted predictions and omit training variability, shared-fold dependence "
             "and multiple comparisons. Prior development exploration limits generalization claims.", "",
             "| Search | Macro MAE | Macro RMSE | Pooled RMSE | Pooled R² | Gain | 95% interval |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for name, m in r["metrics"].items():
        lines.append(f"| {name} | {m['participant_macro_mae']} | {m['participant_macro_rmse']} | "
                     f"{m['pooled_rmse']} | {m['pooled_r2']} | {m['improvement']} | {m['ci95']} |")
    lines += ["", "## Primary selections", ""]
    for i, count in Counter(r["selected"]["nested"]).items():
        c = GRID[i]
        param = "alpha" if c.model == "Ridge" else "minimum leaf"
        lines.append(f"- {count} fold(s) — {c.model}, {c.view}, {c.weighting}, {param} {c.setting}")
    lines += ["", "The JSON records zero-based grid indices in outer fold order. "
              "No holdout evaluation. Classification tuning remains deferred due to sparse classes.",
              "", f"Runtime {r['seconds']} s. Peak process RSS {r['peak_rss_mb']} MB."]
    return "\n".join(lines) + "\n"


def run_optimization():
    start = time.perf_counter()
    views, meta = load_data()
    y, groups, folds = (meta[k].to_numpy() for k in ("y_true", "SubjectID", "fold"))
    dummy = meta.pred_dummy_median.to_numpy()
    if any(not np.all(dummy[folds == k] == np.median(y[folds != k])) for k in range(N_FOLDS)):
        raise ValueError("Phase 6 median baseline mismatch")
    predictions, selected = nested_predictions(views, y, groups, folds)
    metrics = summarize(y, groups, dummy, predictions)
    meta.assign(**predictions).to_parquet(OUTPUT, index=False)
    report = dict(assessments=len(y), participants=len(np.unique(groups)), outer_folds=N_FOLDS,
                  inner_folds=3, grid=[asdict(c) for c in GRID], selected=selected, metrics=metrics,
                  seconds=round(time.perf_counter() - start, 2), peak_rss_mb=_process_peak_rss_mb())
    REPORT.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    REPORT.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    return report
