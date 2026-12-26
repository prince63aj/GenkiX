"""Phase 7 - regularized and ensemble fatigue regression models for GenkiX.

Trains **fixed, conservative** regularized-linear and tree/ensemble regressors on
the **318 development assessments** (22 participants) using the **frozen**
Phase-5 5-fold ``GroupKFold`` splits and the reusable Phase-5 preprocessing
pipelines:

* ``ridge`` / ``lasso`` / ``elasticnet`` / ``svr`` - scaled linear/`kernel` models
* ``random_forest`` / ``extra_trees`` / ``hist_gradient_boosting`` - shallow trees
* ``xgboost`` - only if the optional dependency is importable

Every model is evaluated on **two feature sets**:

* ``full`` - all 128 assessment predictors;
* ``compact`` - a fixed, **domain-informed** subset (autonomic / respiratory /
  thermoregulatory / activity load + data-quality & timing features). The subset
  is chosen a priori from physiological reasoning - **never** from the target - so
  no data-driven feature selection leaks across folds.

Guarantees (enforced and unit-tested):
* The **71 holdout assessments are never used** for training, evaluation or
  model selection.
* Preprocessing is fitted **inside each training fold only** (Phase-5 pipelines).
* OOF predictions exist for **every development assessment exactly once**.
* ``participant-macro MAE`` is the **primary** metric; the Phase-6 dummy
  benchmark (**2.064**) is the reference. Negative results are preserved and
  rankings are explicitly **exploratory** until later validation.

No holdout evaluation, no hyperparameter tuning, no deep learning.
"""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

from ..config import FIGURES_DIR, INTERIM_DIR, RANDOM_STATE, REPORTS_DIR
from ..data.preprocess import _process_peak_rss_mb
from .baselines import (
    OVERFIT_RATIO,
    PRIMARY_METRIC,
    TARGET_HIGH,
    TARGET_LOW,
    load_dev_set,
    participant_macro_metrics,
    regression_metrics,
)
from .preprocessing import GROUP_COLUMN, N_FOLDS, make_pipelines

try:  # optional dependency
    from xgboost import XGBRegressor  # type: ignore

    _XGB_AVAILABLE = True
except Exception:  # pragma: no cover - depends on the environment
    XGBRegressor = None  # type: ignore
    _XGB_AVAILABLE = False

# --- constants ---------------------------------------------------------------
OOF_PARQUET: Path = INTERIM_DIR / "phase7_oof_predictions.parquet"
REPORT_JSON: Path = REPORTS_DIR / "phase7_advanced_models_report.json"
REPORT_MD: Path = REPORTS_DIR / "phase7_advanced_models_report.md"
FIGURE_PNG: Path = FIGURES_DIR / "phase7_model_comparison.png"
PHASE6_REPORT_JSON: Path = REPORTS_DIR / "phase6_baseline_models_report.json"

# Phase-6 dummy_median participant-macro MAE - the primary reference benchmark.
DUMMY_BASELINE_MAE: float = 2.064

MODEL_ORDER: tuple[str, ...] = (
    "ridge", "lasso", "elasticnet", "random_forest",
    "extra_trees", "hist_gradient_boosting", "xgboost", "svr",
)
# Models fitted on standardised inputs (everything else uses the tree pipeline).
LINEAR_MODELS: frozenset[str] = frozenset({"ridge", "lasso", "elasticnet", "svr"})
FEATURE_SETS: tuple[str, ...] = ("full", "compact")

# Domain-informed compact subset (fixed a priori - not learned from the target).
DOMAIN_CHANNELS: tuple[str, ...] = (
    "HR", "HRV", "RESP", "SkinTemperature", "Steps", "ActivityCounts", "EnergyExpenditure",
)
DOMAIN_STATS: tuple[str, ...] = ("mean", "median", "std")
DOMAIN_RECENT_WINDOW: str = "3h"
DOMAIN_ACTIVITY: tuple[str, ...] = (
    "ActivityClass_active_frac", "ActivityClass_frac_walking",
    "ActivityClass_frac_running", "ActivityClass_frac_resting",
)
DOMAIN_QUALITY: tuple[str, ...] = (
    "pre_assessment_coverage", "missing_frac_continuous", "assessment_hour", "assessment_dow",
)


# --- models ------------------------------------------------------------------
def _model_registry() -> dict[str, Callable[[], Any]]:
    """Fixed, conservative estimator factories (shallow trees, strong L2/L1)."""
    reg: dict[str, Callable[[], Any]] = {
        "ridge": lambda: Ridge(alpha=100.0),
        "lasso": lambda: Lasso(alpha=0.1, max_iter=10000),
        "elasticnet": lambda: ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=300, max_depth=4, min_samples_leaf=5,
            max_features="sqrt", n_jobs=2, random_state=RANDOM_STATE,
        ),
        "extra_trees": lambda: ExtraTreesRegressor(
            n_estimators=300, max_depth=4, min_samples_leaf=5,
            max_features="sqrt", n_jobs=2, random_state=RANDOM_STATE,
        ),
        "hist_gradient_boosting": lambda: HistGradientBoostingRegressor(
            max_depth=3, max_iter=200, learning_rate=0.05,
            min_samples_leaf=10, l2_regularization=1.0, random_state=RANDOM_STATE,
        ),
        "svr": lambda: SVR(C=1.0, epsilon=0.5, gamma="scale"),
    }
    if _XGB_AVAILABLE:
        reg["xgboost"] = lambda: XGBRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=1.0, n_jobs=2,
            random_state=RANDOM_STATE, verbosity=0,
        )
    return reg


def available_models() -> list[str]:
    """Model names whose optional dependency is present, in canonical order."""
    reg = _model_registry()
    return [n for n in MODEL_ORDER if n in reg]


def make_model(name: str) -> Pipeline:
    """Fresh preprocessing+estimator pipeline for ``name`` (fitted per fold)."""
    reg = _model_registry()
    if name not in reg:
        raise ValueError(f"unknown model: {name}")
    pre = make_pipelines()
    preproc = pre["linear"] if name in LINEAR_MODELS else pre["tree"]
    return Pipeline([*preproc.steps, ("model", reg[name]())])


def domain_feature_subset(columns: Any) -> list[str]:
    """Fixed domain-informed subset of ``columns`` (deterministic, target-free)."""
    present = set(columns)
    want = [f"{c}_{s}" for c in DOMAIN_CHANNELS for s in DOMAIN_STATS]
    want += [f"{c}_mean_{DOMAIN_RECENT_WINDOW}" for c in DOMAIN_CHANNELS]
    want += list(DOMAIN_ACTIVITY) + list(DOMAIN_QUALITY)
    return [c for c in want if c in present]


def oof_predict(
    name: str, X: pd.DataFrame, y: np.ndarray, folds: np.ndarray, *, n_folds: int = N_FOLDS
) -> tuple[np.ndarray, np.ndarray, float]:
    """Out-of-fold predictions, per-fold training MAE, and total training time.

    For fold ``k`` the pipeline is fitted on all rows whose fold != k and
    predicts the held-out fold; every assessment is predicted exactly once.
    """
    oof = np.full(len(y), np.nan, dtype=float)
    train_mae = np.full(n_folds, np.nan, dtype=float)
    fit_seconds = 0.0
    for k in range(n_folds):
        tr, va = folds != k, folds == k
        model = make_model(name)
        t0 = time.perf_counter()
        model.fit(X.loc[tr], y[tr])
        fit_seconds += time.perf_counter() - t0
        oof[va] = model.predict(X.loc[va])
        train_mae[k] = float(np.mean(np.abs(model.predict(X.loc[tr]) - y[tr])))
    return oof, train_mae, fit_seconds


# --- baselines benchmark -----------------------------------------------------
def load_dummy_baselines() -> dict[str, float]:
    """Phase-6 dummy participant-macro MAE values (fallback to documented values)."""
    try:
        r = json.loads(PHASE6_REPORT_JSON.read_text("utf-8"))
        return {
            "dummy_mean": float(r["models"]["dummy_mean"][PRIMARY_METRIC]),
            "dummy_median": float(r["models"]["dummy_median"][PRIMARY_METRIC]),
        }
    except Exception:  # pragma: no cover - report may be absent
        return {"dummy_mean": 2.0772, "dummy_median": DUMMY_BASELINE_MAE}


# --- orchestration -----------------------------------------------------------
def run_advanced_models(
    *, save_oof: bool = True, write_outputs: bool = True,
    make_figure: bool = True, models: list[str] | None = None,
) -> dict[str, Any]:
    """Train every (model, feature set), compute OOF metrics and write outputs."""
    t0 = time.perf_counter()
    tracemalloc.start()

    X, y, groups, folds, meta, parts, n_holdout = load_dev_set()
    n_dev = len(y)
    model_names = models or available_models()

    compact_cols = domain_feature_subset(X.columns)
    feature_cols = {"full": list(X.columns), "compact": compact_cols}
    dummy = load_dummy_baselines()
    benchmark = min(dummy.values())

    results: dict[str, Any] = {}
    oof_frame = pd.DataFrame({
        GROUP_COLUMN: groups,
        "day": meta["day"].to_numpy(),
        "fold": folds,
        "y_true": y,
    })
    for fs, cols in feature_cols.items():
        Xf = X[cols]
        for name in model_names:
            key = f"{name}@{fs}"
            oof, train_mae, fit_s = oof_predict(name, Xf, y, folds)
            if np.isnan(oof).any():
                raise RuntimeError(f"{key}: OOF predictions incomplete")
            pooled = regression_metrics(y, oof)
            macro = participant_macro_metrics(y, oof, groups)

            per_fold = []
            for k in range(N_FOLDS):
                m = folds == k
                fm = regression_metrics(y[m], oof[m])
                fmac = participant_macro_metrics(y[m], oof[m], groups[m])
                per_fold.append({
                    "fold": k, "n_val": int(m.sum()),
                    "n_participants": int(np.unique(groups[m]).size),
                    "mae": round(fm["mae"], 4), "rmse": round(fm["rmse"], 4),
                    "r2": round(fm["r2"], 4),
                    "participant_macro_mae": round(fmac["mae"], 4),
                })
            fold_mae = np.array([f["mae"] for f in per_fold])
            out_of_range = int(((oof < TARGET_LOW) | (oof > TARGET_HIGH)).sum())
            train_mae_mean = float(np.mean(train_mae))
            ratio = train_mae_mean / pooled["mae"] if pooled["mae"] > 0 else float("nan")

            results[key] = {
                "model": name,
                "feature_set": fs,
                "n_input_features": len(cols),
                "pooled_mae": round(pooled["mae"], 4),
                "pooled_rmse": round(pooled["rmse"], 4),
                "pooled_r2": round(pooled["r2"], 4),
                "participant_macro_mae": round(macro["mae"], 4),
                "participant_macro_rmse": round(macro["rmse"], 4),
                "per_fold": per_fold,
                "fold_mae_std": round(float(fold_mae.std()), 4),
                "train_mae_mean": round(train_mae_mean, 4),
                "train_oof_mae_ratio": round(ratio, 4),
                "possibly_overfitting": bool(ratio < OVERFIT_RATIO),
                "n_predictions_out_of_1_10": out_of_range,
                "fit_seconds": round(fit_s, 4),
            }
            oof_frame[f"pred_{key}"] = oof

    for key, r in results.items():
        r["delta_participant_macro_mae_vs_dummy"] = round(r[PRIMARY_METRIC] - benchmark, 4)
        r["beats_dummy_baseline"] = bool(r[PRIMARY_METRIC] < benchmark)

    ranking = sorted(results, key=lambda k: results[k][PRIMARY_METRIC])
    best = ranking[0]

    # reproducibility probe: identical OOF on a second pass
    repro: dict[str, bool] = {}
    for fs, cols in feature_cols.items():
        Xf = X[cols]
        for name in model_names:
            key = f"{name}@{fs}"
            oof2, _, _ = oof_predict(name, Xf, y, folds)
            repro[key] = bool(np.allclose(oof_frame[f"pred_{key}"].to_numpy(), oof2))

    traced = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    beats = [k for k in ranking if results[k]["beats_dummy_baseline"]]
    summary = {
        "n_dev_assessments": n_dev,
        "n_dev_participants": int(np.unique(groups).size),
        "n_holdout_assessments_excluded": n_holdout,
        "n_holdout_participants_excluded": len(parts["holdout"]),
        "n_folds": N_FOLDS,
        "primary_metric": PRIMARY_METRIC,
        "feature_sets": {fs: len(cols) for fs, cols in feature_cols.items()},
        "models_trained": model_names,
        "dummy_baselines": dummy,
        "primary_benchmark": round(benchmark, 4),
        "best_model": best,
        "best_model_participant_macro_mae": results[best][PRIMARY_METRIC],
        "best_improvement_vs_benchmark": round(benchmark - results[best][PRIMARY_METRIC], 4),
        "best_improvement_pct": round(
            100.0 * (benchmark - results[best][PRIMARY_METRIC]) / benchmark, 2
        ),
        "statistically_established": False,
        "n_models_beating_benchmark": len(beats),
        "models_beating_benchmark": beats,
        "reproducible": all(repro.values()),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
        "traced_peak_memory_mb": round(traced / (1024 * 1024), 2),
    }

    report: dict[str, Any] = {
        "phase": 7,
        "generated_by": "scripts/train_advanced.py",
        "summary": summary,
        "models": results,
        "reproducibility": repro,
        "ranking": ranking,
        "comparison_vs_baselines": {
            "primary_metric": PRIMARY_METRIC,
            "phase6_dummy_baselines": dummy,
            "primary_benchmark": round(benchmark, 4),
            "note": "Lower is better. Negative results preserved; ranking is exploratory.",
        },
        "leakage_controls": {
            "holdout_excluded_from_all_steps": True,
            "preprocessing_fit_inside_training_fold": True,
            "oof_prediction_once_per_dev_assessment": True,
            "feature_subset_domain_informed_fixed": True,
            "no_data_driven_global_feature_selection": True,
            "no_hyperparameter_tuning": True,
            "no_fabricated_labels": True,
        },
        "limitations": [
            "Fixed conservative hyperparameters only - no tuning, no deep learning.",
            "Holdout (71 assessments / 5 participants) is deliberately NOT evaluated; all "
            "reported metrics are out-of-fold on development participants.",
            "The compact feature subset is domain-informed and fixed a priori (never target-derived); "
            "any future data-driven selection must occur inside training folds.",
            "Negative results are preserved and model rankings are EXPLORATORY until later validation.",
            "The best improvement is tiny (~0.5% participant-macro MAE) and is NOT statistically "
            "established; no significance testing was performed.",
            "Skewed per-participant assessment counts: participant-macro MAE is primary, pooled MAE alongside.",
            f"xgboost available: {_XGB_AVAILABLE} (optional dependency).",
        ],
    }

    if save_oof:
        OOF_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        oof_frame.to_parquet(OOF_PARQUET, index=False)
    if make_figure:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        _plot_comparison(results, ranking, benchmark, FIGURE_PNG)
    if write_outputs:
        REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
        report["summary"]["process_peak_rss_mb"] = round(_process_peak_rss_mb() or -1, 1)
        REPORT_JSON.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        REPORT_MD.write_text(render_markdown(report), encoding="utf-8")
    return report


def _plot_comparison(
    results: dict[str, Any], ranking: list[str], benchmark: float, path: Path
) -> None:
    """One horizontal bar chart: participant-macro MAE per (model, feature set)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = list(reversed(ranking))  # best on top
    vals = [results[k]["participant_macro_mae"] for k in keys]
    ypos = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ["#3b6ea5" if results[k]["feature_set"] == "full" else "#d1883b" for k in keys]
    ax.barh(ypos, vals, color=colors)
    ax.set_yticks(ypos, keys)
    ax.axvline(benchmark, color="crimson", linestyle="--",
               label=f"Phase-6 dummy benchmark ({benchmark:.3f})")
    ax.set_xlabel("participant-macro MAE (lower is better)")
    ax.set_title("Phase 7 - advanced model comparison (development, OOF)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --- markdown ----------------------------------------------------------------
def render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    models, ranking = report["models"], report["ranking"]
    lines: list[str] = [
        "# GenkiX - Phase 7 Advanced Regression Models Report",
        "",
        "Aggregate, privacy-reviewed summary. OOF predictions are stored only in the",
        "gitignored `data/interim/`. Holdout assessments are never used.",
        "",
        "## Summary",
        f"- Development: **{s['n_dev_assessments']}** assessments / {s['n_dev_participants']} "
        f"participants | {s['n_folds']}-fold GroupKFold",
        f"- Feature sets: full = {s['feature_sets']['full']} predictors, "
        f"compact = {s['feature_sets']['compact']} domain-informed predictors",
        f"- Primary metric: `{s['primary_metric']}` | Phase-6 dummy benchmark: "
        f"**{s['primary_benchmark']}** (dummy_mean {s['dummy_baselines']['dummy_mean']}, "
        f"dummy_median {s['dummy_baselines']['dummy_median']})",
        f"- Best candidate: **{s['best_model']}** ({s['best_model_participant_macro_mae']}), "
        f"improvement vs benchmark {s['best_improvement_vs_benchmark']} "
        f"(~{s.get('best_improvement_pct')}%, NOT statistically established)",
        f"- Models beating benchmark: {s['n_models_beating_benchmark']} / {len(ranking)}",
        f"- Reproducible: {s['reproducible']} | runtime {s['runtime_seconds']} s | "
        f"traced peak {s['traced_peak_memory_mb']} MB | process RSS {s.get('process_peak_rss_mb')} MB",
        "",
        "> Rankings are **exploratory** pending later validation. Negative results are kept.",
        "",
        "## Model comparison (OOF, development only, best first)",
        "| Rank | Model@features | n_feat | pooled MAE | pooled RMSE | pooled R2 | P-macro MAE | "
        "P-macro RMSE | fold MAE std | train/OOF ratio | out of 1-10 | beats dummy |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|",
    ]
    for i, key in enumerate(ranking, 1):
        r = models[key]
        lines.append(
            f"| {i} | {key} | {r['n_input_features']} | {r['pooled_mae']} | {r['pooled_rmse']} | "
            f"{r['pooled_r2']} | {r['participant_macro_mae']} | {r['participant_macro_rmse']} | "
            f"{r['fold_mae_std']} | {r['train_oof_mae_ratio']} | "
            f"{r['n_predictions_out_of_1_10']} | {'yes' if r['beats_dummy_baseline'] else 'no'} |"
        )
    overfit = [k for k in ranking if models[k]["possibly_overfitting"]]
    lines += ["", "## Flags",
              f"- Possibly overfitting (train/OOF MAE ratio < {OVERFIT_RATIO}): "
              f"{', '.join(overfit) if overfit else 'none'}",
              "- Predictions outside the 1-10 scale are counted per model above.",
              "- No model beats the dummy benchmark."
              if s["n_models_beating_benchmark"] == 0 else
              f"- Models beating the dummy benchmark: {s['n_models_beating_benchmark']}."]
    lines += ["", "## Limitations"]
    lines += [f"- {x}" for x in report["limitations"]]
    return "\n".join(lines) + "\n"
