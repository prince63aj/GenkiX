"""Phase 6 - grouped baseline regression models for GenkiX.

Trains only four deliberately simple baselines on the **318 development
assessments** (22 participants) using the **frozen** Phase-5 5-fold GroupKFold
splits:

* ``dummy_mean``   - ``DummyRegressor(strategy="mean")``
* ``dummy_median`` - ``DummyRegressor(strategy="median")``
* ``linear``       - ``LinearRegression``
* ``ridge``        - ``Ridge(alpha=1.0)``

Guarantees (enforced and unit-tested):
* The **71 holdout assessments are never used** for training, evaluation or
  model selection.
* Preprocessing is fitted **independently inside each training fold** via a
  scikit-learn ``Pipeline`` (the reusable Phase-5 preprocessors).
* Out-of-fold (OOF) predictions are produced for **every development assessment
  exactly once** (no overlaps, no gaps).
* ``participant-macro MAE`` is the **primary** metric; pooled OOF metrics and
  per-fold variability are reported alongside.
* No hyperparameter tuning, no advanced models, no fabricated labels.

No holdout evaluation happens here.
"""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline

from ..config import FIGURES_DIR, INTERIM_DIR, REPORTS_DIR
from ..data.features import TARGET_COLUMN
from ..data.preprocess import _process_peak_rss_mb
from .preprocessing import (
    GROUP_COLUMN,
    N_FOLDS,
    PARTICIPANT_SPLIT_JSON,
    build_views,
    load_features,
    make_pipelines,
)

# --- constants ---------------------------------------------------------------
OOF_PARQUET: Path = INTERIM_DIR / "phase6_oof_predictions.parquet"
REPORT_JSON: Path = REPORTS_DIR / "phase6_baseline_models_report.json"
REPORT_MD: Path = REPORTS_DIR / "phase6_baseline_models_report.md"
FIGURE_PNG: Path = FIGURES_DIR / "phase6_model_comparison.png"

TARGET_LOW, TARGET_HIGH = 1.0, 10.0
# A model is flagged as possibly overfitting when its mean training MAE is far
# better than its OOF MAE (train_mae / oof_mae below this ratio).
OVERFIT_RATIO: float = 0.5

PRIMARY_METRIC: str = "participant_macro_mae"
MODEL_ORDER: tuple[str, ...] = ("dummy_mean", "dummy_median", "linear", "ridge")


# --- data --------------------------------------------------------------------
def load_dev_set() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, dict[str, Any], int]:
    """Load X/y/groups/folds/metadata for the 318 development assessments only.

    The frozen Phase-5 participant split (``participant_splits.json``) defines the
    development participants and their fold ids; holdout participants are dropped
    entirely so they can never enter training or evaluation. Also returns the
    number of excluded holdout assessments.
    """
    df = load_features()
    parts = json.loads(PARTICIPANT_SPLIT_JSON.read_text("utf-8"))
    dev = {int(s) for s in parts["dev"]}
    holdout = {int(s) for s in parts["holdout"]}
    fold_of = {int(k): int(v) for k, v in parts["fold_of_participant"].items()}

    views = build_views(df)
    groups = views["groups"].astype(int)
    if dev & holdout:  # defensive: the frozen split must be disjoint
        raise RuntimeError("development/holdout participant overlap in frozen split")
    dev_mask = np.isin(groups, list(dev))
    X = views["X"][dev_mask].reset_index(drop=True)
    y = views["y"][dev_mask]
    dev_groups = groups[dev_mask]
    folds = np.array([fold_of[g] for g in dev_groups], dtype=int)
    meta = views["meta"][dev_mask].reset_index(drop=True)
    return X, y, dev_groups, folds, meta, parts, int((~dev_mask).sum())


# --- models ------------------------------------------------------------------
def make_model(name: str) -> Pipeline:
    """Fresh preprocessing+model pipeline for ``name`` (fitted per fold).

    Baselines reuse the Phase-5 preprocessing pipelines: scaled/standardised
    inputs for the linear models, plain imputation for the dummies (which ignore
    the features entirely).
    """
    pre = make_pipelines()
    preproc = pre["tree"] if name.startswith("dummy") else pre["linear"]
    if name == "dummy_mean":
        est: Any = DummyRegressor(strategy="mean")
    elif name == "dummy_median":
        est = DummyRegressor(strategy="median")
    elif name == "linear":
        est = LinearRegression()
    elif name == "ridge":
        est = Ridge(alpha=1.0)
    else:
        raise ValueError(f"unknown model: {name}")
    return Pipeline([*preproc.steps, ("model", est)])


def oof_predict(
    name: str, X: pd.DataFrame, y: np.ndarray, folds: np.ndarray, *, n_folds: int = N_FOLDS
) -> tuple[np.ndarray, np.ndarray, float]:
    """Out-of-fold predictions, per-fold training MAE, and total training time.

    For fold ``k`` the pipeline is fitted on all assessments whose fold != k and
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


# --- metrics -----------------------------------------------------------------
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Pooled MAE, RMSE and R2."""
    err = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    ss_res = float(np.sum(err ** 2))
    yt = np.asarray(y_true, dtype=float)
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
    }


def participant_macro_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray
) -> dict[str, float]:
    """Mean of per-participant MAE/RMSE (each participant weighted equally)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    maes, rmses = [], []
    for g in np.unique(groups):
        m = groups == g
        e = y_pred[m] - y_true[m]
        maes.append(np.mean(np.abs(e)))
        rmses.append(np.sqrt(np.mean(e ** 2)))
    return {"mae": float(np.mean(maes)), "rmse": float(np.mean(rmses))}


# --- orchestration -----------------------------------------------------------
def run_baseline_models(
    *, save_oof: bool = True, write_outputs: bool = True, make_figure: bool = True
) -> dict[str, Any]:
    """Train the four baselines, compute OOF predictions/metrics, write outputs."""
    t0 = time.perf_counter()
    tracemalloc.start()

    X, y, groups, folds, meta, parts, n_holdout = load_dev_set()
    n_dev = len(y)

    results: dict[str, Any] = {}
    oof_frame = pd.DataFrame({
        GROUP_COLUMN: groups,
        "day": meta["day"].to_numpy(),
        "fold": folds,
        "y_true": y,
    })
    for name in MODEL_ORDER:
        oof, train_mae, fit_s = oof_predict(name, X, y, folds)
        if np.isnan(oof).any():
            raise RuntimeError(f"{name}: OOF predictions incomplete")
        pooled = regression_metrics(y, oof)
        macro = participant_macro_metrics(y, oof, groups)

        per_fold = []
        for k in range(N_FOLDS):
            m = folds == k
            fm = regression_metrics(y[m], oof[m])
            fmac = participant_macro_metrics(y[m], oof[m], groups[m])
            per_fold.append({
                "fold": k, "n_val": int(m.sum()), "n_participants": int(np.unique(groups[m]).size),
                "mae": round(fm["mae"], 4), "rmse": round(fm["rmse"], 4), "r2": round(fm["r2"], 4),
                "participant_macro_mae": round(fmac["mae"], 4),
            })
        fold_mae = np.array([f["mae"] for f in per_fold])
        fold_macro = np.array([f["participant_macro_mae"] for f in per_fold])
        out_of_range = int(((oof < TARGET_LOW) | (oof > TARGET_HIGH)).sum())
        train_mae_mean = float(np.mean(train_mae))
        ratio = train_mae_mean / pooled["mae"] if pooled["mae"] > 0 else float("nan")

        results[name] = {
            "pooled_mae": round(pooled["mae"], 4),
            "pooled_rmse": round(pooled["rmse"], 4),
            "pooled_r2": round(pooled["r2"], 4),
            "participant_macro_mae": round(macro["mae"], 4),
            "participant_macro_rmse": round(macro["rmse"], 4),
            "per_fold": per_fold,
            "fold_mae_std": round(float(fold_mae.std()), 4),
            "fold_participant_macro_mae_std": round(float(fold_macro.std()), 4),
            "train_mae_mean": round(train_mae_mean, 4),
            "train_oof_mae_ratio": round(ratio, 4),
            "possibly_overfitting": bool(ratio < OVERFIT_RATIO and not name.startswith("dummy")),
            "n_predictions_out_of_1_10": out_of_range,
            "fit_seconds": round(fit_s, 4),
        }
        oof_frame[f"pred_{name}"] = oof

    dummy_best = min(results["dummy_mean"][PRIMARY_METRIC], results["dummy_median"][PRIMARY_METRIC])
    for name, r in results.items():
        r["delta_participant_macro_mae_vs_best_dummy"] = round(r[PRIMARY_METRIC] - dummy_best, 4)
        r["beats_both_dummies"] = bool(
            r[PRIMARY_METRIC] < results["dummy_mean"][PRIMARY_METRIC]
            and r[PRIMARY_METRIC] < results["dummy_median"][PRIMARY_METRIC]
        )

    best = min(results, key=lambda n: results[n][PRIMARY_METRIC])

    # reproducibility probe: identical OOF on a second pass
    repro = {}
    for name in MODEL_ORDER:
        oof2, _, _ = oof_predict(name, X, y, folds)
        repro[name] = bool(np.allclose(oof_frame[f"pred_{name}"].to_numpy(), oof2))

    traced = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    summary = {
        "n_dev_assessments": n_dev,
        "n_dev_participants": int(np.unique(groups).size),
        "n_holdout_assessments_excluded": n_holdout,
        "n_holdout_participants_excluded": len(parts["holdout"]),
        "n_folds": N_FOLDS,
        "primary_metric": PRIMARY_METRIC,
        "best_model": best,
        "best_model_participant_macro_mae": results[best][PRIMARY_METRIC],
        "reproducible": all(repro.values()),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
        "traced_peak_memory_mb": round(traced / (1024 * 1024), 2),
    }

    report: dict[str, Any] = {
        "phase": 6,
        "generated_by": "scripts/train_baselines.py",
        "summary": summary,
        "models": results,
        "reproducibility": repro,
        "model_comparison": {
            "primary_metric": PRIMARY_METRIC,
            "note": "Compared against both dummy baselines; lower is better.",
            "ranking": sorted(results, key=lambda n: results[n][PRIMARY_METRIC]),
        },
        "leakage_controls": {
            "holdout_excluded_from_all_steps": True,
            "preprocessing_fit_inside_training_fold": True,
            "oof_prediction_once_per_dev_assessment": True,
            "no_hyperparameter_tuning": True,
            "no_global_preprocessing": True,
            "no_fabricated_labels": True,
        },
        "limitations": [
            "Baselines only - no hyperparameter tuning or advanced models.",
            "Holdout (71 assessments / 5 participants) is deliberately NOT evaluated; "
            "all reported metrics are out-of-fold on development participants.",
            "Sensor-clock alignment and EnergyExpenditure/GalvanicSkinResponse units remain UNVERIFIED.",
            "Skewed per-participant assessment counts: participant-macro MAE is primary, "
            "pooled MAE is reported alongside.",
        ],
    }

    if save_oof:
        OOF_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        oof_frame.to_parquet(OOF_PARQUET, index=False)
    if make_figure:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        _plot_comparison(results, FIGURE_PNG)
    if write_outputs:
        REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
        report["summary"]["process_peak_rss_mb"] = round(_process_peak_rss_mb() or -1, 1)
        REPORT_JSON.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        REPORT_MD.write_text(render_markdown(report), encoding="utf-8")
    return report


def _plot_comparison(results: dict[str, Any], path: Path) -> None:
    """Single grouped bar chart: pooled MAE vs participant-macro MAE per model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(MODEL_ORDER)
    pooled = [results[n]["pooled_mae"] for n in names]
    macro = [results[n]["participant_macro_mae"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x - 0.2, pooled, 0.4, label="pooled OOF MAE")
    ax.bar(x + 0.2, macro, 0.4, label="participant-macro MAE")
    ax.set_xticks(x, names)
    ax.set_ylabel("MAE (lower is better)")
    ax.set_title("Phase 6 - baseline model comparison (development, OOF)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --- markdown ----------------------------------------------------------------
def render_markdown(report: dict[str, Any]) -> str:
    s, models = report["summary"], report["models"]
    lines: list[str] = [
        "# GenkiX - Phase 6 Baseline Regression Models Report",
        "",
        "Aggregate, privacy-reviewed summary. OOF predictions are stored only in the",
        "gitignored `data/interim/`. Holdout assessments are never used.",
        "",
        "## Summary",
        f"- Development: **{s['n_dev_assessments']}** assessments / {s['n_dev_participants']} "
        f"participants | {s['n_folds']}-fold GroupKFold",
        f"- Primary metric: `{s['primary_metric']}` | best model: **{s['best_model']}** "
        f"({s['best_model_participant_macro_mae']})",
        f"- Reproducible: {s['reproducible']} | runtime {s['runtime_seconds']} s | "
        f"traced peak {s['traced_peak_memory_mb']} MB | process RSS {s.get('process_peak_rss_mb')} MB",
        "",
        "## Model comparison (OOF, development only)",
        "| Model | pooled MAE | pooled RMSE | pooled R2 | P-macro MAE | P-macro RMSE | "
        "fold MAE std | train/OOF MAE ratio | out of 1-10 | beats dummies |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|:--:|",
    ]
    for n in MODEL_ORDER:
        r = models[n]
        lines.append(
            f"| {n} | {r['pooled_mae']} | {r['pooled_rmse']} | {r['pooled_r2']} | "
            f"{r['participant_macro_mae']} | {r['participant_macro_rmse']} | {r['fold_mae_std']} | "
            f"{r['train_oof_mae_ratio']} | {r['n_predictions_out_of_1_10']} | "
            f"{'yes' if r['beats_both_dummies'] else 'no'} |"
        )
    lines += ["", "## Per-fold metrics"]
    for n in MODEL_ORDER:
        lines.append(f"### {n}")
        lines.append("| Fold | n_val | participants | MAE | RMSE | R2 | P-macro MAE |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for f in models[n]["per_fold"]:
            lines.append(f"| {f['fold']} | {f['n_val']} | {f['n_participants']} | {f['mae']} | "
                         f"{f['rmse']} | {f['r2']} | {f['participant_macro_mae']} |")
    overfit = [n for n in MODEL_ORDER if models[n]["possibly_overfitting"]]
    lines += ["", "## Flags",
              f"- Possibly overfitting (train/OOF MAE ratio < {OVERFIT_RATIO}): "
              f"{', '.join(overfit) if overfit else 'none'}",
              "- Predictions outside the 1-10 scale are counted per model above."]
    lines += ["", "## Limitations"]
    lines += [f"- {x}" for x in report["limitations"]]
    return "\n".join(lines) + "\n"
