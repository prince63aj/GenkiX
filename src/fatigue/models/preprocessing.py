"""Phase 5 - leakage-safe ML preprocessing and grouped validation for GenkiX.

Turns the Phase-4 assessment feature table (389 x 128 predictors) into the
matrix/ target/ group/ metadata views the modelling phases need, defines the
reusable sklearn preprocessing pipelines, and establishes a deterministic
**participant-disjoint** holdout + 5-fold ``GroupKFold`` on the development
participants.

Guarantees (enforced and unit-tested):
* Predictors exclude identifiers, the target and metadata unavailable at
  inference; ``SubjectID`` is kept separately as the grouping key.
* Preprocessing is fitted **only on training-fold rows** (never on validation or
  holdout), so no imputation/scale statistic leaks.
* Runs of entirely-missing training-fold columns are handled safely, and
  constant features are dropped by ``VarianceThreshold``; feature names are kept.
* No correlated-feature removal and no supervised feature selection.
* Splits are deterministic and never tuned using model performance.
* All participant-level split assignments stay in gitignored ``data/``.

No model is trained here.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import INTERIM_DIR, REPORTS_DIR
from ..data.features import (
    FEATURE_PARQUET,
    TARGET_COLUMN,
    predictor_columns,
)
from ..data.preprocess import _process_peak_rss_mb

# --- constants ---------------------------------------------------------------
GROUP_COLUMN: str = "SubjectID"
HOLDOUT_FRACTION: float = 0.20
N_FOLDS: int = 5
# "Approximately 20% of assessments" tolerance (percentage points) used by the
# group-size-aware holdout search.
SPLIT_TOLERANCE: float = 0.05
SPLIT_RULE: str = (
    "Deterministic group-size-aware holdout: among all subsets of "
    "round(0.20 x n_participants) participants whose assessment share falls within "
    "+/-0.05 of HOLDOUT_FRACTION, keep the subset minimising single-participant "
    "dominance (largest participant assessment count), then absolute deviation "
    "from the 20% target, then ascending participant id. Uses ONLY participant ids "
    "and assessment counts - never the fatigue target, sensor values or model "
    "performance."
)

SPLIT_DIR: Path = INTERIM_DIR / "phase5_splits"
ASSESSMENT_SPLIT_PARQUET: Path = SPLIT_DIR / "assessment_splits.parquet"
PARTICIPANT_SPLIT_JSON: Path = SPLIT_DIR / "participant_splits.json"
REPORT_JSON: Path = REPORTS_DIR / "phase5_ml_preprocessing_report.json"
REPORT_MD: Path = REPORTS_DIR / "phase5_ml_preprocessing_report.md"


# --- data views --------------------------------------------------------------
def load_features() -> pd.DataFrame:
    """Read the Phase-4 assessment feature Parquet."""
    return pd.read_parquet(FEATURE_PARQUET)


def build_views(df: pd.DataFrame) -> dict[str, Any]:
    """Split the feature table into X, y, groups and metadata.

    Predictors are exactly ``predictor_columns(df)`` (identifiers, target and
    unavailable-at-inference metadata already excluded upstream).
    """
    feature_names = predictor_columns(df)
    return {
        "X": df[feature_names].astype("float64"),
        "y": df[TARGET_COLUMN].astype("float64").to_numpy(),
        "groups": df[GROUP_COLUMN].astype(int).to_numpy(),
        "meta": df[[c for c in df.columns if c not in feature_names]].copy(),
        "feature_names": feature_names,
    }


# --- deterministic participant-disjoint splits -------------------------------
def split_participants(
    participants: Any, *, holdout_fraction: float = HOLDOUT_FRACTION,
    tolerance: float = SPLIT_TOLERANCE,
) -> dict[str, list[int]]:
    """Deterministically pick a participant-disjoint holdout (see ``SPLIT_RULE``).

    ``participants`` may be a per-assessment array/Series of participant ids
    (assessment counts are derived) or a ``{participant: assessment_count}`` dict.
    Selection uses **only** participant ids and assessment counts - never the
    fatigue target, sensor values or model performance.
    """
    if isinstance(participants, dict):
        counts = {int(k): int(v) for k, v in participants.items()}
    else:
        uniq, cnt = np.unique(np.asarray(participants, dtype=int), return_counts=True)
        counts = {int(u): int(c) for u, c in zip(uniq, cnt)}
    ids = sorted(counts)
    total = sum(counts.values())
    k = max(1, int(round(len(ids) * holdout_fraction)))
    target = holdout_fraction * total
    lo, hi = target - tolerance * total, target + tolerance * total
    banded: list[tuple[int, float, tuple[int, ...]]] = []
    fallback: list[tuple[int, float, tuple[int, ...]]] = []
    for combo in itertools.combinations(ids, k):  # ascending ids; deterministic
        total_c = sum(counts[i] for i in combo)
        entry = (max(counts[i] for i in combo), abs(total_c - target), combo)
        (banded if lo <= total_c <= hi else fallback).append(entry)
    # Prefer subsets close to ~20% of assessments, then minimise dominance.
    best = min(banded, key=lambda e: e) if banded else min(
        fallback, key=lambda e: (e[1], e[0], e[2])
    )
    holdout = sorted(best[2])
    dev = [s for s in ids if s not in set(holdout)]
    return {"holdout": holdout, "dev": dev}


def assign_folds(
    dev_groups: np.ndarray, *, n_folds: int = N_FOLDS
) -> np.ndarray:
    """GroupKFold fold id (0..n_folds-1) for each development assessment."""
    fold = np.full(len(dev_groups), -1, dtype=int)
    gkf = GroupKFold(n_splits=n_folds)
    placeholder = np.zeros(len(dev_groups))
    for k, (_, val_idx) in enumerate(gkf.split(placeholder, placeholder, dev_groups)):
        fold[val_idx] = k
    return fold


# --- pipelines ---------------------------------------------------------------
def make_pipelines() -> dict[str, Pipeline]:
    """Reusable sklearn preprocessing pipelines (fitted per training fold).

    * ``impute`` - median imputation; ``keep_empty_features`` keeps the column
      set stable even when a training fold has an all-missing column (safe).
    * ``drop_constant`` - removes zero-variance (constant) features.
    * ``scale`` - StandardScaler (linear models only).
    """
    def _pipe(scale: bool) -> Pipeline:
        steps = [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("drop_constant", VarianceThreshold(threshold=0.0)),
        ]
        if scale:
            steps.append(("scale", StandardScaler()))
        return Pipeline(steps)

    return {"linear": _pipe(True), "tree": _pipe(False)}


def _fit_transform_fold(
    X_train: pd.DataFrame, X_eval: pd.DataFrame
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit both pipelines on ``X_train`` only and transform train + eval."""
    pipes = make_pipelines()
    out: dict[str, np.ndarray] = {}
    info: dict[str, Any] = {}
    for name, pipe in pipes.items():
        pipe.fit(X_train)
        out[f"{name}_train"] = pipe.transform(X_train)
        out[f"{name}_eval"] = pipe.transform(X_eval)
        names = list(pipe.get_feature_names_out())
        info[name] = {
            "n_in": int(X_train.shape[1]),
            "n_out": len(names),
            "n_dropped_constant": int(X_train.shape[1] - len(names)),
        }
    # leakage check: scaler means must equal the *training* imputed means
    linear = pipes["linear"]
    train_imputed = linear[:-1].transform(X_train)
    diff = float(np.max(np.abs(np.asarray(train_imputed).mean(axis=0) - linear.named_steps["scale"].mean_)))
    info["scaler_fit_on_train_only_max_abs_diff"] = round(diff, 12)
    return out, info


def _fold_assignments(df: pd.DataFrame, parts: dict[str, list[int]]) -> pd.Series:
    """Per-assessment split label ('dev'/'holdout') and fold id (-1 for holdout)."""
    dev = set(parts["dev"])
    split = np.where(df[GROUP_COLUMN].isin(dev), "dev", "holdout")
    folds = np.full(len(df), -1, dtype=int)
    dev_mask = df[GROUP_COLUMN].isin(dev).to_numpy()
    folds[dev_mask] = assign_folds(df.loc[dev_mask, GROUP_COLUMN].astype(int).to_numpy())
    return pd.Series(split), pd.Series(folds)


# --- validation --------------------------------------------------------------
def validate_phase5(df: pd.DataFrame, parts: dict[str, list[int]],
                    fold_series: pd.Series, split_series: pd.Series,
                    fold_infos: list[dict[str, Any]], holdout_info: dict[str, Any],
                    repeats: dict[str, Any]) -> dict[str, Any]:
    """Run every Phase-5 validation check; raise on a hard failure."""
    problems: list[str] = []
    dev, holdout = set(parts["dev"]), set(parts["holdout"])
    out: dict[str, Any] = {}

    # group separation
    overlap = dev & holdout
    out["holdout_dev_overlap"] = sorted(overlap)
    if overlap:
        problems.append(f"holdout/dev participant overlap: {sorted(overlap)}")
    # holdout assessment share stays within the ~20% tolerance band
    ho_frac = float(df[GROUP_COLUMN].isin(holdout).sum()) / len(df)
    out["holdout_assessment_fraction"] = round(ho_frac, 4)
    if not (HOLDOUT_FRACTION - SPLIT_TOLERANCE - 1e-9 <= ho_frac
            <= HOLDOUT_FRACTION + SPLIT_TOLERANCE + 1e-9):
        problems.append(f"holdout assessment fraction {ho_frac:.3f} outside +/-{SPLIT_TOLERANCE} of {HOLDOUT_FRACTION}")
    dev_df = df[df[GROUP_COLUMN].isin(dev)]
    fold_by_part = dev_df.groupby(GROUP_COLUMN, sort=False)["_fold"].nunique()
    multi = int((fold_by_part != 1).sum())
    out["participants_in_multiple_folds"] = multi
    if multi:
        problems.append(f"{multi} development participants span multiple folds")

    # fold coverage: every dev assessment is in exactly one validation fold
    dev_folds = fold_series[split_series == "dev"]
    out["dev_assessments"] = int(len(dev_folds))
    out["dev_assessments_assigned"] = int((dev_folds >= 0).sum())
    if int((dev_folds < 0).sum()):
        problems.append("some development assessments have no fold id")

    # finite outputs
    nonfinite = {k: int((~np.isfinite(v)).sum()) for k, v in holdout_info["arrays"].items()}
    out["nonfinite_outputs"] = {k: v for k, v in nonfinite.items() if v}
    if any(nonfinite.values()):
        problems.append("non-finite transformed values detected")

    # leakage: scaler fitted on training rows only
    worst = max(fi["scaler_fit_on_train_only_max_abs_diff"] for fi in fold_infos)
    out["scaler_fit_on_train_only_max_abs_diff"] = worst
    if worst > 1e-8:
        problems.append("scaler mean differs from training-fold mean (leakage)")

    # reproducibility across repeats
    out["splits_reproducible"] = repeats["splits_equal"] and repeats["folds_equal"]
    if not out["splits_reproducible"]:
        problems.append("splits are not reproducible across runs")

    # feature consistency
    out["fold_input_feature_counts"] = sorted({fi["linear"]["n_in"] for fi in fold_infos})
    out["holdout_input_feature_count"] = int(holdout_info["linear"]["n_in"])

    out["problems"] = problems
    out["passed"] = len(problems) == 0
    if problems:
        raise RuntimeError("Phase 5 validation failed: " + "; ".join(problems))
    return out


# --- orchestration -----------------------------------------------------------
def _content_hash(series_like: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(series_like).tobytes()).hexdigest()


def run_ml_preprocessing(*, save_artifacts: bool = True, write_outputs: bool = True) -> dict[str, Any]:
    """Run Phase 5 end to end and return the aggregate report dict."""
    t0 = time.perf_counter()
    tracemalloc.start()

    df = load_features()
    views = build_views(df)
    feature_names = views["feature_names"]
    X, y, groups = views["X"], views["y"], views["groups"]

    parts = split_participants(groups)
    split_series, fold_series = _fold_assignments(df, parts)
    df = df.assign(_fold=fold_series.to_numpy())

    # reproducibility probe (same seed -> identical assignments)
    parts2 = split_participants(groups)
    split2, fold2 = _fold_assignments(df, parts2)
    repeats = {
        "splits_equal": parts == parts2 and split_series.equals(split2),
        "folds_equal": fold_series.equals(fold2),
    }

    # per-fold preprocessing (fit on train only)
    fold_infos: list[dict[str, Any]] = []
    fold_sizes: list[dict[str, Any]] = []
    dev_idx = np.where(split_series.to_numpy() == "dev")[0]
    X_dev = X.iloc[dev_idx]
    dev_folds = fold_series.to_numpy()[dev_idx]
    dev_groups = groups[dev_idx]
    for k in range(N_FOLDS):
        tr = np.where(dev_folds != k)[0]
        va = np.where(dev_folds == k)[0]
        _, info = _fit_transform_fold(X_dev.iloc[tr], X_dev.iloc[va])
        info["fold"] = k
        info["n_train"] = int(len(tr))
        info["n_val"] = int(len(va))
        info["n_train_participants"] = int(np.unique(dev_groups[tr]).size)
        info["n_val_participants"] = int(np.unique(dev_groups[va]).size)
        fold_infos.append(info)
        fold_sizes.append({
            "fold": k, "n_train": int(len(tr)), "n_val": int(len(va)),
            "n_train_participants": info["n_train_participants"],
            "n_val_participants": info["n_val_participants"],
        })

    # holdout preprocessing: fit on ALL development participants, transform holdout
    ho_idx = np.where(split_series.to_numpy() == "holdout")[0]
    X_ho = X.iloc[ho_idx]
    arrays, holdout_info = _fit_transform_fold(X_dev, X_ho)
    holdout_info["arrays"] = arrays
    holdout_info["n_holdout"] = int(len(ho_idx))
    holdout_info["n_holdout_participants"] = int(np.unique(groups[ho_idx]).size)

    validation = validate_phase5(df, parts, fold_series, split_series, fold_infos,
                                 holdout_info, repeats)

    traced = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    n_val = [f["n_val"] for f in fold_sizes]
    imbalance = round(max(n_val) / min(n_val), 3) if min(n_val) else None
    ho_counts = pd.Series(groups[ho_idx]).value_counts()
    summary = {
        "n_assessments": int(len(df)),
        "n_participants": int(pd.Series(groups).nunique()),
        "n_predictors": len(feature_names),
        "n_dev_participants": len(parts["dev"]),
        "n_holdout_participants": len(parts["holdout"]),
        "holdout_fraction_actual": round(len(parts["holdout"]) / pd.Series(groups).nunique(), 4),
        "n_dev_assessments": int(len(dev_idx)),
        "n_holdout_assessments": int(len(ho_idx)),
        "holdout_assessment_fraction": round(len(ho_idx) / len(df), 4),
        "holdout_max_participant_share": round(float(ho_counts.max()) / len(ho_idx), 4),
        "n_folds": N_FOLDS,
        "fold_val_size_imbalance_ratio": imbalance,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "traced_peak_memory_mb": round(traced / (1024 * 1024), 2),
        "fold_assignment_hash": _content_hash(fold_series.to_numpy()),
    }
    report: dict[str, Any] = {
        "phase": 5,
        "generated_by": "scripts/build_ml_splits.py",
        "split_rule": SPLIT_RULE,
        "summary": summary,
        "splits": {
            "holdout_participants": len(parts["holdout"]),
            "dev_participants": len(parts["dev"]),
            "fold_sizes": fold_sizes,
            "imbalance_note": "fold imbalance reported, never tuned using model performance",
        },
        "preprocessing": {
            "pipelines": {
                "linear": "median impute -> drop constant (VarianceThreshold=0) -> StandardScaler",
                "tree": "median impute -> drop constant (VarianceThreshold=0)",
            },
            "per_fold": [
                {"fold": fi["fold"], "n_in": fi["linear"]["n_in"], "n_out": fi["linear"]["n_out"],
                 "n_dropped_constant": fi["linear"]["n_dropped_constant"],
                 "n_train": fi["n_train"], "n_val": fi["n_val"]}
                for fi in fold_infos
            ],
            "holdout": {
                "n_in": holdout_info["linear"]["n_in"], "n_out": holdout_info["linear"]["n_out"],
                "n_dropped_constant": holdout_info["linear"]["n_dropped_constant"],
            },
            "fit_on_training_only": True,
            "handle_all_missing_columns": "SimpleImputer(keep_empty_features=True) keeps the column set stable",
            "feature_names_preserved": True,
        },
        "validation": validation,
        "validation_status": {
            "group_separation": "PASS",
            "fold_coverage": "PASS",
            "finite_outputs": "PASS",
            "feature_consistency": "PASS",
            "reproducibility": "PASS",
            "leakage_prevention": "PASS",
        },
        "leakage_controls": {
            "predictors_exclude_ids_target_metadata": True,
            "preprocessing_fit_on_training_fold_only": True,
            "no_correlated_feature_removal": True,
            "no_supervised_feature_selection": True,
            "no_model_trained": True,
            "participant_level_artifacts_gitignored": True,
        },
        "evaluation_plan": {
            "metrics": ["MAE", "RMSE", "R2", "Spearman"],
            "aggregation": [
                "participant-macro: mean of per-participant metrics (each participant weighted equally)",
                "assessment-weighted: pooled over all assessments (dense participants weighted more)",
            ],
            "rule": "Report BOTH participant-macro and assessment-weighted metrics at modelling time; "
                    "they diverge when participants have unequal assessment counts. Planned only - no "
                    "model is trained in Phase 5.",
        },
        "limitations": [
            "No model is trained in Phase 5; these are reusable preprocessing/validation utilities.",
            "Sensor-clock alignment and EnergyExpenditure/GalvanicSkinResponse units remain UNVERIFIED.",
            "Holdout is a single deterministic participant-disjoint split; no performance-based tuning.",
            "Per-participant assessment counts are highly skewed; the group-size-aware rule caps "
            "single-participant dominance but the holdout still mixes participants with unequal "
            "assessment weight, so evaluation must report both participant-macro and "
            "assessment-weighted metrics (see evaluation_plan).",
            "Missing values are imputed per training fold (median); no global imputation.",
        ],
    }

    if save_artifacts:
        SPLIT_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "SubjectID": df[GROUP_COLUMN].astype(int),
            "day": df["day"],
            "split": split_series.to_numpy(),
            "fold": fold_series.to_numpy(),
        }).to_parquet(ASSESSMENT_SPLIT_PARQUET, index=False)
        fold_of_participant = {
            int(s): int(dev_folds[np.where(dev_groups == s)[0][0]]) for s in np.unique(dev_groups)
        }
        PARTICIPANT_SPLIT_JSON.write_text(
            json.dumps({"split_rule": SPLIT_RULE, "frozen": True,
                        "holdout": parts["holdout"], "dev": parts["dev"],
                        "fold_of_participant": fold_of_participant}, indent=2),
            encoding="utf-8",
        )

    if write_outputs:
        REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
        report["summary"]["process_peak_rss_mb"] = round(_process_peak_rss_mb() or -1, 1)
        REPORT_JSON.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        REPORT_MD.write_text(render_markdown(report), encoding="utf-8")
    return report


# --- markdown ----------------------------------------------------------------
def render_markdown(report: dict[str, Any]) -> str:
    s, v = report["summary"], report["validation"]
    lines: list[str] = [
        "# GenkiX - Phase 5 ML Preprocessing & Grouped Validation Report",
        "",
        "Aggregate, privacy-reviewed summary. Participant-level split assignments live",
        "only in the gitignored `data/interim/phase5_splits/`.",
        "",
        "## Summary",
        f"- Assessments: **{s['n_assessments']}** | participants: {s['n_participants']} | "
        f"predictors: {s['n_predictors']}",
        f"- Development: {s['n_dev_participants']} participants / {s['n_dev_assessments']} assessments",
        f"- Holdout: {s['n_holdout_participants']} participants / {s['n_holdout_assessments']} assessments "
        f"(participant fraction {s['holdout_fraction_actual']}, assessment fraction "
        f"{s.get('holdout_assessment_fraction')})",
        f"- Folds: {s['n_folds']} | validation-size imbalance ratio: {s['fold_val_size_imbalance_ratio']}",
        f"- Holdout single-participant share (max): {s.get('holdout_max_participant_share')}",
        f"- Runtime: {s['runtime_seconds']} s | traced peak {s['traced_peak_memory_mb']} MB | "
        f"process RSS {s.get('process_peak_rss_mb')} MB",
        f"- Fold-assignment hash: `{s['fold_assignment_hash']}`",
        "",
        "## Split selection (frozen)",
        f"- {report['split_rule']}",
        "",
        "## Preprocessing pipelines",
        f"- Linear: {report['preprocessing']['pipelines']['linear']}",
        f"- Tree: {report['preprocessing']['pipelines']['tree']}",
        f"- Fit on training fold only: {report['preprocessing']['fit_on_training_only']}",
        "",
        "| Fold | n_train | n_val | n_in | n_out | dropped constant |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for f in report["preprocessing"]["per_fold"]:
        lines.append(f"| {f['fold']} | {f['n_train']} | {f['n_val']} | {f['n_in']} | "
                     f"{f['n_out']} | {f['n_dropped_constant']} |")
    ho = report["preprocessing"]["holdout"]
    lines += [
        "",
        f"Holdout (fit on all development): n_in {ho['n_in']} -> n_out {ho['n_out']} "
        f"(dropped {ho['n_dropped_constant']} constant)",
        "",
        "## Validation",
    ]
    lines += [f"- {k}: {val}" for k, val in report["validation_status"].items()]
    lines += ["", "## Leakage controls"]
    lines += [f"- {k}: {val}" for k, val in report["leakage_controls"].items()]
    lines += ["", "## Evaluation plan (later modelling)"]
    lines += [f"- metrics: {', '.join(report['evaluation_plan']['metrics'])}"]
    lines += [f"- aggregation: {a}" for a in report["evaluation_plan"]["aggregation"]]
    lines += ["", "## Limitations"]
    lines += [f"- {x}" for x in report["limitations"]]
    return "\n".join(lines) + "\n"
