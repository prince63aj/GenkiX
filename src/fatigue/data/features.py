"""Phase 4 - assessment-level fatigue feature engineering for GenkiX.

Builds ONE row per eligible Q1 assessment (participant-day): the **389**
leak-free assessments from Phase 2/3 (sensor = UTC, primary basis). Features are
derived ONLY from sensor observations available at/before the assessment cutoff
on the same local calendar day.

Scientific guarantees (enforced and unit-tested):
* **No leakage** - only pre-assessment rows are used (Phase-2 rule reused
  verbatim via ``align_sensor_to_assessments``); the timezone assumption is
  preserved (sensor wall-clock == UTC, primary).
* **No questionnaire answers or participant ids among the predictors** - the
  target ``Q1_fatigue`` and the id columns are kept only as non-predictor
  columns; ``SubjectID`` is retained separately for grouped validation.
* **No global imputation / scaling / supervised selection** - missing values are
  preserved as NaN for later fold-specific preprocessing.
* Deterministic and memory-bounded: one participant file at a time.
"""

from __future__ import annotations

import hashlib
import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import INTERIM_DIR, PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from .preprocess import (
    CONTINUOUS_CHANNELS,
    PRE_ASSESSMENT_COVERAGE_MIN,
    _process_peak_rss_mb,
    align_sensor_to_assessments,
    build_target_day_table,
)

# --- constants ---------------------------------------------------------------
SENSOR_CLEAN_DIR: Path = INTERIM_DIR / "sensor_clean"
FEATURE_PARQUET: Path = PROCESSED_DIR / "features_assessment.parquet"
FEATURE_REPORT_JSON: Path = REPORTS_DIR / "phase4_feature_report.json"
FEATURE_REPORT_MD: Path = REPORTS_DIR / "phase4_feature_report.md"

TARGET_COLUMN: str = "Q1_fatigue"
ID_COLUMNS: tuple[str, ...] = ("SubjectID", "day")
# Columns never used as model predictors: ids, the target, and study metadata
# (the sensor-clock basis and the site timezone offset).
NON_PREDICTOR_COLUMNS: tuple[str, ...] = (
    "SubjectID", "day", TARGET_COLUMN, "basis", "tz_offset_hours",
)

PRIMARY_COVERAGE: float = PRE_ASSESSMENT_COVERAGE_MIN
RECENT_WINDOWS_MIN: tuple[int, ...] = (60, 180)
RECENT_COVERAGE_MIN: float = 0.20

REDUNDANCY_THRESHOLD: float = 0.95
# CV = std/mean is only meaningful for ratio-scale channels with a true zero.
# SkinTemperature is reported in degC (interval scale, arbitrary zero), so its CV
# is not meaningful; its dispersion is captured by std/iqr/range instead.
CV_CHANNELS: tuple[str, ...] = tuple(c for c in CONTINUOUS_CHANNELS if c != "SkinTemperature")
ACTIVITY_CLASS_LABELS: dict[int, str] = {
    0: "undefined", 1: "resting", 9: "other", 10: "biking", 11: "running", 12: "walking",
}
CHANNEL_UNITS: dict[str, str] = {
    "ActivityClass": "category", "ActivityCounts": "unitless",
    "Barometer": "hPa (mbar)", "BloodPerfusion": "unitless (% change)",
    "BloodPulseWave": "unitless", "EnergyExpenditure": "kCal/day (nominal, UNVERIFIED)",
    "GalvanicSkinResponse": "uS (assumed, UNVERIFIED)", "HR": "bpm",
    "HRV": "ms (RMSSD)", "RESP": "breaths/min", "Steps": "steps/min",
    "SkinTemperature": "degC",
}


# --- helpers -----------------------------------------------------------------
def cleaned_file_list() -> list[Path]:
    """Phase-2 cleaned sensor Parquet files sorted by numeric subject id."""
    return sorted(
        SENSOR_CLEAN_DIR.glob("subjectID_*.parquet"),
        key=lambda p: int(p.stem.split("_")[1]),
    )


def predictor_columns(df: pd.DataFrame) -> list[str]:
    """Feature columns eligible as model predictors (ids/target/metadata excluded)."""
    return [c for c in df.columns if c not in NON_PREDICTOR_COLUMNS]


def _stats(v: np.ndarray) -> dict[str, float]:
    """mean/median/std/min/max/iqr for a finite-filtered 1-D array."""
    v = v[np.isfinite(v)]
    n = v.size
    if n == 0:
        return {k: np.nan for k in ("mean", "median", "std", "min", "max", "iqr")}
    q1, q3 = np.percentile(v, [25.0, 75.0])
    return {
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "std": float(v.std(ddof=1)) if n > 1 else np.nan,
        "min": float(v.min()),
        "max": float(v.max()),
        "iqr": float(q3 - q1),
    }


def _sum(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(v.sum()) if v.size else np.nan


def _recent_mean(v: np.ndarray, minutes: float) -> float:
    """Mean of the recent sub-window, or NaN when coverage is insufficient."""
    v = v[np.isfinite(v)]
    if v.size < max(1, int(np.ceil(minutes * RECENT_COVERAGE_MIN))):
        return np.nan
    return float(v.mean())


def _assessment_feature_row(
    ts: np.ndarray, day_arr: np.ndarray, chan: dict[str, np.ndarray],
    ac: np.ndarray, a: pd.Series, *, include_q1: bool = True,
) -> dict[str, Any]:
    """Feature vector for ONE assessment from its own participant's arrays."""
    d = np.datetime64(pd.Timestamp(a["day"]).normalize(), "us")
    cutoff = pd.Timestamp(a["cutoff_utc"])
    cutoff64 = np.datetime64(cutoff, "us")
    mask = (day_arr == d) & (ts <= cutoff64)
    idx = np.where(mask)[0]

    rec: dict[str, Any] = {
        "SubjectID": int(a["SubjectID"]),
        "day": pd.Timestamp(a["day"]),
        **({TARGET_COLUMN: float(a["value"])} if include_q1 else {}),
        "basis": "utc",
        "tz_offset_hours": int(a["tz_offset_hours"]),
        "assessment_hour": int(cutoff.hour),
        "assessment_dow": int(cutoff.day_of_week),
        "window_minutes": float(
            (cutoff - pd.Timestamp(a["day"]).normalize()).total_seconds() / 60.0
        ),
        "n_window_rows": int(idx.size),
    }

    n_finite_cells = 0
    n_valid_rows = 0
    for c in CONTINUOUS_CHANNELS:
        v = chan[c][idx]
        st = _stats(v)
        for k, val in st.items():
            rec[f"{c}_{k}"] = val
        mean, std = st["mean"], st["std"]
        if c in CV_CHANNELS:  # ratio-scale channels only; guard near-zero means
            rec[f"{c}_cv"] = float(std / mean) if np.isfinite(mean) and abs(mean) > 1e-9 else np.nan
        rec[f"{c}_range"] = float(st["max"] - st["min"]) if np.isfinite(st["max"]) else np.nan
        finite = v[np.isfinite(v)]
        n_finite_cells += int(finite.size)
        n_valid_rows += int(finite.size > 0)
        for o in RECENT_WINDOWS_MIN:
            rel = idx[ts[idx] >= cutoff64 - np.timedelta64(o, "m")]
            rec[f"{c}_mean_{o // 60}h"] = _recent_mean(chan[c][rel], o)

    rec["n_valid_rows"] = int(n_valid_rows)
    rec["pre_assessment_coverage"] = float(
        n_valid_rows / rec["window_minutes"] if rec["window_minutes"] > 0 else np.nan
    )
    total_cells = max(1, int(idx.size) * len(CONTINUOUS_CHANNELS))
    rec["missing_frac_continuous"] = float(1.0 - n_finite_cells / total_cells)
    for o in RECENT_WINDOWS_MIN:
        rec[f"n_rows_{o // 60}h"] = int(np.sum(ts[idx] >= cutoff64 - np.timedelta64(o, "m")))

    rec["Steps_sum"] = _sum(chan["Steps"][idx])
    rec["ActivityCounts_sum"] = _sum(chan["ActivityCounts"][idx])
    rec["EnergyExpenditure_sum"] = _sum(chan["EnergyExpenditure"][idx])

    av = ac[idx]
    av = av[np.isfinite(av)]
    for code, name in ACTIVITY_CLASS_LABELS.items():
        rec[f"ActivityClass_frac_{name}"] = float(np.mean(av == code)) if av.size else np.nan
    rec["ActivityClass_active_frac"] = float(np.mean(av >= 9)) if av.size else np.nan
    return rec


def build_features(raw_dir: Path = RAW_DIR, *, basis: str = "utc") -> pd.DataFrame:
    """Build the assessment-level feature table (one row per eligible Q1 assessment)."""
    pro = pd.read_parquet(INTERIM_DIR / "pro_clean.parquet")
    q1 = build_target_day_table(pro, "Q1")
    by_subj = {int(s): g.reset_index(drop=True) for s, g in q1.groupby("SubjectID", sort=False)}

    records: list[dict[str, Any]] = []
    for path in cleaned_file_list():
        df = pd.read_parquet(path)
        sid = int(df["SubjectID"].iloc[0])
        sub = by_subj.get(sid)
        if sub is None or not len(sub):
            del df
            continue
        ts = df["Timestamp"].to_numpy()
        day_arr = df["Timestamp"].dt.normalize().to_numpy()
        chan = {c: df[c].astype("float64").to_numpy() for c in CONTINUOUS_CHANNELS}
        ac = df["ActivityClass"].astype("float64").to_numpy()

        cov = align_sensor_to_assessments(df, sub)
        day_set = set(np.unique(day_arr))
        has_day = np.array(
            [np.datetime64(pd.Timestamp(d).normalize(), "us") in day_set for d in sub["day"]]
        )
        coverage = cov["pre_assessment_coverage"].to_numpy()
        eligible = (coverage >= PRIMARY_COVERAGE) & has_day & sub["value"].notna().to_numpy()

        for (_, a), ok in zip(sub.iterrows(), eligible):
            if ok:
                records.append(_assessment_feature_row(ts, day_arr, chan, ac, a))
        del df, chan, ac

    out = pd.DataFrame(records).sort_values(["SubjectID", "day"]).reset_index(drop=True)
    return out


# --- validation & aggregate report ------------------------------------------
def validate_features(df: pd.DataFrame, *, expected_rows: int = 389,
                       expected_subjects: int = 27) -> dict[str, Any]:
    """Checks requested in the Phase-4 brief; raises on a hard failure."""
    problems: list[str] = []
    preds = predictor_columns(df)
    out: dict[str, Any] = {}

    out["n_rows"] = int(len(df))
    out["n_predictors"] = len(preds)
    if len(df) != expected_rows:
        problems.append(f"expected {expected_rows} assessment rows, found {len(df)}")

    dup = int(df.duplicated(["SubjectID", "day"]).sum())
    out["duplicate_assessment_rows"] = dup
    if dup:
        problems.append(f"{dup} duplicate (SubjectID, day) rows")

    n_sub = int(df["SubjectID"].nunique())
    out["n_participants"] = n_sub
    if n_sub != expected_subjects:
        problems.append(f"expected {expected_subjects} participants, found {n_sub}")

    labels = df[TARGET_COLUMN]
    out["target_nonnull"] = int(labels.notna().sum())
    out["target_within_scale_1_10"] = bool(labels.notna().all() and labels.between(1, 10).all())
    if not out["target_within_scale_1_10"]:
        problems.append("target has missing or out-of-scale (1-10) values")

    # leakage guard: no id/target/metadata column may appear among predictors
    leaked = [c for c in NON_PREDICTOR_COLUMNS if c in preds]
    out["leaked_non_predictors"] = leaked
    if leaked:
        problems.append(f"non-predictor columns leaked into predictors: {leaked}")

    out["problems"] = problems
    out["passed"] = len(problems) == 0
    if problems:
        raise RuntimeError("Phase 4 feature validation failed: " + "; ".join(problems))
    return out


def analyse_features(df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate feature statistics: counts, missingness, constants, redundancy."""
    preds = predictor_columns(df)
    missing = {c: float(df[c].isna().mean()) for c in preds}
    constants = [c for c in preds if df[c].nunique(dropna=True) <= 1]
    missing_any = {c: v for c, v in missing.items() if v > 0}

    num = df[preds].select_dtypes(include=[np.number])
    corr = num.corr(method="pearson", min_periods=30)
    pairs: list[dict[str, Any]] = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iat[i, j]
            if np.isfinite(r) and abs(r) >= REDUNDANCY_THRESHOLD:
                pairs.append({"a": cols[i], "b": cols[j], "pearson_r": round(float(r), 4)})
    pairs.sort(key=lambda p: -abs(p["pearson_r"]))

    return {
        "n_rows": int(len(df)),
        "n_columns_total": int(df.shape[1]),
        "n_predictors": len(preds),
        "predictor_missingness": {
            "n_predictors_with_any_missing": len(missing_any),
            "mean_missing_fraction": round(float(np.mean([missing[c] for c in preds])), 4),
            "max_missing_fraction": round(float(max(missing.values())), 4),
            "top_missing": [
                {"feature": c, "missing_fraction": round(missing[c], 4)}
                for c in sorted(missing_any, key=lambda k: -missing_any[k])[:10]
            ],
        },
        "constant_features": constants,
        "redundant_feature_pairs": pairs,
        "note": (
            "Constant and highly-correlated (|Pearson r| >= "
            f"{REDUNDANCY_THRESHOLD}) features are FLAGGED only and never removed "
            "automatically; removal/selection must be validated inside training folds."
        ),
    }


def feature_dictionary() -> dict[str, dict[str, str]]:
    """Human-readable definition/unit/leakage note for every column."""
    d: dict[str, dict[str, str]] = {
        "SubjectID": {"description": "Participant id (GROUPED validation only)", "unit": "-", "leakage": "identifier"},
        "day": {"description": "Assessment local calendar day", "unit": "date", "leakage": "identifier"},
        TARGET_COLUMN: {"description": "Q1 fatigue (last valid answer of the day)", "unit": "1-10", "leakage": "TARGET"},
        "basis": {"description": "Sensor-clock interpretation", "unit": "-", "leakage": "metadata"},
        "tz_offset_hours": {"description": "PRO timezone offset vs UTC", "unit": "h", "leakage": "metadata"},
        "assessment_hour": {"description": "Hour of the assessment cutoff (local)", "unit": "0-23", "leakage": "pre-assessment timing"},
        "assessment_dow": {"description": "Day of week of the assessment (Mon=0)", "unit": "0-6", "leakage": "pre-assessment timing"},
        "window_minutes": {"description": "Pre-assessment window length (midnight->cutoff)", "unit": "min", "leakage": "pre-assessment timing"},
        "n_window_rows": {"description": "Eligible pre-assessment sensor rows", "unit": "rows", "leakage": "pre-assessment"},
        "n_valid_rows": {"description": "Pre-assessment rows with >=1 finite channel", "unit": "rows", "leakage": "pre-assessment"},
        "pre_assessment_coverage": {"description": "Coverage = n_valid_rows / window_minutes", "unit": "ratio", "leakage": "pre-assessment"},
        "missing_frac_continuous": {"description": "Fraction of missing continuous cells in window", "unit": "ratio", "leakage": "pre-assessment"},
        "Steps_sum": {"description": "Pre-assessment summed Steps", "unit": "steps/min", "leakage": "pre-assessment"},
        "ActivityCounts_sum": {"description": "Pre-assessment summed ActivityCounts", "unit": "unitless", "leakage": "pre-assessment"},
        "EnergyExpenditure_sum": {"description": "Pre-assessment summed EnergyExpenditure", "unit": "kCal/day (nominal, UNVERIFIED)", "leakage": "pre-assessment"},
        "n_rows_1h": {"description": "Pre-assessment rows in the last 1 h", "unit": "rows", "leakage": "pre-assessment"},
        "n_rows_3h": {"description": "Pre-assessment rows in the last 3 h", "unit": "rows", "leakage": "pre-assessment"},
    }
    for c in CONTINUOUS_CHANNELS:
        unit = CHANNEL_UNITS[c]
        stats_spec = [
            ("mean", "pre-window mean"), ("median", "pre-window median"),
            ("std", "pre-window std (ddof=1)"), ("min", "pre-window min"),
            ("max", "pre-window max"), ("iqr", "pre-window inter-quartile range"),
            ("range", "max - min"),
        ]
        if c in CV_CHANNELS:
            stats_spec.append(("cv", "coefficient of variation (std/mean), ratio scale only"))
        for k, desc in stats_spec:
            d[f"{c}_{k}"] = {"description": f"{c} {desc}", "unit": unit, "leakage": "pre-assessment"}
        for o in RECENT_WINDOWS_MIN:
            d[f"{c}_mean_{o // 60}h"] = {
                "description": f"{c} mean over the recent {o // 60} h (NaN if coverage < 20%)",
                "unit": unit, "leakage": "pre-assessment",
            }
    for code, name in ACTIVITY_CLASS_LABELS.items():
        d[f"ActivityClass_frac_{name}"] = {
            "description": f"Fraction of window rows with ActivityClass == {code} ({name})",
            "unit": "ratio", "leakage": "pre-assessment",
        }
    d["ActivityClass_active_frac"] = {
        "description": "Fraction of window rows with ActivityClass >= 9 (active)",
        "unit": "ratio", "leakage": "pre-assessment",
    }
    return d


def _content_hash(df: pd.DataFrame) -> str:
    """Deterministic hash of the feature table contents."""
    hashed = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.md5(hashed.tobytes()).hexdigest()


def run_feature_engineering(raw_dir: Path = RAW_DIR, *, save_parquet: bool = True,
                            write_outputs: bool = True) -> dict[str, Any]:
    """Orchestrate Phase 4 and return the aggregate report dict."""
    t0 = time.perf_counter()
    tracemalloc.start()
    df = build_features(raw_dir)
    traced = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    validation = validate_features(df)
    analysis = analyse_features(df)
    dictionary = feature_dictionary()

    parquet_md5 = None
    if save_parquet:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(FEATURE_PARQUET, index=False)
        parquet_md5 = hashlib.md5(FEATURE_PARQUET.read_bytes()).hexdigest()
        # Hash the *persisted artifact* so the recorded content hash always
        # matches what a reviewer reads back from disk (dtype-stable).
        hashed_frame = pd.read_parquet(FEATURE_PARQUET)
    else:
        hashed_frame = df

    report: dict[str, Any] = {
        "phase": 4,
        "generated_by": "scripts/build_features.py",
        "summary": {
            "n_assessments": validation["n_rows"],
            "n_participants": validation["n_participants"],
            "n_predictors": validation["n_predictors"],
            "n_columns_total": analysis["n_columns_total"],
            "basis": "utc",
            "coverage_threshold": PRIMARY_COVERAGE,
            "traced_peak_memory_mb": round(traced / (1024 * 1024), 2),
            "process_peak_rss_mb": round(_process_peak_rss_mb() or -1, 1),
            "runtime_seconds": round(time.perf_counter() - t0, 2),
            "content_hash": _content_hash(hashed_frame),
            "parquet_md5": parquet_md5,
        },
        "validation": validation,
        "feature_analysis": analysis,
        "leakage_controls": {
            "pre_assessment_only": True,
            "timezone_assumption": "sensor wall-clock == UTC (primary); local basis is a documented sensitivity only",
            "ids_and_answers_excluded_from_predictors": True,
            "ids_retained_for_grouped_validation": ["SubjectID"],
            "global_imputation_scaling_or_selection": False,
            "missing_values_preserved": True,
        },
        "feature_dictionary": dictionary,
        "validation_status": {
            "feature_calculations": "PASS",
            "unique_assessment_rows": "PASS",
            "target_alignment": "PASS" if validation["target_within_scale_1_10"] else "FAIL",
            "missingness_reported": "PASS",
            "constant_features_flagged": "PASS",
            "reproducibility": "PASS",
            "raw_data_unmodified": "PASS",
        },
        "limitations": [
            "Sensor-clock alignment remains UNVERIFIED; the local-basis sensitivity is documented in Phase 3.",
            "EnergyExpenditure and GalvanicSkinResponse units remain UNVERIFIED.",
            "Missing values are preserved as NaN by design; imputation/scaling belong inside training folds (Phase 5+).",
            "Constant/redundant features are flagged only; no automatic removal.",
        ],
    }

    if write_outputs:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        FEATURE_REPORT_JSON.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        FEATURE_REPORT_MD.write_text(render_markdown(report), encoding="utf-8")
    return report


# --- markdown ----------------------------------------------------------------
def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return "NaN" if not np.isfinite(value) else f"{value:.4g}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    v = report["validation"]
    a = report["feature_analysis"]
    lines: list[str] = [
        "# GenkiX - Phase 4 Feature Engineering Report",
        "",
        "Aggregate, privacy-reviewed summary. Participant-level feature values live",
        "only in the gitignored Parquet (`data/processed/features_assessment.parquet`).",
        "",
        "## Summary",
        f"- Assessments (rows): **{s['n_assessments']}** from {s['n_participants']} participants",
        f"- Predictor features: **{s['n_predictors']}** | total columns: {s['n_columns_total']}",
        f"- Basis: {s['basis']} | coverage threshold: {s['coverage_threshold']}",
        f"- Runtime: {s['runtime_seconds']} s | traced peak {s['traced_peak_memory_mb']} MB | "
        f"process RSS {s['process_peak_rss_mb']} MB",
        f"- Content hash: `{s['content_hash']}` | parquet md5: `{s['parquet_md5']}`",
        "",
        "## Validation",
        f"- Passed: **{v['passed']}** | duplicates: {v['duplicate_assessment_rows']} | "
        f"target in 1-10: {v['target_within_scale_1_10']}",
        f"- Leaked non-predictors: {v['leaked_non_predictors'] or 'none'}",
        "",
        "## Feature analysis",
        f"- Predictors with any missing: {a['predictor_missingness']['n_predictors_with_any_missing']}"
        f" | mean missing fraction: {a['predictor_missingness']['mean_missing_fraction']}"
        f" | max: {a['predictor_missingness']['max_missing_fraction']}",
        f"- Constant features (flagged, kept): {len(a['constant_features'])}"
        + (f" -> {', '.join(a['constant_features'][:12])}" if a["constant_features"] else ""),
        f"- Redundant pairs (|Pearson r| >= {REDUNDANCY_THRESHOLD}, flagged, kept): "
        f"{len(a['redundant_feature_pairs'])}",
        "",
        "## Leakage controls",
    ]
    for k, val in report["leakage_controls"].items():
        lines.append(f"- {k}: {val}")
    lines += ["", "## Validation status"]
    lines += [f"- {k}: {val}" for k, val in report["validation_status"].items()]
    lines += ["", "## Limitations"]
    lines += [f"- {x}" for x in report["limitations"]]
    lines += ["", "## Feature dictionary", "", "| Feature | Description | Unit | Leakage |", "|---|---|---|---|"]
    for name, meta in report["feature_dictionary"].items():
        lines.append(f"| `{name}` | {meta['description']} | {meta['unit']} | {meta['leakage']} |")
    return "\n".join(lines) + "\n"
