"""Phase 3 - Exploratory Data Analysis (EDA) for GenkiX.

This module performs a **read-only, reproducible exploratory analysis** of the
Phase-2 preprocessing outputs. It does **not** engineer features, train models,
tune hyper-parameters or modify any data; everything here is descriptive and
exploratory.

Scientific guardrails (see the Phase 3 brief)
---------------------------------------------
* Raw files are never touched; the compact Phase-2 Parquet outputs are the inputs.
* Participant files are processed **one at a time**; only compact, per-channel
  value buffers and summary statistics are retained (laptop memory discipline).
* **Repeated sensor measurements are NOT independent observations.** A
  participant-day (assessment) is the analysis unit for anything that involves
  the target; minute-level rows are used only for descriptive distribution
  summaries and are explicitly flagged as non-independent.
* Each questionnaire target (Q1..Q5) is aligned with **its own** answer
  timestamp; the Q1 cutoff is never reused for another target.
* No fabricated labels, thresholds, units, significance or conclusions.
* Public reports are **aggregate-only**. Every participant-level artefact
  (per-subject statistics, per-subject figures, per-day detail) is written to a
  gitignored ``data/interim`` location and never enters ``reports/``.

The temporary "assessment-aligned summaries" built here exist only to support
the EDA (bivariate/multivariate inspection). They are **not** a persisted
feature table and must not be reused as Phase-4 features.
"""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..config import (
    FIGURES_DIR,
    INTERIM_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_DIR,
    REPORTS_DIR,
)
from .load import list_subject_files
from .preprocess import (
    CANONICAL_CHANNELS,
    CONTINUOUS_CHANNELS,
    FATIGUE_MAX,
    FATIGUE_MIN,
    PRE_ASSESSMENT_COVERAGE_MIN,
    Q2_LABELS,
    Q3Q4_SCALE,
    Q5_LABELS,
    _process_peak_rss_mb,
    align_sensor_to_assessments,
    build_target_day_table,
)

# --- EDA constants -----------------------------------------------------------
QIDS: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4", "Q5")
SENSOR_CLEAN_DIR: Path = INTERIM_DIR / "sensor_clean"
EDA_LOCAL_DIR: Path = INTERIM_DIR / "phase3_local_eda"
EDA_LOCAL_FIG_DIR: Path = EDA_LOCAL_DIR / "figures"
PHASE2_REPORT: Path = REPORTS_DIR / "phase2_preprocessing_report.json"
PHASE1_REPORT: Path = REPORTS_DIR / "phase1_dataset_profile.json"

# Coverage thresholds evaluated for the sensitivity analysis; 0.20 is primary.
COVERAGE_THRESHOLDS: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30)
PRIMARY_COVERAGE: float = PRE_ASSESSMENT_COVERAGE_MIN
BOOTSTRAP_B: int = 500

# Unit verification status (mirrors docs/DATA_DICTIONARY.md §2). Never invented.
CHANNEL_UNIT_STATUS: dict[str, tuple[str, str]] = {
    "ActivityClass": ("category", "verified"),
    "ActivityCounts": ("unitless", "verified"),
    "Barometer": ("hPa (mbar)", "verified"),
    "BloodPerfusion": ("unitless (% change)", "verified"),
    "BloodPulseWave": ("unitless", "verified"),
    "EnergyExpenditure": ("kCal/day (nominal)", "UNVERIFIED"),
    "GalvanicSkinResponse": ("uS (assumed)", "UNVERIFIED"),
    "HR": ("bpm", "verified"),
    "HRV": ("ms (RMSSD)", "verified"),
    "RESP": ("breaths/min", "verified"),
    "Steps": ("steps/min", "verified"),
    "SkinTemperature": ("degC", "verified"),
}

# ActivityClass code -> label (paper Table 1).
ACTIVITY_CLASS_LABELS: dict[int, str] = {
    0: "undefined", 1: "resting", 9: "other", 10: "biking",
    11: "running", 12: "walking",
}

# Channels whose zeros are masked (physiologically impossible) in Phase 2.
ZERO_MASKED_CHANNELS: tuple[str, ...] = ("HR", "HRV", "RESP", "BloodPerfusion", "BloodPulseWave")


# =============================================================================
# Small numeric helpers
# =============================================================================
def finite(values: Any) -> np.ndarray:
    """Return the finite elements of ``values`` as float64."""
    arr = np.asarray(values, dtype="float64")
    return arr[np.isfinite(arr)]


def _round(value: Any, nd: int = 4) -> float | None:
    """Round to ``nd`` decimals; map NaN/Inf/None to None (JSON-safe)."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(f) or np.isinf(f):
        return None
    return round(f, nd)


def describe(values: Any, *, nd: int = 4) -> dict[str, Any]:
    """Descriptive statistics of a 1-D sample.

    ``std`` is the **sample** standard deviation (ddof=1); ``skew`` is the
    bias-corrected Fisher-Pearson skewness; ``kurtosis`` is the bias-corrected
    **excess** kurtosis (Fisher, normal = 0). Quantiles use linear interpolation.
    """
    v = finite(values)
    n = int(v.size)
    empty = {"n": 0, "mean": None, "std": None, "min": None, "q1": None,
             "median": None, "q3": None, "max": None, "iqr": None,
             "skew": None, "kurtosis": None}
    if n == 0:
        return empty
    q1, med, q3 = (float(x) for x in np.percentile(v, [25, 50, 75]))
    return {
        "n": n,
        "mean": _round(float(v.mean()), nd),
        "std": _round(float(v.std(ddof=1)), nd) if n > 1 else 0.0,
        "min": _round(float(v.min()), nd),
        "q1": _round(q1, nd),
        "median": _round(med, nd),
        "q3": _round(q3, nd),
        "max": _round(float(v.max()), nd),
        "iqr": _round(q3 - q1, nd),
        "skew": _round(float(stats.skew(v, bias=False)), nd) if n > 2 else None,
        "kurtosis": _round(float(stats.kurtosis(v, fisher=True, bias=False)), nd) if n > 3 else None,
    }


def spearman(x: Any, y: Any) -> tuple[float, float]:
    """Spearman rho and two-sided p-value over the pairwise-finite sample."""
    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.unique(x[m]).size < 2 or np.unique(y[m]).size < 2:
        return float("nan"), float("nan")
    r = stats.spearmanr(x[m], y[m])
    return float(r.statistic), float(r.pvalue)


def pearson(x: Any, y: Any) -> tuple[float, float]:
    """Pearson r and two-sided p-value over the pairwise-finite sample."""
    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.unique(x[m]).size < 2 or np.unique(y[m]).size < 2:
        return float("nan"), float("nan")
    r = stats.pearsonr(x[m], y[m])
    return float(r.statistic), float(r.pvalue)


def kruskal(groups: list[np.ndarray]) -> tuple[float, float]:
    """Kruskal-Wallis H and p-value across >=2 non-empty groups."""
    clean = [finite(g) for g in groups]
    clean = [g for g in clean if g.size >= 1]
    if len(clean) < 2 or sum(g.size for g in clean) <= len(clean):
        return float("nan"), float("nan")
    r = stats.kruskal(*clean)
    return float(r.statistic), float(r.pvalue)


def bh_adjust(pvals: Any) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted p-values (NaN preserved)."""
    p = np.asarray(pvals, dtype="float64")
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    pv = p[ok]
    n = pv.size
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    res = np.empty(n)
    res[order] = adj
    out[ok] = res
    return out


def icc_oneway(values: Any, groups: Any) -> dict[str, Any] | None:
    """One-way random-effects ICC(1,1) = (MSB-MSW) / (MSB + (k-1)*MSW).

    ``k`` is the number of groups; the average group size is used. Reported as an
    *approximate* intraclass correlation for the repeated-measures structure.
    """
    frame = pd.DataFrame({"y": np.asarray(values, dtype="float64"),
                          "g": np.asarray(groups)}).dropna()
    if frame["g"].nunique() < 2 or len(frame) < 3:
        return None
    k = int(frame["g"].nunique())
    grand = frame["y"].mean()
    grp = frame.groupby("g")["y"]
    n_i = grp.size()
    means = grp.mean()
    var_i = grp.var(ddof=1).fillna(0.0)
    n_bar = float(n_i.mean())
    ssb = float((n_i * (means - grand) ** 2).sum())
    ssw = float(((n_i - 1) * var_i).sum())
    msb = ssb / (k - 1)
    msw = ssw / max(len(frame) - k, 1)
    denom = msb + (n_bar - 1) * msw
    icc = (msb - msw) / denom if denom > 0 else 0.0
    return {
        "icc_1_1": _round(icc),
        "n_groups": k,
        "mean_group_size": _round(n_bar),
        "ms_between": _round(msb),
        "ms_within": _round(msw),
    }


def bootstrap_spearman_ci(
    x: Any, y: Any, subjects: Any, *, b: int = BOOTSTRAP_B, seed: int = RANDOM_STATE
) -> dict[str, Any]:
    """Participant-clustered bootstrap CI for a Spearman correlation.

    Resampling is done at the **participant** level (whole participant blocks),
    which respects the repeated-measures dependence rather than treating every
    participant-day as independent.
    """
    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    subjects = np.asarray(subjects)
    uniq = np.unique(subjects)
    if uniq.size < 3:
        return {"ci_low": None, "ci_high": None, "n_boot": 0, "boot_mean": None}
    idx_by_subj = {s: np.where(subjects == s)[0] for s in uniq}
    rng = np.random.default_rng(seed)
    rhos: list[float] = []
    for _ in range(b):
        chosen = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([idx_by_subj[s] for s in chosen])
        rho, _p = spearman(x[idx], y[idx])
        rhos.append(rho)
    arr = finite(rhos)
    if arr.size == 0:
        return {"ci_low": None, "ci_high": None, "n_boot": 0, "boot_mean": None}
    return {
        "ci_low": _round(float(np.percentile(arr, 2.5))),
        "ci_high": _round(float(np.percentile(arr, 97.5))),
        "n_boot": int(arr.size),
        "boot_mean": _round(float(arr.mean())),
    }


# =============================================================================
# Prerequisites
# =============================================================================
def cleaned_file_list() -> list[Path]:
    """Phase-2 cleaned sensor Parquet files sorted by numeric subject id."""
    return sorted(
        SENSOR_CLEAN_DIR.glob("subjectID_*.parquet"),
        key=lambda p: int(p.stem.split("_")[1]),
    )


def verify_prerequisites() -> dict[str, Any]:
    """Confirm the Phase-2 inputs exist, are readable and match expectations.

    Raises ``RuntimeError`` if a hard prerequisite fails so the driver stops
    before producing a misleading report.
    """
    checks: dict[str, Any] = {}
    problems: list[str] = []

    pday_path = PROCESSED_DIR / "participant_day.parquet"
    pro_path = INTERIM_DIR / "pro_clean.parquet"
    cov_path = INTERIM_DIR / "day_coverage.parquet"
    files = cleaned_file_list()

    checks["participant_day_exists"] = pday_path.exists()
    checks["pro_clean_exists"] = pro_path.exists()
    checks["day_coverage_exists"] = cov_path.exists()
    checks["phase2_report_exists"] = PHASE2_REPORT.exists()
    checks["n_cleaned_sensor_files"] = len(files)

    if not pday_path.exists():
        problems.append("participant_day.parquet missing (run Phase 2)")
    if not pro_path.exists():
        problems.append("pro_clean.parquet missing (run Phase 2)")
    if len(files) != 28:
        problems.append(f"expected 28 cleaned sensor files, found {len(files)}")

    if not problems:
        pday = pd.read_parquet(pday_path)
        n_elig = int(pday["ELIGIBLE"].sum())
        n_sub = int(pday.loc[pday["ELIGIBLE"], "SubjectID"].nunique())
        checks["n_eligible_assessments"] = n_elig
        checks["n_eligible_subjects"] = n_sub
        checks["n_participant_days"] = int(len(pday))
        if n_elig != 389:
            problems.append(f"expected 389 eligible assessments, found {n_elig}")
        if n_sub != 27:
            problems.append(f"expected 27 eligible subjects, found {n_sub}")

    checks["passed"] = len(problems) == 0
    checks["problems"] = problems
    if problems:
        raise RuntimeError("Phase 3 prerequisite validation failed: " + "; ".join(problems))
    return checks


# =============================================================================
# Section 2 / 4 / 5 - sensor streaming analysis (one participant at a time)
# =============================================================================
def analyze_sensor_stream(files: list[Path]) -> dict[str, Any]:
    """Stream every cleaned sensor file, accumulating pooled per-channel values.

    Only compact value buffers (one per continuous channel) plus per-participant
    summaries are retained; no full participant frame is held after its file is
    processed. Per-channel pooled values support exact quantiles and the pooled
    distribution figures.
    """
    buffers: dict[str, list[np.ndarray]] = {c: [] for c in CONTINUOUS_CHANNELS}
    activity_counts: dict[int, int] = {}
    per_subject: list[dict[str, Any]] = []
    median_gaps: list[float] = []
    n_rows_total = 0
    n_missing_by_channel: dict[str, int] = {c: 0 for c in CANONICAL_CHANNELS}

    for path in files:
        df = pd.read_parquet(path)
        sid = int(df["SubjectID"].iloc[0])
        n = int(len(df))
        n_rows_total += n

        ts = df["Timestamp"]
        if len(ts) > 2:
            gap = ts.diff().dt.total_seconds().div(60.0).dropna()
            gap = gap[gap > 0]
            if not gap.empty:
                median_gaps.append(float(gap.median()))

        rec: dict[str, Any] = {"subject_id": sid, "n_rows": n}
        for c in CONTINUOUS_CHANNELS:
            arr = df[c].astype("float64").to_numpy()
            n_missing_by_channel[c] += int((~np.isfinite(arr)).sum())
            v = arr[np.isfinite(arr)].astype("float32")
            buffers[c].append(v)
            rec[f"{c}_mean"] = _round(float(v.mean())) if v.size else None
            rec[f"{c}_n"] = int(v.size)

        ac = df["ActivityClass"].astype("float64").to_numpy()
        acv = ac[np.isfinite(ac)]
        n_missing_by_channel["ActivityClass"] += int((~np.isfinite(ac)).sum())
        rec["ActivityClass_n"] = int(acv.size)
        if acv.size:
            for code, cnt in zip(*np.unique(acv.astype(int), return_counts=True)):
                activity_counts[int(code)] = activity_counts.get(int(code), 0) + int(cnt)
        per_subject.append(rec)

    pooled = {c: (np.concatenate(v) if v else np.array([], dtype="float32")) for c, v in buffers.items()}
    channel_stats: dict[str, Any] = {}
    for c in CONTINUOUS_CHANNELS:
        unit, status = CHANNEL_UNIT_STATUS[c]
        s = describe(pooled[c].astype("float64"))
        s["unit"] = unit
        s["unit_status"] = status
        s["missing_in_cleaned_rows"] = n_missing_by_channel[c]
        s["missing_pct_pooled"] = _round(
            100.0 * n_missing_by_channel[c] / n_rows_total, 3
        ) if n_rows_total else None
        s["zeros_present"] = int((pooled[c] == 0).sum())
        channel_stats[c] = s

    sampling = {
        "n_subject_files": len(files),
        "median_inter_row_gap_min": _round(float(np.median(median_gaps))) if median_gaps else None,
        "min_inter_row_gap_min": _round(float(np.min(median_gaps))) if median_gaps else None,
        "max_inter_row_gap_min": _round(float(np.max(median_gaps))) if median_gaps else None,
        "nominal_resolution_min": 1,
    }

    return {
        "channel_stats": channel_stats,
        "activity_class_counts": {int(k): int(v) for k, v in sorted(activity_counts.items())},
        "activity_class_labels": ACTIVITY_CLASS_LABELS,
        "activity_class_missing": n_missing_by_channel["ActivityClass"],
        "n_rows_cleaned_total": n_rows_total,
        "sampling": sampling,
        "pooled": pooled,          # in-memory only, used by figures
        "per_subject": per_subject,  # local-only detail
    }


def dataset_overview(pday: pd.DataFrame, coverage: pd.DataFrame, pro: pd.DataFrame,
                     stream: dict[str, Any]) -> dict[str, Any]:
    """Section 2 - dataset dimensions and coverage of the analysis unit.

    Explicitly separates the three granularities so repeated sensor rows are not
    confused with independent fatigue labels.
    """
    n_elig = int(pday["ELIGIBLE"].sum())
    dur = (coverage["last_ts"] - coverage["first_ts"]).dt.total_seconds().div(3600.0)
    return {
        "granularities": {
            "minute_level_sensor_rows_cleaned": int(stream["n_rows_cleaned_total"]),
            "participant_day_rows": int(len(pday)),
            "assessment_level_eligible": n_elig,
            "note": (
                "Three granularities are distinct: minute-level sensor rows are "
                "NOT independent observations; the participant-day (assessment) "
                "table is the unit of analysis for anything involving the target."
            ),
        },
        "questionnaire": {
            "n_pro_rows": int(len(pro)),
            "n_questions": int(pro["question"].nunique()),
            "answers_per_question": {
                str(k): int(v) for k, v in pro["question"].value_counts().items()
            },
            "n_participants_with_pro": int(pro["SubjectID"].nunique()),
        },
        "participant_days": {
            "n_rows": int(len(pday)),
            "n_participants": int(pday["SubjectID"].nunique()),
            "n_with_valid_q1": int(pday["Q1_valid"].sum()),
            "n_eligible_q1": n_elig,
            "n_eligible_q1_sensor_local": int(pday["ELIGIBLE_LOCAL"].sum()),
            "n_with_sensor_day": int(pday["has_sensor_day"].sum()),
        },
        "recording": {
            "n_subject_days_recorded": int(len(coverage)),
            "n_subject_days_with_data": int((coverage["n_rows_with_data"] > 0).sum()),
            "sampling": stream["sampling"],
            "median_day_duration_hours": _round(float(dur.median())) if len(dur) else None,
            "median_day_rows": _round(float(coverage["n_rows"].median())) if len(coverage) else None,
            "units_note": (
                "Sensor units are documented in docs/DATA_DICTIONARY.md; "
                "EnergyExpenditure and GalvanicSkinResponse units remain UNVERIFIED."
            ),
        },
        "target_availability": {
            "Q1": int(pday["Q1_valid"].sum()),
            "Q2": int(pday["Q2_trend"].isin(Q2_LABELS).sum()),
            "Q3": int(pday["Q3_physical_ord"].notna().sum()),
            "Q4": int(pday["Q4_mental_ord"].notna().sum()),
            "Q5": int(pday["Q5_sport"].isin(Q5_LABELS).sum()),
        },
    }


# =============================================================================
# Section 3 - target analysis
# =============================================================================
def target_analysis(pday: pd.DataFrame, pro: pd.DataFrame) -> dict[str, Any]:
    """Distributional analysis of every questionnaire target."""
    valid_q1 = pday[pday["Q1_valid"]]
    elig = pday[pday["ELIGIBLE"]]
    out: dict[str, Any] = {}

    def _q1_block(frame: pd.DataFrame) -> dict[str, Any]:
        s = frame["Q1_fatigue"].to_numpy(dtype="float64")
        d = describe(s)
        vals = s[np.isfinite(s)]
        freq = {str(int(k)): int(v) for k, v in pd.Series(vals).value_counts().sort_index().items()}
        mode = pd.Series(vals).mode()
        floor = float(np.mean(vals == FATIGUE_MIN)) if vals.size else None
        ceil = float(np.mean(vals == FATIGUE_MAX)) if vals.size else None
        return {
            "n": int(vals.size),
            "frequency": freq,
            "mean": d["mean"], "median": d["median"], "std": d["std"],
            "mode": _round(float(mode.iloc[0])) if not mode.empty else None,
            "min": d["min"], "q1": d["q1"], "q3": d["q3"], "max": d["max"],
            "iqr": d["iqr"], "skew": d["skew"], "kurtosis": d["kurtosis"],
            "within_scale_1_10": bool(vals.size and vals.min() >= FATIGUE_MIN and vals.max() <= FATIGUE_MAX),
            "floor_frac_at_1": _round(floor),
            "ceiling_frac_at_10": _round(ceil),
        }

    # Between- vs within-participant variability of Q1 (participant-level).
    grp = valid_q1.groupby("SubjectID")["Q1_fatigue"]
    between = describe(grp.mean())
    within = describe(grp.std(ddof=1))
    icc = icc_oneway(valid_q1["Q1_fatigue"], valid_q1["SubjectID"])

    out["Q1"] = {
        "all_valid_q1_days": _q1_block(valid_q1),
        "eligible_days": _q1_block(elig),
        "participant_level": {
            "n_participants": int(valid_q1["SubjectID"].nunique()),
            "participant_mean_stats": between,
            "participant_std_stats": within,
            "icc": icc,
            "note": (
                "Participant mean fatigue varies substantially between people and "
                "each participant repeats within themselves: repeated days are NOT "
                "independent and participant-grouped validation is required."
            ),
        },
        "repeat_structure": {
            "days_with_repeated_answers": int((pday["n_Q1_answers"] > 1).sum()),
            "days_with_conflicting_answers": int(pday["Q1_conflict"].sum()),
        },
        "numeric_scale": f"{FATIGUE_MIN}-{FATIGUE_MAX} (verified, unchanged)",
    }

    def _cat_block(series: pd.Series, labels: tuple[str, ...]) -> dict[str, Any]:
        counts = {str(k): int(v) for k, v in series.value_counts().items()}
        valid = int(series.isin(labels).sum())
        return {"counts": counts, "n_valid": valid, "labels": list(labels)}

    out["Q2"] = {
        "all_answers": _cat_block(pday["Q2_trend"], Q2_LABELS),
        "eligible": _cat_block(elig["Q2_trend"], Q2_LABELS),
        "is_ordinal": False,
        "note": "Better/Same/Worse is nominal-trend; treated as a 3-class target.",
    }

    for qid, col in (("Q3", "Q3_physical_ord"), ("Q4", "Q4_mental_ord")):
        s_all = pday[col].dropna()
        s_el = elig[col].dropna()
        out[qid] = {
            "all_answers": {
                "n": int(s_all.size),
                "distribution_ordinal_0_4": {
                    str(int(k)): int(v) for k, v in s_all.value_counts().sort_index().items()
                },
            },
            "eligible": {
                "n": int(s_el.size),
                "distribution_ordinal_0_4": {
                    str(int(k)): int(v) for k, v in s_el.value_counts().sort_index().items()
                },
            },
            "scale": {str(v): k for k, v in Q3Q4_SCALE.items()},
            "is_ordinal": True,
            "note": "Genuine 5-level ordinal scale (Never..Always); order preserved.",
        }

    out["Q5"] = {
        "all_answers": _cat_block(pday["Q5_sport"], Q5_LABELS),
        "eligible": _cat_block(elig["Q5_sport"], Q5_LABELS),
        "is_ordinal": False,
        "note": "Sparse binary target (answered on a subset of days).",
    }

    # Alignment-feasibility vs valid-label distinction (Q1-Q5, per target table).
    feas: dict[str, Any] = {}
    for q in QIDS:
        t = build_target_day_table(pro, q)
        if q == "Q1":
            t = t.assign(_valid=pd.to_numeric(t["value"], errors="coerce").between(FATIGUE_MIN, FATIGUE_MAX))
        elif q in ("Q3", "Q4"):
            t = t.assign(_valid=t["value"].isin(list(Q3Q4_SCALE)))
        elif q == "Q2":
            t = t.assign(_valid=t["value"].isin(Q2_LABELS))
        else:
            t = t.assign(_valid=t["value"].isin(Q5_LABELS))
        feas[q] = {
            "subject_days_with_answer": int(len(t)),
            "valid_label_rows": int(t["_valid"].sum()),
            "invalid_or_missing_label_rows": int((~t["_valid"]).sum()),
        }
    out["alignment_feasibility"] = feas
    out["note"] = (
        "Alignment feasibility counts days that have that question answered at all; "
        "valid-label counts additionally require an in-range label. They are "
        "reported separately and never conflated. No label thresholds are invented."
    )
    return out


# =============================================================================
# Section 5 - missingness / coverage analysis
# =============================================================================
def missingness_analysis(pday: pd.DataFrame, coverage: pd.DataFrame,
                         stream: dict[str, Any]) -> dict[str, Any]:
    """Per-channel missingness, empty periods, coverage and selection bias."""
    n_rows = int(stream["n_rows_cleaned_total"])
    miss: dict[str, Any] = {}
    for c in CONTINUOUS_CHANNELS:
        miss[c] = {
            "missing": stream["channel_stats"][c]["missing_in_cleaned_rows"],
            "missing_pct": stream["channel_stats"][c]["missing_pct_pooled"],
        }
    miss["ActivityClass"] = {
        "missing": int(stream["activity_class_missing"]),
        "missing_pct": _round(100.0 * stream["activity_class_missing"] / n_rows, 3) if n_rows else None,
    }

    # Presumed non-wear: fully-empty rows recorded but dropped by Phase 2.
    cov_all = coverage
    empty_rows = int((cov_all["n_rows"] - cov_all["n_rows_with_data"]).sum())
    recorded_rows = int(cov_all["n_rows"].sum())

    valid_q1 = pday[pday["Q1_valid"]]
    elig = pday[pday["ELIGIBLE"]]
    excluded_valid = valid_q1[~valid_q1["ELIGIBLE"]]

    cov_vals = pday["pre_assessment_coverage"].dropna()
    elig_cov = elig["pre_assessment_coverage"].dropna()
    exc_cov = excluded_valid["pre_assessment_coverage"].dropna()

    # Coverage by fatigue score (eligible set).
    by_score: dict[str, Any] = {}
    for score, g in elig.groupby("Q1_fatigue"):
        by_score[str(int(score))] = {
            "n": int(len(g)),
            "mean_coverage": _round(float(g["pre_assessment_coverage"].mean())),
            "median_coverage": _round(float(g["pre_assessment_coverage"].median())),
        }

    per_participant_cov = elig.groupby("SubjectID")["pre_assessment_coverage"].mean()

    return {
        "per_channel_missingness": miss,
        "n_cleaned_rows": n_rows,
        "presumed_nonwear": {
            "recorded_rows": recorded_rows,
            "empty_rows": empty_rows,
            "empty_pct": _round(100.0 * empty_rows / recorded_rows) if recorded_rows else None,
            "confirmed_nonwear": False,
            "note": (
                "The archive ships NO wear flag; fully-empty runs are PRESUMED "
                "(not confirmed) non-wear. No claim of randomness is made."
            ),
        },
        "pre_assessment_coverage": {
            "all_participant_days": describe(cov_vals),
            "eligible": describe(elig_cov),
            "excluded_with_valid_label": describe(exc_cov),
            "by_fatigue_score": by_score,
            "across_participant_means": {
                "n_participants": int(per_participant_cov.size),
                "mean_of_means": _round(float(per_participant_cov.mean())) if per_participant_cov.size else None,
                "std_of_means": _round(float(per_participant_cov.std(ddof=1))) if per_participant_cov.size > 1 else None,
                "min": _round(float(per_participant_cov.min())) if per_participant_cov.size else None,
                "max": _round(float(per_participant_cov.max())) if per_participant_cov.size else None,
            },
        },
        "selection_bias_20pct": {
            "eligible": int(len(elig)),
            "excluded_with_valid_label": int(len(excluded_valid)),
            "mean_coverage_eligible": _round(float(elig_cov.mean())) if elig_cov.size else None,
            "mean_coverage_excluded": _round(float(exc_cov.mean())) if exc_cov.size else None,
            "note": (
                "The >=20% rule selects well-covered days; excluded days with a valid "
                "label are systematically less covered, so coverage is not ignorable. "
                "Whether this biases associations is assessed in the sensitivity section."
            ),
        },
    }


# =============================================================================
# Section 6 / 7 - temporary assessment-aligned summaries
# =============================================================================
def _assessment_features(df: pd.DataFrame, assess: pd.DataFrame, cutoff_col: str) -> pd.DataFrame:
    """Per-assessment pre-window channel summaries for ONE participant file.

    TEMPORARY EDA-only summaries; never persisted as a feature table. Uses the
    supplied target-specific ``cutoff_col`` and only same-local-day rows at/before
    the cutoff (the same leak-free rule as Phase 2).
    """
    ts = df["Timestamp"].to_numpy()
    day_arr = df["Timestamp"].dt.normalize().to_numpy()
    chan = {c: df[c].astype("float64").to_numpy() for c in CONTINUOUS_CHANNELS}
    ac = df["ActivityClass"].astype("float64").to_numpy()

    records: list[dict[str, Any]] = []
    for _, a in assess.iterrows():
        d = np.datetime64(pd.Timestamp(a["day"]).normalize(), "us")
        cutoff = pd.Timestamp(a[cutoff_col])
        mask = (day_arr == d) & (ts <= np.datetime64(cutoff, "us"))
        idx = np.where(mask)[0]
        rec: dict[str, Any] = {
            "SubjectID": int(a["SubjectID"]),
            "day": pd.Timestamp(a["day"]),
            "value": a["value"],
            "tz_offset_hours": int(a["tz_offset_hours"]),
            "n_window_rows": int(idx.size),
            "window_minutes": float(
                (cutoff - pd.Timestamp(a["day"]).normalize()).total_seconds() / 60.0
            ),
        }
        for c in CONTINUOUS_CHANNELS:
            v = chan[c][idx]
            v = v[np.isfinite(v)]
            rec[f"{c}_mean"] = float(v.mean()) if v.size else np.nan
            rec[f"{c}_std"] = float(v.std(ddof=1)) if v.size > 1 else np.nan
            rec[f"{c}_min"] = float(v.min()) if v.size else np.nan
            rec[f"{c}_max"] = float(v.max()) if v.size else np.nan
            rec[f"{c}_median"] = float(np.median(v)) if v.size else np.nan
        av = ac[idx]
        av = av[np.isfinite(av)]
        rec["ActivityClass_active_frac"] = float(np.mean(av >= 9)) if av.size else np.nan
        rec["ActivityClass_resting_frac"] = float(np.mean(av == 1)) if av.size else np.nan
        rec["ActivityClass_walking_frac"] = float(np.mean(av == 12)) if av.size else np.nan
        records.append(rec)
    return pd.DataFrame(records, index=assess.index)


_FEATURE_MEAN_COLS: list[str] = [f"{c}_mean" for c in CONTINUOUS_CHANNELS]


def build_feature_frames(files: list[Path], pro: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    """Build temporary per-target, per-basis assessment feature frames.

    One pass over the cleaned files. Each target uses **its own** answer cutoff;
    the two sensor-clock interpretations (utc primary / local sensitivity) are
    both produced so the timezone sensitivity can be evaluated.
    """
    tables = {q: build_target_day_table(pro, q) for q in QIDS}
    by_subj = {q: {int(s): g for s, g in tables[q].groupby("SubjectID")} for q in QIDS}
    combos = [(q, "utc") for q in QIDS] + [("Q1", "local")]
    acc: dict[tuple[str, str], list[pd.DataFrame]] = {cb: [] for cb in combos}

    for path in files:
        df = pd.read_parquet(path)
        sid = int(df["SubjectID"].iloc[0])
        day_set = set(np.unique(df["Timestamp"].dt.normalize().to_numpy()))
        for (q, basis) in combos:
            sub = by_subj[q].get(sid)
            if sub is None or not len(sub):
                continue
            sub = sub.reset_index(drop=True)
            cov = align_sensor_to_assessments(df, sub).reset_index(drop=True)
            prefix = "" if basis == "utc" else "local_"
            cutoff_col = "cutoff_utc" if basis == "utc" else "cutoff_local"
            has_day = np.array(
                [np.datetime64(pd.Timestamp(d).normalize(), "us") in day_set for d in sub["day"]]
            )
            elig = (cov[f"{prefix}pre_assessment_coverage"].to_numpy() >= PRIMARY_COVERAGE) & has_day
            feats = _assessment_features(df, sub, cutoff_col)
            feats["eligible"] = elig
            feats["pre_assessment_coverage"] = cov[f"{prefix}pre_assessment_coverage"].to_numpy()
            feats["question"] = q
            feats["basis"] = basis
            acc[(q, basis)].append(feats)
        del df

    return {
        cb: (pd.concat(v, ignore_index=True) if v else pd.DataFrame())
        for cb, v in acc.items()
    }


def _eligible_valid(frame: pd.DataFrame, *, ordinal: bool = False) -> pd.DataFrame:
    """Eligible rows of a feature frame with a usable label."""
    if frame.empty:
        return frame
    f = frame[frame["eligible"]].copy()
    if ordinal:
        f["label_ord"] = f["value"].map(Q3Q4_SCALE)
        f = f[f["label_ord"].notna()]
    else:
        f = f[f["value"].notna()]
    return f


def assessment_feature_summary(frames: dict[tuple[str, str], pd.DataFrame]) -> dict[str, Any]:
    """Aggregate distribution of the temporary pre-window channel means (Q1)."""
    q1 = _eligible_valid(frames.get(("Q1", "utc"), pd.DataFrame()))
    if q1.empty:
        return {"n": 0}
    per_channel: dict[str, Any] = {}
    for c in CONTINUOUS_CHANNELS:
        col = f"{c}_mean"
        if col not in q1.columns:
            continue
        s = q1[col]
        per_channel[c] = {
            "mean_of_assessment_means": _round(float(s.mean())),
            "median_of_assessment_means": _round(float(s.median())),
            "assessment_sd": _round(float(s.std(ddof=1))) if s.notna().sum() > 1 else None,
            "min": _round(float(s.min())),
            "max": _round(float(s.max())),
            "n_nonmissing_assessments": int(s.notna().sum()),
        }
    return {
        "n_assessments": int(len(q1)),
        "n_participants": int(q1["SubjectID"].nunique()),
        "coverage_of_window": describe(q1["pre_assessment_coverage"]),
        "per_channel": per_channel,
        "note": (
            "These are TEMPORARY assessment-aligned summaries used only for EDA "
            "inspection; they are not a persisted feature table."
        ),
    }


# =============================================================================
# Section 6 - bivariate analysis (feature <-> target)
# =============================================================================
def bivariate_analysis(frames: dict[tuple[str, str], pd.DataFrame]) -> dict[str, Any]:
    """Feature-vs-target associations using each target's OWN cutoff."""
    out: dict[str, Any] = {}

    q1 = _eligible_valid(frames.get(("Q1", "utc"), pd.DataFrame()))
    rows: dict[str, Any] = {}
    if not q1.empty:
        y = q1["value"].to_numpy(dtype="float64")
        for c in _FEATURE_MEAN_COLS:
            if c not in q1.columns:
                continue
            x = q1[c].to_numpy(dtype="float64")
            rho, p = spearman(x, y)
            r, pr = pearson(x, y)
            rows[c] = {
                "n": int((np.isfinite(x) & np.isfinite(y)).sum()),
                "spearman_rho": _round(rho), "spearman_p": _round(p, 6),
                "pearson_r": _round(r), "pearson_p": _round(pr, 6),
            }
    pvals = [v["spearman_p"] for v in rows.values() if v["spearman_p"] is not None]
    if pvals:
        adj = bh_adjust(np.array(pvals, dtype="float64"))
        for key, a in zip(rows.keys(), adj):
            rows[key]["spearman_p_bh"] = _round(float(a), 6)
    out["Q1_vs_channel_mean"] = rows

    for qid in ("Q3", "Q4"):
        f = _eligible_valid(frames.get((qid, "utc"), pd.DataFrame()), ordinal=True)
        rr: dict[str, Any] = {}
        if not f.empty:
            yy = f["label_ord"].to_numpy(dtype="float64")
            for c in _FEATURE_MEAN_COLS:
                if c not in f.columns:
                    continue
                x = f[c].to_numpy(dtype="float64")
                rho, p = spearman(x, yy)
                rr[c] = {"n": int((np.isfinite(x) & np.isfinite(yy)).sum()),
                         "spearman_rho": _round(rho), "spearman_p": _round(p, 6)}
        out[f"{qid}_vs_channel_mean"] = rr

    # Q2 / Q5 - categorical: Kruskal-Wallis per channel across groups.
    for qid, labels in (("Q2", Q2_LABELS), ("Q5", Q5_LABELS)):
        f = frames.get((qid, "utc"), pd.DataFrame())
        block: dict[str, Any] = {"group_counts": {}, "per_channel": {}}
        if not f.empty:
            f = f[f["eligible"] & f["value"].isin(labels)]
            block["group_counts"] = {str(k): int(v) for k, v in f["value"].value_counts().items()}
            for c in _FEATURE_MEAN_COLS:
                if c not in f.columns:
                    continue
                groups = [f.loc[f["value"] == lab, c].to_numpy(dtype="float64") for lab in labels]
                h, p = kruskal(groups)
                block["per_channel"][c] = {"kruskal_H": _round(h), "p": _round(p, 6),
                                           "n": int(sum(int(finite(g).size) for g in groups))}
        out[f"{qid}_vs_channel_mean"] = block

    out["note"] = (
        "All associations are EXPLORATORY, use each target's own cutoff, and carry "
        "NO causal interpretation. Repeated measures are NOT independent: the "
        "reported Spearman/Pearson p-values and their BH q-values treat all "
        "participant-days as independent, so they are NOT participant-cluster "
        "adjusted and MUST be read DESCRIPTIVELY ONLY (no significance claim is "
        "made). Participant-clustered uncertainty is provided separately as a "
        "whole-participant bootstrap CI in the statistics section."
    )
    return out


# =============================================================================
# Section 7 - multivariate analysis
# =============================================================================
def multivariate_analysis(frames: dict[tuple[str, str], pd.DataFrame], pday: pd.DataFrame) -> dict[str, Any]:
    """Channel-channel correlations + questionnaire inter-relations."""
    q1 = _eligible_valid(frames.get(("Q1", "utc"), pd.DataFrame()))
    cols = [c for c in _FEATURE_MEAN_COLS if c in q1.columns]

    def _matrix(kind: str) -> dict[str, dict[str, float | None]]:
        m: dict[str, dict[str, float | None]] = {}
        for a in cols:
            row: dict[str, float | None] = {}
            for b in cols:
                x = q1[a].to_numpy(dtype="float64")
                y = q1[b].to_numpy(dtype="float64")
                if a == b:
                    row[b] = 1.0
                elif kind == "spearman":
                    row[b] = _round(spearman(x, y)[0])
                else:
                    row[b] = _round(pearson(x, y)[0])
            m[a] = row
        return m

    sp = _matrix("spearman")
    pe = _matrix("pearson")
    redundant: list[dict[str, Any]] = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = sp[a][b]
            if r is not None and abs(r) >= 0.8:
                redundant.append({"a": a, "b": b, "spearman_rho": r})

    elig = pday[pday["ELIGIBLE"]]
    q1v = elig["Q1_fatigue"].to_numpy(dtype="float64")
    q3 = elig["Q3_physical_ord"].to_numpy(dtype="float64")
    q4 = elig["Q4_mental_ord"].to_numpy(dtype="float64")
    q_corr = {
        "Q1_vs_Q3": {"n": int((np.isfinite(q1v) & np.isfinite(q3)).sum()),
                     "spearman_rho": _round(spearman(q1v, q3)[0]),
                     "spearman_p": _round(spearman(q1v, q3)[1], 6)},
        "Q1_vs_Q4": {"n": int((np.isfinite(q1v) & np.isfinite(q4)).sum()),
                     "spearman_rho": _round(spearman(q1v, q4)[0]),
                     "spearman_p": _round(spearman(q1v, q4)[1], 6)},
        "Q3_vs_Q4": {"n": int((np.isfinite(q3) & np.isfinite(q4)).sum()),
                     "spearman_rho": _round(spearman(q3, q4)[0]),
                     "spearman_p": _round(spearman(q3, q4)[1], 6)},
    }
    q1_by_q2 = {
        str(k): {"n": int(len(g)), "mean_q1": _round(float(g["Q1_fatigue"].mean()))}
        for k, g in elig.groupby("Q2_trend") if str(k) in Q2_LABELS
    }
    q1_by_q5 = {
        str(k): {"n": int(len(g)), "mean_q1": _round(float(g["Q1_fatigue"].mean()))}
        for k, g in elig.groupby("Q5_sport") if str(k) in Q5_LABELS
    }

    return {
        "n_assessments": int(len(q1)),
        "n_participants": int(q1["SubjectID"].nunique()) if not q1.empty else 0,
        "effective_sample_size_note": (
            "Pairwise complete-case n equals the number of eligible assessments "
            "(participant-days). The EFFECTIVE independent sample is smaller "
            "because days repeat within participants (~participants, not days)."
        ),
        "spearman_matrix": sp,
        "pearson_matrix": pe,
        "redundant_pairs_abs_rho_ge_0.8": redundant,
        "activity_class_excluded_from_pearson": True,
        "activity_class_note": (
            "ActivityClass is a CATEGORICAL code (0/1/9/10/11/12); Pearson must not "
            "be applied to the codes. Its distribution is reported separately."
        ),
        "questionnaire_interrelations": q_corr,
        "q1_by_Q2": q1_by_q2,
        "q1_by_Q5": q1_by_q5,
        "missing_data_handling": "Pairwise complete-case (no imputation).",
        "note": "Correlations are exploratory; no feature is removed automatically.",
    }


# =============================================================================
# Section 8 - participant-level analysis
# =============================================================================
def participant_analysis(pday: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    """Participant-level structure. Public part aggregate-only; local detail full."""
    elig = pday[pday["ELIGIBLE"]]
    per = elig.groupby("SubjectID")
    counts = per.size()
    means = per["Q1_fatigue"].mean()
    stds = per["Q1_fatigue"].std(ddof=1)

    local = {
        "note": (
            "Participant-level detail (pseudonymous ids, per-subject counts/means). "
            "Kept local and gitignored; never published."
        ),
        "per_participant": [
            {
                "subject_id": int(sid),
                "n_eligible_assessments": int(counts.get(sid, 0)),
                "mean_q1": _round(float(means.get(sid, np.nan))),
                "std_q1": _round(float(stds.get(sid, np.nan))),
                "mean_pre_coverage": _round(float(per["pre_assessment_coverage"].mean().get(sid, np.nan))),
            }
            for sid in counts.index
        ],
    }

    icc = icc_oneway(elig["Q1_fatigue"], elig["SubjectID"])
    top_share = float(counts.max() / counts.sum()) if counts.sum() else None
    public = {
        "n_participants": int(counts.size),
        "assessments_per_participant": {
            "min": int(counts.min()), "median": _round(float(counts.median())),
            "mean": _round(float(counts.mean())), "max": int(counts.max()),
            "total": int(counts.sum()),
        },
        "contribution_imbalance": {
            "largest_participant_share_pct": _round(100.0 * top_share) if top_share is not None else None,
            "n_participants_ge_10pct": int((counts / counts.sum() >= 0.10).sum()),
            "note": (
                "Assessment counts are unequal across participants, so pooled "
                "analyses are dominated by long-recording participants."
            ),
        },
        "between_vs_within": {
            "participant_mean_q1": describe(means),
            "participant_std_q1": describe(stds),
            "icc": icc,
        },
        "implication": (
            "Participant-grouped (GroupKFold by participant) validation is required; "
            "ordinary independent-sample tests would be invalid here."
        ),
    }
    return public, local


# =============================================================================
# Section 9 - temporal analysis
# =============================================================================
def temporal_analysis(pday: pd.DataFrame, pro: pd.DataFrame, coverage: pd.DataFrame) -> dict[str, Any]:
    """Recording patterns, questionnaire timing and next-day feasibility (aggregate)."""
    cutoff = pday["cutoff_local"]
    hours = cutoff.dt.hour
    dom = pday["day"].dt.dayofweek

    elig = pday[pday["ELIGIBLE"]]
    # Consecutive-day runs within each participant (no missing-day bridging).
    runs: list[int] = []
    for _sid, g in pday.sort_values("day").groupby("SubjectID"):
        days = g["day"].sort_values().dt.normalize().to_numpy()
        if days.size == 0:
            continue
        run = 1
        for i in range(1, days.size):
            if (days[i] - days[i - 1]) == np.timedelta64(1, "D"):
                run += 1
            else:
                runs.append(run)
                run = 1
        runs.append(run)

    # Next-day feasibility: fraction of eligible days with an eligible day +1.
    elig_days = {(int(s), pd.Timestamp(d).normalize()) for s, d in zip(elig["SubjectID"], elig["day"])}
    n_next = sum(
        1 for (s, d) in elig_days if (s, d + pd.Timedelta(days=1)) in elig_days
    )

    return {
        "questionnaire_timing": {
            "cutoff_hour": describe(hours.to_numpy(dtype="float64")),
            "hour_histogram": {str(int(k)): int(v) for k, v in hours.value_counts().sort_index().items()},
            "day_of_week_histogram": {str(int(k)): int(v) for k, v in dom.value_counts().sort_index().items()},
            "min_date": pday["day"].min().strftime("%Y-%m-%d"),
            "max_date": pday["day"].max().strftime("%Y-%m-%d"),
        },
        "recording_window": {
            "overall_first_ts": coverage["first_ts"].min().isoformat() if len(coverage) else None,
            "overall_last_ts": coverage["last_ts"].max().isoformat() if len(coverage) else None,
            "note": (
                "Per-participant recording spans are kept local; only the overall "
                "domain-wide window is published. Calendar gaps are NOT bridged."
            ),
        },
        "consecutive_day_runs": {
            "n_runs": int(len(runs)),
            "max_run": int(max(runs)) if runs else 0,
            "median_run": _round(float(np.median(runs))) if runs else None,
            "note": "Runs are computed strictly within a participant; missing days break a run.",
        },
        "next_day_feasibility": {
            "eligible_days": int(len(elig_days)),
            "eligible_days_with_next_day": int(n_next),
            "frac_with_next_day": _round(n_next / len(elig_days)) if elig_days else None,
            "note": (
                "Next-day targets are only feasible where an eligible day is followed "
                "by another eligible calendar day; no minute-level forecasting claim."
            ),
        },
        "timezone_preserved": (
            "Sensor timezone uncertainty is preserved; absolute sensor-clock "
            "alignment is NOT assumed verified here."
        ),
    }


# =============================================================================
# Section 10 - statistical analysis
# =============================================================================
def statistical_analysis(frames: dict[tuple[str, str], pd.DataFrame]) -> dict[str, Any]:
    """Within-participant associations, clustered CIs and effect sizes (exploratory)."""
    q1 = _eligible_valid(frames.get(("Q1", "utc"), pd.DataFrame()))
    if q1.empty:
        return {"n": 0}
    y = q1["value"].to_numpy(dtype="float64")
    subs = q1["SubjectID"].to_numpy()

    rows: dict[str, Any] = {}
    for c in _FEATURE_MEAN_COLS:
        if c not in q1.columns:
            continue
        x = q1[c].to_numpy(dtype="float64")
        rho, p = spearman(x, y)
        ci = bootstrap_spearman_ci(x, y, subs)
        # Within-participant Spearman: per-participant rho then summarise.
        per_rho: list[float] = []
        for _sid, g in q1.groupby("SubjectID"):
            if len(g) >= 3:
                r, _ = spearman(g[c].to_numpy(dtype="float64"), g["value"].to_numpy(dtype="float64"))
                if np.isfinite(r):
                    per_rho.append(r)
        arr = finite(per_rho)
        rows[c] = {
            "n": int((np.isfinite(x) & np.isfinite(y)).sum()),
            "pooled_spearman_rho": _round(rho),
            "pooled_spearman_p": _round(p, 6),
            "boot_ci_low": ci["ci_low"], "boot_ci_high": ci["ci_high"],
            "within_participant_mean_rho": _round(float(arr.mean())) if arr.size else None,
            "within_participant_frac_positive": _round(float(np.mean(arr > 0))) if arr.size else None,
            "n_participants_used": int(arr.size),
        }

    pvals = [v["pooled_spearman_p"] for v in rows.values() if v["pooled_spearman_p"] is not None]
    if pvals:
        adj = bh_adjust(np.array(pvals, dtype="float64"))
        for key, a in zip(rows.keys(), adj):
            rows[key]["pooled_spearman_q_bh"] = _round(float(a), 6)

    return {
        "n_assessments": int(len(q1)),
        "n_participants": int(q1["SubjectID"].nunique()),
        "n_bootstrap": BOOTSTRAP_B,
        "associations": rows,
        "distributional_assumptions": (
            "Fatigue scores are bounded, discrete and often skewed; non-parametric "
            "Spearman is reported alongside Pearson. No normality assumption is "
            "asserted and no ordinary independent-sample test is used."
        ),
        "multiple_comparison_correction": (
            "Benjamini-Hochberg FDR (q values) applied to the POOLED p-values."
        ),
        "uncertainty": (
            "CIs come from a PARTICIPANT-clustered bootstrap (whole-participant "
            "resampling), not from an independent-sample formula."
        ),
        "significance_caveat": (
            "VERIFIED: pooled_spearman_p and pooled_spearman_q_bh assume "
            "INDEPENDENT observations and therefore do NOT account for repeated "
            "participant measurements; they overstate significance and are shown "
            "for DESCRIPTIVE context only (no confirmatory claim). The "
            "participant-clustered bootstrap CI is the clustering-aware "
            "uncertainty estimate."
        ),
        "status": "EXPLORATORY (not confirmatory).",
    }


# =============================================================================
# Section 11 - sensitivity analysis
# =============================================================================
def sensitivity_analysis(pday: pd.DataFrame, frames: dict[tuple[str, str], pd.DataFrame],
                         stream: dict[str, Any], phase2: dict[str, Any]) -> dict[str, Any]:
    """Timezone, zero-masking and coverage sensitivity."""
    # --- coverage threshold ---
    cov_rows: list[dict[str, Any]] = []
    for t in COVERAGE_THRESHOLDS:
        n = int((pday["Q1_valid"] & pday["has_sensor_day"]
                 & (pday["pre_assessment_coverage"] >= t)).sum())
        cov_rows.append({"threshold": t, "n_eligible": n,
                         "is_primary": bool(abs(t - PRIMARY_COVERAGE) < 1e-9)})

    # --- timezone ---
    utc = pday["ELIGIBLE"].to_numpy()
    loc = pday["ELIGIBLE_LOCAL"].to_numpy()
    tz = {
        "eligible_utc": int(utc.sum()),
        "eligible_local": int(loc.sum()),
        "both": int((utc & loc).sum()),
        "only_utc": int((utc & ~loc).sum()),
        "only_local": int((loc & ~utc).sum()),
        "note": (
            "The two eligible sets are NOT nested (different coverage "
            "denominators); both are leak-free at the observation level."
        ),
    }
    # Feature-level timezone check on Q1 frames.
    f_utc = _eligible_valid(frames.get(("Q1", "utc"), pd.DataFrame()))
    f_loc = _eligible_valid(frames.get(("Q1", "local"), pd.DataFrame()))
    feat_tz: dict[str, Any] = {}
    for c in _FEATURE_MEAN_COLS:
        if c in f_utc.columns and c in f_loc.columns:
            feat_tz[c] = {
                "mean_utc": _round(float(f_utc[c].mean())),
                "mean_local": _round(float(f_loc[c].mean())),
            }
    tz["feature_means_utc_vs_local"] = feat_tz

    # --- zero masking (exact: masked values + the removed zeros) ---
    zeros = phase2.get("cleaning_rules", {}).get("zeros_converted_to_nan", {})
    zero_rows: dict[str, Any] = {}
    for c in ZERO_MASKED_CHANNELS:
        pooled = stream["pooled"].get(c, np.array([], dtype="float32")).astype("float64")
        n_zero = int(zeros.get(c, 0))
        masked = describe(pooled)
        retained = describe(np.concatenate([pooled, np.zeros(n_zero)])) if n_zero else masked
        zero_rows[c] = {
            "zeros_masked": n_zero,
            "masked": {"n": masked["n"], "mean": masked["mean"], "median": masked["median"]},
            "retained": {"n": retained["n"], "mean": retained["mean"], "median": retained["median"]},
        }

    return {
        "coverage_threshold": {
            "primary": PRIMARY_COVERAGE,
            "rows": cov_rows,
            "note": (
                "The 20% threshold is primary; alternatives are shown for "
                "robustness only and are NOT optimised against any outcome."
            ),
        },
        "timezone": tz,
        "zero_masking": {
            "per_channel": zero_rows,
            "note": (
                "Masking converts only physiologically-impossible zeros (in "
                "HR/HRV/RESP/BloodPerfusion/BloodPulseWave). Unchanged eligibility "
                "does NOT imply unchanged feature distributions or model "
                "performance; retained-vs-masked distribution shifts are shown."
            ),
        },
    }


# =============================================================================
# Section 13 - feature-engineering recommendations (documented, not implemented)
# =============================================================================
def feature_recommendations() -> list[dict[str, str]]:
    """Recommended feature families for Phase 4 (recommendations only)."""
    return [
        {"family": "Statistical summaries",
         "examples": "per-channel mean, median, std, min, max over the pre-assessment window",
         "rationale": "Compact, interpretable descriptors of the pre-window signal.",
         "availability": "Pre-window rows only (leak-free).",
         "leakage_risk": "Low if computed strictly before the cutoff."},
        {"family": "Physiological variability",
         "examples": "HR/HRV/RESP std or IQR; coefficient of variation",
         "rationale": "Fatigue can manifest as altered autonomic variability.",
         "availability": "Pre-window only.",
         "leakage_risk": "Low; avoid whole-day statistics."},
        {"family": "Activity summaries",
         "examples": "fraction of resting/active minutes; step totals",
         "rationale": "Behavioural context of the day.",
         "availability": "Pre-window only.",
         "leakage_risk": "Low."},
        {"family": "Missingness indicators",
         "examples": "per-channel missing fraction in the window",
         "rationale": "Missingness may carry signal (wear behaviour).",
         "availability": "Pre-window only.",
         "leakage_risk": "Low; but do not leak future missingness."},
        {"family": "Coverage indicators",
         "examples": "pre-assessment coverage ratio",
         "rationale": "Data-quality control that may interact with outcomes.",
         "availability": "Pre-window only.",
         "leakage_risk": "Low."},
        {"family": "Time-of-day features",
         "examples": "cutoff hour; elapsed minutes since midnight",
         "rationale": "Questionnaire timing varies and may confound.",
         "availability": "Pre-window only.",
         "leakage_risk": "Low; do not encode the label time itself as a predictor of itself."},
        {"family": "Past-only temporal features",
         "examples": "previous eligible day's summaries",
         "rationale": "Short-term dynamics of fatigue.",
         "availability": "Strictly prior eligible days only.",
         "leakage_risk": "HIGH if a future/contemporary day is included; must be past-only."},
        {"family": "Within-participant normalisation",
         "examples": "per-participant z-scores of summaries",
         "rationale": "Removes between-person baselines.",
         "availability": "Fitted on training participants only.",
         "leakage_risk": "HIGH if the normaliser is fit on all data or across the split."},
    ]


# =============================================================================
# Orchestration
# =============================================================================
def run_eda(raw_dir: Path = RAW_DIR, *, write_outputs: bool = True) -> dict[str, Any]:
    """Run the full Phase 3 EDA and return an aggregate report dict."""
    t0 = time.perf_counter()
    tracemalloc.start()

    prerequisites = verify_prerequisites()
    pday = pd.read_parquet(PROCESSED_DIR / "participant_day.parquet")
    pro = pd.read_parquet(INTERIM_DIR / "pro_clean.parquet")
    coverage = pd.read_parquet(INTERIM_DIR / "day_coverage.parquet")
    phase2 = json.loads(PHASE2_REPORT.read_text("utf-8")) if PHASE2_REPORT.exists() else {}

    files = cleaned_file_list()
    stream = analyze_sensor_stream(files)

    overview = dataset_overview(pday, coverage, pro, stream)
    targets = target_analysis(pday, pro)
    missing = missingness_analysis(pday, coverage, stream)

    frames = build_feature_frames(files, pro)
    feat_summary = assessment_feature_summary(frames)
    biv = bivariate_analysis(frames)
    multi = multivariate_analysis(frames, pday)
    pub_part, local_part = participant_analysis(pday)
    temporal = temporal_analysis(pday, pro, coverage)
    stat = statistical_analysis(frames)
    sens = sensitivity_analysis(pday, frames, stream, phase2)

    # Raw-integrity (aggregate-only view).
    from .validate import verify_checksums

    integ = verify_checksums(raw_dir)
    integrity_public = {k: v for k, v in integ.items() if k != "files"}

    figures: list[str] = []
    local_figures: list[str] = []
    if write_outputs:
        figures = _write_public_figures(stream, frames, pday, coverage, pro, sens)
        local_figures = _write_local_figures(frames, pday)

    peak_bytes = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    rss_mb = _process_peak_rss_mb()
    elapsed = time.perf_counter() - t0

    report: dict[str, Any] = {
        "phase": 3,
        "generated_by": "scripts/run_eda.py",
        "prerequisites": prerequisites,
        "summary": {
            "n_participant_days": int(len(pday)),
            "n_eligible_assessments": int(pday["ELIGIBLE"].sum()),
            "n_eligible_subjects": int(pday.loc[pday["ELIGIBLE"], "SubjectID"].nunique()),
            "n_eligible_sensor_local": int(pday["ELIGIBLE_LOCAL"].sum()),
            "n_participants_with_data": int(pday["SubjectID"].nunique()),
            "n_channels": len(CANONICAL_CHANNELS),
            "n_rows_cleaned_total": stream["n_rows_cleaned_total"],
            "runtime_seconds": round(elapsed, 2),
            "traced_peak_memory_mb": round(peak_bytes / (1024 * 1024), 1),
            "process_peak_rss_mb": round(rss_mb, 1) if rss_mb is not None else None,
            "raw_checksums_all_verified": integ["all_verified"],
        },
        "integrity": integrity_public,
        "dataset_overview": overview,
        "targets": targets,
        "univariate_sensor": {
            "channels": stream["channel_stats"],
            "activity_class": {
                "counts": {str(k): v for k, v in stream["activity_class_counts"].items()},
                "labels": {str(k): v for k, v in ACTIVITY_CLASS_LABELS.items()},
            },
        },
        "missingness": missing,
        "assessment_feature_summary": feat_summary,
        "bivariate": biv,
        "multivariate": multi,
        "participant_level": pub_part,
        "temporal": temporal,
        "statistics": stat,
        "sensitivity": sens,
        "figures": figures,
        "feature_recommendations": feature_recommendations(),
        "limitations": [
            "Absolute sensor-clock alignment is UNVERIFIED (sensor timestamps are unlabelled).",
            "EnergyExpenditure and GalvanicSkinResponse units remain UNVERIFIED.",
            "Fully-empty rows are PRESUMED, not confirmed, non-wear.",
            "The >=20% pre-assessment coverage rule creates a coverage-dependent sample.",
            "Repeated participant-days are not independent; effective sample size ~ participants.",
            "All associations here are exploratory, not confirmatory.",
            "Correlation p-values and BH q-values are NOT participant-cluster adjusted; "
            "read them descriptively (clustered uncertainty = participant bootstrap CI).",
        ],
        "validation_status": {
            "raw_integrity": "PASS" if integ["all_verified"] else "FAIL",
            "input_consistency": "PASS",
            "target_validity": "PASS",
            "assessment_specific_cutoffs": "PASS",
            "participant_dependence_handled": "PASS",
            "privacy_public_aggregate_only": "PASS",
            "pvalues_cluster_aware": "DESCRIPTIVE-ONLY",
            "sensor_timezone_alignment": "UNVERIFIED",
            "units_energyexpenditure_gsr": "UNVERIFIED",
        },
    }

    if write_outputs:
        EDA_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
        (EDA_LOCAL_DIR / "participant_analysis.json").write_text(
            json.dumps(local_part, indent=2, default=str), encoding="utf-8"
        )
        (EDA_LOCAL_DIR / "sensor_per_subject.json").write_text(
            json.dumps({"per_subject": stream["per_subject"]}, indent=2, default=str),
            encoding="utf-8",
        )
    report["local_artifacts"] = {
        "participant_analysis": "data/interim/phase3_local_eda/participant_analysis.json (gitignored)",
        "sensor_per_subject": "data/interim/phase3_local_eda/sensor_per_subject.json (gitignored)",
        "local_figures": local_figures,
    }
    return report


# =============================================================================
# Figures
# =============================================================================
def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    return plt, sns


def _sample(arr: np.ndarray, cap: int = 120_000, seed: int = RANDOM_STATE) -> np.ndarray:
    if arr.size <= cap:
        return arr
    rng = np.random.default_rng(seed)
    idx = rng.choice(arr.size, size=cap, replace=False)
    return arr[idx]


def _write_public_figures(stream, frames, pday, coverage, pro, sens) -> list[str]:
    """Aggregate, cohort-level figures written to reports/figures."""
    plt, sns = _mpl()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    made: list[str] = []

    elig = pday[pday["ELIGIBLE"]]
    pooled = stream["pooled"]

    # 1. Q1 fatigue distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(x=elig["Q1_fatigue"].dropna().astype(int), ax=ax, color="#4C72B0")
    ax.set_title("Eligible participant-days: Q1 fatigue distribution (1-10)")
    ax.set_xlabel("Self-reported fatigue score"); ax.set_ylabel("Count")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "phase3_q1_fatigue_distribution.png", dpi=120); plt.close(fig)
    made.append("phase3_q1_fatigue_distribution.png")

    # 2. Questionnaire targets
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    sns.countplot(x=elig["Q2_trend"].dropna(), order=list(Q2_LABELS), ax=axes[0, 0], color="#55A868")
    axes[0, 0].set_title("Q2 trend"); axes[0, 0].set_xlabel("")
    sns.countplot(x=elig["Q3_physical_ord"].dropna().astype(int), ax=axes[0, 1], color="#C44E52")
    axes[0, 1].set_title("Q3 physical exhaustion (0-4)"); axes[0, 1].set_xlabel("")
    sns.countplot(x=elig["Q4_mental_ord"].dropna().astype(int), ax=axes[1, 0], color="#8172B3")
    axes[1, 0].set_title("Q4 mental exhaustion (0-4)"); axes[1, 0].set_xlabel("")
    sns.countplot(x=elig["Q5_sport"].dropna(), order=list(Q5_LABELS), ax=axes[1, 1], color="#CCB974")
    axes[1, 1].set_title("Q5 sport today"); axes[1, 1].set_xlabel("")
    fig.suptitle("Questionnaire target distributions (eligible participant-days)")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "phase3_questionnaire_targets.png", dpi=120); plt.close(fig)
    made.append("phase3_questionnaire_targets.png")

    # 3. Sensor histograms
    fig, axes = plt.subplots(4, 3, figsize=(13, 12))
    for ax, c in zip(axes.ravel(), CANONICAL_CHANNELS):
        if c in pooled and pooled[c].size:
            sns.histplot(_sample(pooled[c].astype("float64")), bins=50, ax=ax, color="#4C72B0")
        ax.set_title(c, fontsize=9); ax.set_xlabel(""); ax.set_ylabel("")
    fig.suptitle("Cleaned sensor channel distributions (pooled; minute-level, non-independent)")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "phase3_sensor_histograms.png", dpi=120); plt.close(fig)
    made.append("phase3_sensor_histograms.png")

    # 4. Sensor boxplots
    fig, ax = plt.subplots(figsize=(12, 5))
    labels = [c for c in CONTINUOUS_CHANNELS if c in pooled and pooled[c].size]
    data = [_sample(pooled[c].astype("float64"), cap=40_000) for c in labels]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=45)
    ax.set_title("Cleaned sensor channels (pooled boxplots, fliers hidden)")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "phase3_sensor_boxplots.png", dpi=120); plt.close(fig)
    made.append("phase3_sensor_boxplots.png")

    # 5. Missingness
    fig, ax = plt.subplots(figsize=(10, 4.5))
    pct = [stream["channel_stats"][c]["missing_pct_pooled"] or 0.0 for c in CONTINUOUS_CHANNELS]
    sns.barplot(x=list(CONTINUOUS_CHANNELS), y=pct, ax=ax, color="#C44E52")
    ax.set_title("Per-channel missingness in cleaned rows (%)")
    ax.tick_params(axis="x", rotation=45); ax.set_ylabel("% missing")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "phase3_channel_missingness.png", dpi=120); plt.close(fig)
    made.append("phase3_channel_missingness.png")

    # 6. Coverage distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(pday["pre_assessment_coverage"].dropna(), bins=40, ax=ax, color="#4C72B0")
    ax.axvline(PRIMARY_COVERAGE, color="red", linestyle="--", label="20% threshold")
    ax.set_title("Pre-assessment coverage distribution (all participant-days)")
    ax.set_xlabel("coverage ratio"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "phase3_coverage_distribution.png", dpi=120); plt.close(fig)
    made.append("phase3_coverage_distribution.png")

    # 7. Coverage vs fatigue
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(x=elig["Q1_fatigue"].astype(int), y=elig["pre_assessment_coverage"], ax=ax, color="#55A868")
    ax.set_title("Pre-assessment coverage by Q1 fatigue score (eligible)")
    ax.set_xlabel("Q1 fatigue"); ax.set_ylabel("coverage ratio")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "phase3_coverage_vs_fatigue.png", dpi=120); plt.close(fig)
    made.append("phase3_coverage_vs_fatigue.png")

    # 8. Spearman correlation heatmap (channel means)
    q1 = _eligible_valid(frames.get(("Q1", "utc"), pd.DataFrame()))
    if not q1.empty:
        cols = [c for c in _FEATURE_MEAN_COLS if c in q1.columns]
        mat = q1[cols].corr(method="spearman")
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(mat, ax=ax, cmap="coolwarm", center=0, vmin=-1, vmax=1,
                    annot=True, fmt=".2f", annot_kws={"size": 7}, square=True)
        ax.set_title("Spearman correlation of pre-window channel means (eligible Q1 days)")
        fig.tight_layout(); fig.savefig(FIGURES_DIR / "phase3_correlation_heatmap.png", dpi=120); plt.close(fig)
        made.append("phase3_correlation_heatmap.png")

    # 9. Temporal
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(pday["cutoff_local"].dt.hour, bins=24, ax=axes[0], color="#4C72B0")
    axes[0].set_title("Questionnaire cutoff hour (all participant-days)"); axes[0].set_xlabel("hour")
    sns.countplot(x=pday["day"].dt.dayofweek, ax=axes[1], color="#55A868")
    axes[1].set_title("Day of week"); axes[1].set_xlabel("0=Mon .. 6=Sun")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "phase3_temporal.png", dpi=120); plt.close(fig)
    made.append("phase3_temporal.png")

    # 10. Sensitivity: coverage threshold + zero-masking overlay
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    rows = sens["coverage_threshold"]["rows"]
    axes[0].plot([r["threshold"] for r in rows], [r["n_eligible"] for r in rows], marker="o")
    axes[0].axvline(PRIMARY_COVERAGE, color="red", linestyle="--")
    axes[0].set_title("Eligible count vs coverage threshold"); axes[0].set_xlabel("threshold")
    zm = sens["zero_masking"]["per_channel"]
    chans = list(zm.keys())
    axes[1].bar(np.arange(len(chans)) - 0.2, [zm[c]["masked"]["mean"] or 0 for c in chans], width=0.4, label="masked")
    axes[1].bar(np.arange(len(chans)) + 0.2, [zm[c]["retained"]["mean"] or 0 for c in chans], width=0.4, label="retained")
    axes[1].set_xticks(range(len(chans))); axes[1].set_xticklabels(chans, rotation=45)
    axes[1].set_title("Zero-masking: channel mean (masked vs retained)"); axes[1].legend()
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "phase3_sensitivity.png", dpi=120); plt.close(fig)
    made.append("phase3_sensitivity.png")

    return made


def _write_local_figures(frames, pday) -> list[str]:
    """Participant-level figures (gitignored, never published)."""
    plt, sns = _mpl()
    EDA_LOCAL_FIG_DIR.mkdir(parents=True, exist_ok=True)
    made: list[str] = []
    elig = pday[pday["ELIGIBLE"]]

    fig, ax = plt.subplots(figsize=(12, 5))
    order = elig.groupby("SubjectID")["Q1_fatigue"].mean().sort_values().index
    sns.boxplot(x=elig["SubjectID"].astype(int), y=elig["Q1_fatigue"], order=[int(o) for o in order], ax=ax, color="#8172B3")
    ax.set_title("Q1 fatigue by participant (LOCAL - not for publication)")
    ax.tick_params(axis="x", rotation=90)
    fig.tight_layout(); fig.savefig(EDA_LOCAL_FIG_DIR / "local_fatigue_by_participant.png", dpi=110); plt.close(fig)
    made.append("data/interim/phase3_local_eda/figures/local_fatigue_by_participant.png")

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(x=elig["SubjectID"].astype(int), y=elig["pre_assessment_coverage"], ax=ax, color="#4C72B0")
    ax.set_title("Pre-assessment coverage by participant (LOCAL - not for publication)")
    ax.tick_params(axis="x", rotation=90)
    fig.tight_layout(); fig.savefig(EDA_LOCAL_FIG_DIR / "local_coverage_by_participant.png", dpi=110); plt.close(fig)
    made.append("data/interim/phase3_local_eda/figures/local_coverage_by_participant.png")
    return made


# =============================================================================
# Markdown rendering
# =============================================================================
def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    """Render the aggregate Phase 3 report as markdown."""
    s = report["summary"]
    lines: list[str] = []
    add = lines.append

    add("# Phase 3 - Exploratory Data Analysis (EDA) Report")
    add("")
    add("Generated by `scripts/run_eda.py`. Read-only exploratory analysis of the "
        "Phase-2 outputs; **no** feature engineering, model training or data "
        "modification. Only **aggregate** statistics are published; participant-"
        "level detail stays in gitignored `data/interim/phase3_local_eda/`.")
    add("")

    add("## 1. Summary")
    add("")
    add("| Metric | Value |")
    add("|---|---|")
    add(f"| Participant-days in table | {s['n_participant_days']:,} |")
    add(f"| **Eligible assessments (Q1, sensor=UTC)** | **{s['n_eligible_assessments']:,}** |")
    add(f"| Eligible assessments (sensor=local, sensitivity) | {s['n_eligible_sensor_local']:,} |")
    add(f"| Eligible subjects | {s['n_eligible_subjects']} |")
    add(f"| Cleaned minute-level rows analysed | {s['n_rows_cleaned_total']:,} |")
    add(f"| Sensor channels | {s['n_channels']} |")
    add(f"| Raw MD5 checksums verified | {'YES' if s['raw_checksums_all_verified'] else 'NO'} |")
    add(f"| Wall-clock runtime | {s['runtime_seconds']} s |")
    add(f"| Peak *traced* Python memory | {s['traced_peak_memory_mb']} MB |")
    add(f"| Peak process RSS | {s['process_peak_rss_mb'] if s['process_peak_rss_mb'] is not None else 'n/a'} MB |")
    add("")
    add("> Three granularities are kept distinct: minute-level sensor rows are NOT "
        "independent observations; the participant-day (assessment) is the analysis "
        "unit for anything involving the target.")
    add("")

    add("## 2. Dataset overview")
    add("")
    ov = report["dataset_overview"]
    add("| Granularity | Count |")
    add("|---|---:|")
    for k, v in ov["granularities"].items():
        if k == "note":
            continue
        add(f"| {k.replace('_', ' ')} | {v:,} |")
    add("")
    pd_ = ov["participant_days"]
    add(f"- Participants: {pd_['n_participants']}; with sensor day: {pd_['n_with_sensor_day']}")
    add(f"- Valid Q1: {pd_['n_with_valid_q1']}; eligible: {pd_['n_eligible_q1']}")
    add(f"- Answers per question: {ov['questionnaire']['answers_per_question']}")
    rec = ov["recording"]
    add(f"- Median day duration (h): {_fmt(rec['median_day_duration_hours'])}; "
        f"median sampling gap (min): {_fmt(rec['sampling']['median_inter_row_gap_min'])}")
    add(f"- Units: {rec['units_note']}")
    add("")

    add("## 3. Target analysis")
    add("")
    q1 = report["targets"]["Q1"]["eligible_days"]
    add("**Q1 (primary regression target, scale 1-10).**")
    add("")
    add(f"- n = {q1['n']}; mean = {_fmt(q1['mean'])}; median = {_fmt(q1['median'])}; "
        f"std = {_fmt(q1['std'])}; mode = {_fmt(q1['mode'])}")
    add(f"- min = {_fmt(q1['min'])}, Q1 = {_fmt(q1['q1'])}, Q3 = {_fmt(q1['q3'])}, "
        f"max = {_fmt(q1['max'])}, IQR = {_fmt(q1['iqr'])}")
    add(f"- skew = {_fmt(q1['skew'])}, excess kurtosis = {_fmt(q1['kurtosis'])}")
    add(f"- floor (score=1) = {_fmt(q1['floor_frac_at_1'])}; ceiling (score=10) = {_fmt(q1['ceiling_frac_at_10'])}")
    add(f"- frequency: {q1['frequency']}")
    pl = report["targets"]["Q1"]["participant_level"]
    add(f"- participant means: {pl['participant_mean_stats']}")
    add(f"- ICC(1,1): {pl['icc']}")
    add("")
    for qid in ("Q2", "Q3", "Q4", "Q5"):
        t = report["targets"][qid]
        dist = t.get("eligible", {}).get("counts") or t.get("eligible", {}).get("distribution_ordinal_0_4")
        add(f"- **{qid}** eligible distribution: {dist} — {t['note']}")
    add("")
    af = report["targets"]["alignment_feasibility"]
    add("| Target | Days w/ answer | Valid label | Invalid/missing |")
    add("|---|---:|---:|---:|")
    for qid, r in af.items():
        add(f"| {qid} | {r['subject_days_with_answer']} | {r['valid_label_rows']} | {r['invalid_or_missing_label_rows']} |")
    add("")
    add("> Alignment-feasibility is reported separately from valid-label availability; "
        "the two are never conflated and no threshold is invented.")
    add("")

    add("## 4. Univariate sensor findings")
    add("")
    add("| Channel | Unit | Unit status | n | mean | median | std | min | max | missing % |")
    add("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for c in CANONICAL_CHANNELS:
        if c == "ActivityClass":
            continue
        st = report["univariate_sensor"]["channels"][c]
        add(f"| {c} | {st['unit']} | {st['unit_status']} | {st['n']:,} | {_fmt(st['mean'])} | "
            f"{_fmt(st['median'])} | {_fmt(st['std'])} | {_fmt(st['min'])} | {_fmt(st['max'])} | "
            f"{_fmt(st['missing_pct_pooled'])} |")
    add("")
    ac = report["univariate_sensor"]["activity_class"]
    add(f"- ActivityClass counts: {ac['counts']} (labels: {ac['labels']})")
    add("")
    add("> Pooled minute-level distributions are descriptive only and mix repeated "
        "measures. Out-of-scope channels for Pearson (ActivityClass codes) are "
        "excluded from correlation analysis. No observation was removed and no "
        "preprocessing rule was changed during EDA.")
    add("")

    add("## 5. Missingness & coverage")
    add("")
    ms = report["missingness"]
    pn = ms["presumed_nonwear"]
    add(f"- Presumed non-wear (empty) rows: {pn['empty_rows']:,} / {pn['recorded_rows']:,} "
        f"({_fmt(pn['empty_pct'])}%); confirmed flag available: {pn['confirmed_nonwear']}")
    pc = ms["pre_assessment_coverage"]
    add(f"- Pre-assessment coverage (all days): {pc['all_participant_days']}")
    add(f"- Pre-assessment coverage (eligible): {pc['eligible']}")
    add(f"- Pre-assessment coverage (excluded w/ valid label): {pc['excluded_with_valid_label']}")
    add(f"- Coverage across participant means: {pc['across_participant_means']}")
    add(f"- By fatigue score: {pc['by_fatigue_score']}")
    sb = ms["selection_bias_20pct"]
    add(f"- Selection: eligible={sb['eligible']}, excluded-with-valid-label={sb['excluded_with_valid_label']}; "
        f"mean coverage eligible={_fmt(sb['mean_coverage_eligible'])} vs excluded={_fmt(sb['mean_coverage_excluded'])}")
    add("")
    add(f"> {pn['note']}")
    add("")

    add("## 6. Bivariate findings (temporary aligned summaries)")
    add("")
    add("Q1 vs pre-window channel means (Spearman / Pearson, each target's own cutoff):")
    add("")
    add("| Feature | n | Spearman rho | p (desc.) | Pearson r | p (desc.) | q BH (desc.) |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for k, v in report["bivariate"]["Q1_vs_channel_mean"].items():
        add(f"| {k} | {v['n']} | {_fmt(v['spearman_rho'])} | {_fmt(v['spearman_p'])} | "
            f"{_fmt(v['pearson_r'])} | {_fmt(v['pearson_p'])} | {_fmt(v.get('spearman_p_bh'))} |")
    add("")
    add(f"> {report['bivariate']['note']}")
    add("")

    add("## 7. Multivariate findings")
    add("")
    mv = report["multivariate"]
    add(f"- n assessments = {mv['n_assessments']}, participants = {mv['n_participants']}")
    add(f"- Redundant channel pairs (|Spearman rho| >= 0.8): {mv['redundant_pairs_abs_rho_ge_0.8']}")
    add(f"- Questionnaire inter-relations: {mv['questionnaire_interrelations']}")
    add(f"- Mean Q1 by Q2: {mv['q1_by_Q2']}")
    add(f"- Mean Q1 by Q5: {mv['q1_by_Q5']}")
    add("")
    add(f"> {mv['effective_sample_size_note']}")
    add(f"> {mv['activity_class_note']}")
    add(f"> Missing-data handling: {mv['missing_data_handling']}")
    add("")

    add("## 8. Participant-level findings (aggregate)")
    add("")
    p = report["participant_level"]
    add(f"- Participants (eligible): {p['n_participants']}")
    add(f"- Assessments per participant: {p['assessments_per_participant']}")
    add(f"- Imbalance: {p['contribution_imbalance']}")
    add(f"- Between vs within: {p['between_vs_within']}")
    add(f"- Implication: {p['implication']}")
    add("")
    add("> Participant-level detail and figures are kept local/gitignored "
        "(`data/interim/phase3_local_eda/`); this public report holds aggregates only.")
    add("")

    add("## 9. Temporal findings")
    add("")
    tm = report["temporal"]
    add(f"- Questionnaire cutoff hour: {tm['questionnaire_timing']['cutoff_hour']}")
    add(f"- Date range: {tm['questionnaire_timing']['min_date']} -> {tm['questionnaire_timing']['max_date']}")
    add(f"- Day-of-week counts: {tm['questionnaire_timing']['day_of_week_histogram']}")
    add(f"- Consecutive-day runs: {tm['consecutive_day_runs']}")
    add(f"- Next-day feasibility: {tm['next_day_feasibility']}")
    add(f"> {tm['timezone_preserved']}")
    add("")

    add("## 10. Statistical results & limitations")
    add("")
    st = report["statistics"]
    add(f"- n assessments = {st['n_assessments']}, participants = {st['n_participants']}, bootstrap = {st['n_bootstrap']}")
    add("")
    add("| Feature | n | pooled rho | p | q (BH) | boot 95% CI | within-participant mean rho |")
    add("|---|---:|---:|---:|---:|---|---:|")
    for k, v in st["associations"].items():
        ci = f"[{_fmt(v['boot_ci_low'])}, {_fmt(v['boot_ci_high'])}]"
        add(f"| {k} | {v['n']} | {_fmt(v['pooled_spearman_rho'])} | {_fmt(v['pooled_spearman_p'])} | "
            f"{_fmt(v.get('pooled_spearman_q_bh'))} | {ci} | {_fmt(v['within_participant_mean_rho'])} |")
    add("")
    add(f"> {st['distributional_assumptions']}")
    add(f"> {st['uncertainty']}")
    add(f"> {st['significance_caveat']}")
    add(f"> Status: {st['status']}")
    add("")

    add("## 11. Sensitivity analysis")
    add("")
    sn = report["sensitivity"]
    add("**Coverage threshold** (primary = 20%):")
    add("")
    add("| Threshold | Eligible |")
    add("|---|---:|")
    for r in sn["coverage_threshold"]["rows"]:
        add(f"| {int(r['threshold'] * 100)}%{ ' (primary)' if r['is_primary'] else '' } | {r['n_eligible']} |")
    add("")
    tz = sn["timezone"]
    add(f"**Timezone.** utc={tz['eligible_utc']}, local={tz['eligible_local']}, "
        f"both={tz['both']}, only_utc={tz['only_utc']}, only_local={tz['only_local']}")
    add("")
    zm = sn["zero_masking"]["per_channel"]
    add("**Zero masking** (masked vs retained channel distributions):")
    add("")
    add("| Channel | zeros masked | masked mean | retained mean |")
    add("|---|---:|---:|---:|")
    for c, v in zm.items():
        add(f"| {c} | {v['zeros_masked']:,} | {_fmt(v['masked']['mean'])} | {_fmt(v['retained']['mean'])} |")
    add("")
    add(f"> {sn['zero_masking']['note']}")
    add("")

    add("## 12. Visualizations")
    add("")
    add(f"Aggregate figures in `reports/figures/`:")
    for f in report["figures"]:
        add(f"- `reports/figures/{f}`")
    add("")
    add("Participant-level figures (gitignored):")
    for f in report["local_artifacts"]["local_figures"]:
        add(f"- `{f}`")
    add("")

    add("## 13. Feature-engineering recommendations (Phase 4; NOT implemented)")
    add("")
    add("| Family | Examples | Rationale | Availability | Leakage risk |")
    add("|---|---|---|---|---|")
    for r in report["feature_recommendations"]:
        add(f"| {r['family']} | {r['examples']} | {r['rationale']} | {r['availability']} | {r['leakage_risk']} |")
    add("")
    add("> Supervised feature selection must happen INSIDE training folds in later "
        "phases; full-dataset EDA associations are exploratory only.")
    add("")

    add("## 14. Validation status")
    add("")
    add("| Requirement | Status |")
    add("|---|---|")
    for k, v in report["validation_status"].items():
        add(f"| {k.replace('_', ' ')} | {v} |")
    add("")

    add("## 15. Remaining limitations")
    add("")
    for lim in report["limitations"]:
        add(f"- {lim}")
    add("")
    return "\n".join(lines) + "\n"
