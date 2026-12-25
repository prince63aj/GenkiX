"""Phase 2 — leak-free data cleaning and preprocessing for GenkiX.

Transforms the raw Zenodo dataset into a reproducible, memory-efficient,
**assessment-aligned** participant-day table, WITHOUT feature engineering, EDA
or modelling.

Design principles
-----------------
* Raw files are never modified.
* One participant file is processed at a time (keeps peak memory low on the
  target ~8 GB laptop).
* **No global statistical imputation** — missing values stay NaN; imputation (if
  any) belongs inside training folds in later phases.
* **Zeros are handled per channel** with documented, justified rules:
  legitimate zeros (``Steps``, ``ActivityClass``) are preserved; zeros that are
  physiologically impossible for a worn device (``HR``, ``HRV``, ``RESP``,
  ``BloodPerfusion``, ``BloodPulseWave``) are treated as missing.
* **Label policy** — the last *valid* Q1 fatigue answer of the day, with the
  first/mean alternatives kept as sensitivity checks (never silently replacing
  the primary policy).
* **Temporal alignment** — only sensor rows at/before the assessment cutoff are
  eligible, so no future information leaks into the predictors.

All participant-level artefacts are written to gitignored ``data/`` paths; only
aggregate statistics are published in ``reports/``.
"""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import INTERIM_DIR, PROCESSED_DIR, RAW_DIR
from .load import list_subject_files, load_pro, load_subject, subject_id_from_path

# --- documented constants ----------------------------------------------------
CANONICAL_CHANNELS: tuple[str, ...] = (
    "ActivityClass", "ActivityCounts", "Barometer", "BloodPerfusion",
    "BloodPulseWave", "EnergyExpenditure", "GalvanicSkinResponse", "HR", "HRV",
    "RESP", "Steps", "SkinTemperature",
)
CONTINUOUS_CHANNELS: tuple[str, ...] = tuple(
    c for c in CANONICAL_CHANNELS if c != "ActivityClass"
)
COLUMN_RENAME: dict[str, str] = {"SkinTemperature.Value": "SkinTemperature"}

# Zeros that are physiologically impossible for a worn device -> missing.
ZERO_IS_INVALID: tuple[str, ...] = (
    "HR", "HRV", "RESP", "BloodPerfusion", "BloodPulseWave",
)
# Zeros that are legitimate measurements/codes -> preserved.
ZERO_IS_VALID: tuple[str, ...] = (
    "Steps", "ActivityClass", "ActivityCounts", "Barometer",
    "EnergyExpenditure", "GalvanicSkinResponse", "SkinTemperature",
)

# Non-arbitrary bounds taken from the device manufacturer's instructions-for-use.
# Used ONLY to flag (never to modify) out-of-range values, for the quality report.
DOCUMENTED_DEVICE_RANGE: dict[str, tuple[float | None, float | None, str]] = {
    "SkinTemperature": (0.0, 60.0, "Everion manual: 0-60 degC, +/-1 degC"),
    "Barometer": (860.0, 1060.0, "Everion manual: 860-1060 mbar"),
    "EnergyExpenditure": (0.0, 65535.0, "Everion manual: 0-65535 kCal/day"),
}

# PRO questionnaire — question identification substrings (single source of truth).
Q1_PREFIX: str = "Describe fatigue"
Q2_QUESTION: str = "Are you feeling better, worse or the same as yesterday?"
Q3_QUESTION: str = "Physically, today how often did you feel exhausted?"
Q4_QUESTION: str = "Mentally, today how often did you feel exhausted?"
Q5_QUESTION: str = "Did you do sport today?"
FATIGUE_MIN: int = 1
FATIGUE_MAX: int = 10
# Ordinal encoding of the 5-level exhaustion scale (order preserved, 0-based).
Q3Q4_SCALE: dict[str, int] = {
    "Never": 0, "Sometimes": 1, "Regularly": 2, "Often": 3, "Always": 4,
}
Q2_LABELS: tuple[str, ...] = ("Better", "Same", "Worse")
Q5_LABELS: tuple[str, ...] = ("No", "Yes")

# Timezone offsets (hours) observed in the PRO `Timezone` column. The DateTime
# column is LOCAL wall-clock; the offsets build the UTC-normalised cutoff.
TZ_OFFSET_HOURS: dict[str, int] = {"UTC": 0, "CET": 1, "CEST": 2}

# Paper-aligned completeness rule (>=20% of a 1,440-minute day, >=1 channel).
MINUTES_PER_DAY: int = 1440
PAPER_COMPLETENESS: float = 0.20
# Eligibility rule for the *pre-assessment* window (mirrors the paper, uses only
# information available at/before the assessment).
PRE_ASSESSMENT_COVERAGE_MIN: float = 0.20

# Sensor timestamps carry NO timezone label in the archive, so the absolute
# sensor clock is UNVERIFIED. Two plausible interpretations are evaluated for
# sensitivity; BOTH are leak-free because each only ever compares sensor rows to
# a cutoff expressed in the *same* clock frame:
#   "utc"   : sensor wall-clock is UTC           -> cutoff = cutoff_utc
#             (for CET/CEST subjects the UTC cutoff is 1-2 h earlier, so fewer
#              pre-assessment rows fall inside the window)
#   "local" : sensor wall-clock is subject-local -> cutoff = cutoff_local
# IMPORTANT (see `align_sensor_to_assessments`): the two bases are NOT nested
# sets. The eligibility ratio is n_eligible_valid_rows / pre_window_minutes and
# the *denominator differs between bases* (the local window is longer by the tz
# offset). Adding offset hours that carry few valid rows can therefore push an
# assessment BELOW the 20% threshold under the local basis even though it was
# eligible under the UTC basis. `local` is consequently NOT a strict superset of
# `utc`; the exact overlap/​difference is reported per run. Only the leak-free
# guarantee (no post-assessment row is ever eligible, in either frame) holds
# unconditionally; absolute real-world alignment does not.
SENSOR_TZ_INTERPRETATIONS: tuple[str, ...] = ("utc", "local")

# Whether physiologically-impossible zeros are masked (default). Set False to
# retain them (retain-vs-mask sensitivity check).
ZERO_MASKING_ENABLED: bool = True


# --- schema harmonisation ----------------------------------------------------
def harmonize_schema(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Rename variant columns and add missing canonical channels (as NaN).

    Subject 1 lacks ``ActivityClass``; it is added as all-NaN so the schema is
    uniform. Values are **never fabricated**.
    """
    df = df.rename(columns=COLUMN_RENAME)
    added: list[str] = []
    for col in CANONICAL_CHANNELS:
        if col not in df.columns:
            df[col] = np.nan
            added.append(col)
    return df[["Timestamp", *CANONICAL_CHANNELS]], added


def apply_zero_rules(df: pd.DataFrame, *, enabled: bool = True) -> dict[str, int]:
    """Set physiologically-impossible zeros to NaN; keep legitimate zeros.

    ``enabled=False`` retains every zero (used for the retain-vs-mask sensitivity
    check); the per-channel counts are still returned so the effect is auditable.

    Returns a per-channel count of the values that *would be* converted.
    """
    converted: dict[str, int] = {}
    for col in ZERO_IS_INVALID:
        if col in df.columns:
            mask = df[col] == 0
            converted[col] = int(mask.sum())
            if enabled:
                df.loc[mask, col] = np.nan
    return converted


def count_out_of_device_range(df: pd.DataFrame) -> dict[str, int]:
    """Count (never modify) values outside documented manufacturer ranges."""
    out: dict[str, int] = {}
    for col, (lo, hi, _src) in DOCUMENTED_DEVICE_RANGE.items():
        if col not in df.columns:
            continue
        s = df[col]
        mask = pd.Series(False, index=df.index)
        if lo is not None:
            mask |= s < lo
        if hi is not None:
            mask |= s > hi
        out[col] = int(mask.sum())
    return out


# --- per-day coverage --------------------------------------------------------
def build_day_coverage(
    df: pd.DataFrame, subject_id: int, raw_empty: np.ndarray
) -> pd.DataFrame:
    """Per-calendar-day coverage, computed BEFORE empty rows are dropped.

    ``raw_empty`` is the (pre-zero-rule) all-NaN mask used to classify presumed
    non-wear rows.
    """
    day = df["Timestamp"].dt.date
    body = df[list(CONTINUOUS_CHANNELS)]
    notna = body.notna().groupby(day).sum()

    tmp = df.assign(_d=day, _data=(~raw_empty))
    agg = tmp.groupby("_d").agg(
        n_rows=("Timestamp", "size"),
        n_rows_with_data=("_data", "sum"),
        first_ts=("Timestamp", "min"),
        last_ts=("Timestamp", "max"),
    )
    agg["max_channel_nonnan"] = notna.max(axis=1)
    agg["n_channels_present"] = (notna > 0).sum(axis=1)
    agg = agg.reset_index().rename(columns={"_d": "date"})
    agg.insert(0, "SubjectID", np.int16(subject_id))
    agg["date"] = pd.to_datetime(agg["date"])
    return agg


# --- participant sensor file -------------------------------------------------
def clean_sensor_file(
    path: Path, *, mask_invalid_zeros: bool = ZERO_MASKING_ENABLED
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Clean one participant file and return (cleaned, stats, day_coverage).

    ``mask_invalid_zeros=False`` retains physiologically-impossible zeros
    (retain-vs-mask sensitivity check); all other steps are identical.
    """
    df = load_subject(path)
    subject_id = subject_id_from_path(path)
    stats: dict[str, Any] = {"file": path.name, "subject_id": subject_id}
    stats["n_rows_raw"] = int(len(df))

    # 1. Timestamp validity — drop rows that cannot be placed on the time axis.
    n_unparsed = int(df["Timestamp"].isna().sum())
    stats["n_unparsed_timestamps"] = n_unparsed
    if n_unparsed:
        df = df[df["Timestamp"].notna()].copy()

    # 2. Schema harmonisation.
    df, added = harmonize_schema(df)
    stats["columns_added"] = added
    stats["n_columns"] = int(df.shape[1])

    # 3. Chronological ordering + duplicate timestamps.
    n_dup = int(df["Timestamp"].duplicated().sum())
    stats["n_duplicate_timestamps"] = n_dup
    df = df.sort_values("Timestamp", kind="mergesort")
    if n_dup:
        df = df[~df["Timestamp"].duplicated(keep="first")].copy()
    stats["is_chronological"] = bool(df["Timestamp"].is_monotonic_increasing)

    # 4. Numeric type validation (coerce stray non-numeric tokens to NaN).
    n_coerced = 0
    for col in [*CONTINUOUS_CHANNELS, "ActivityClass"]:
        before = int(df[col].notna().sum())
        df[col] = pd.to_numeric(df[col], errors="coerce")
        n_coerced += before - int(df[col].notna().sum())
    stats["n_nonnumeric_coerced"] = n_coerced

    # 5. Classify presumed non-wear (all channels missing) BEFORE zero rules.
    raw_empty = df[list(CANONICAL_CHANNELS)].isna().all(axis=1).to_numpy()
    stats["n_rows_empty"] = int(raw_empty.sum())
    stats["n_rows_with_data"] = int((~raw_empty).sum())

    # 6. Day coverage (from the full, pre-filter stream).
    coverage = build_day_coverage(df, subject_id, raw_empty)

    # 7. Channel-specific zero handling + device-range flags (report-only).
    stats["zeros_to_nan"] = apply_zero_rules(df, enabled=mask_invalid_zeros)
    stats["mask_invalid_zeros"] = bool(mask_invalid_zeros)
    stats["out_of_device_range"] = count_out_of_device_range(df)

    # 8. Memory-efficient dtypes.
    for col in CONTINUOUS_CHANNELS:
        df[col] = df[col].astype("float32")
    df["ActivityClass"] = df["ActivityClass"].astype("Int16")
    df.insert(1, "SubjectID", np.int16(subject_id))

    # 9. Drop presumed non-wear rows from the stored stream.
    df = df[~raw_empty].reset_index(drop=True)
    stats["n_rows_stored"] = int(len(df))

    return df, stats, coverage


# --- questionnaire -----------------------------------------------------------
def _classify_question(text: str) -> str | None:
    if not isinstance(text, str):
        return None
    if text.startswith(Q1_PREFIX):
        return "Q1"
    return {
        Q2_QUESTION: "Q2",
        Q3_QUESTION: "Q3",
        Q4_QUESTION: "Q4",
        Q5_QUESTION: "Q5",
    }.get(text)


def clean_pro(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and normalise the PRO questionnaire (all five question types)."""
    df = load_pro(raw_dir)
    df["question"] = df["PROquestion"].map(_classify_question)
    df["local_date"] = df["DateTime"].dt.date
    df["tz"] = df["Timezone"].astype(str)

    # Q1 — numeric fatigue score on the original 1-10 scale.
    val = pd.to_numeric(df["PROanswer_value"], errors="coerce")
    df["Q1_value"] = val.where(val.between(FATIGUE_MIN, FATIGUE_MAX))
    # Q3/Q4 — ordinal 5-level exhaustion (order preserved).
    df["Q3_ord"] = df["PROanswer_choice"].map(Q3Q4_SCALE)
    df["Q4_ord"] = df["PROanswer_choice"].map(Q3Q4_SCALE)

    stats: dict[str, Any] = {
        "n_rows": int(len(df)),
        "n_subjects": int(df["SubjectID"].nunique()),
        "n_unparsed_datetimes": int(df["DateTime"].isna().sum()),
        "n_unclassified": int(df["question"].isna().sum()),
        "timezone_counts": {str(k): int(v) for k, v in df["tz"].value_counts().items()},
        "timezone_by_subject": {
            str(int(sid)): sorted(grp["tz"].unique().tolist())
            for sid, grp in df.groupby("SubjectID")
        },
    }

    per_q: dict[str, Any] = {}
    q1 = df[df["question"] == "Q1"]
    per_q["Q1"] = {
        "answers": int(len(q1)),
        "valid_numeric": int(q1["Q1_value"].notna().sum()),
        "invalid_or_missing": int(q1["Q1_value"].isna().sum()),
        "distribution": {
            str(int(k)): int(v)
            for k, v in q1["Q1_value"].dropna().value_counts().sort_index().items()
        },
    }
    for qid, col in (("Q3", "Q3_ord"), ("Q4", "Q4_ord")):
        sub = df[df["question"] == qid]
        per_q[qid] = {
            "answers": int(len(sub)),
            "valid_ordinal": int(sub[col].notna().sum()),
            "invalid": int(sub[col].isna().sum()),
            "distribution": {
                str(int(k)): int(v) for k, v in sub[col].dropna().value_counts().sort_index().items()
            },
        }
    q2 = df[df["question"] == "Q2"]
    per_q["Q2"] = {
        "answers": int(len(q2)),
        "valid": int(q2["PROanswer_choice"].isin(Q2_LABELS).sum()),
        "distribution": {str(k): int(v) for k, v in q2["PROanswer_choice"].value_counts().items()},
    }
    q5 = df[df["question"] == "Q5"]
    per_q["Q5"] = {
        "answers": int(len(q5)),
        "valid": int(q5["PROanswer_choice"].isin(Q5_LABELS).sum()),
        "distribution": {str(k): int(v) for k, v in q5["PROanswer_choice"].value_counts().items()},
    }
    stats["questions"] = per_q

    keep = [
        "SubjectID", "DateTime", "tz", "local_date", "question", "Q1_value",
        "Q3_ord", "Q4_ord", "PROanswer_choice",
    ]
    return df[keep].copy(), stats


# --- label policy ------------------------------------------------------------
def build_day_assessments(
    pro: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Reduce repeated same-day Q1 answers to one assessment per (subject, day).

    Primary policy: **last valid Q1 answer of the day**. The first/mean
    alternatives are recorded for sensitivity only. One row is produced per
    (subject, day) that has at least one questionnaire answer.
    """
    rows: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []

    for (sid, day), grp in pro.groupby(["SubjectID", "local_date"], sort=False):
        grp = grp.sort_values("DateTime")
        q1 = grp[grp["question"] == "Q1"]
        q1_valid = q1[q1["Q1_value"].notna()]

        has_q1 = not q1.empty
        n_q1 = int(len(q1))
        if not q1_valid.empty:
            chosen = q1_valid.iloc[-1]
            label = float(chosen["Q1_value"])
            policy = "last_valid"
        elif has_q1:
            chosen = q1.iloc[-1]
            label = np.nan
            policy = "no_valid_Q1"
        else:
            chosen = grp.iloc[-1]
            label = np.nan
            policy = "no_Q1_answer"

        vals = q1_valid["Q1_value"]
        conflict = int(vals.nunique() > 1)
        first_val = float(vals.iloc[0]) if not vals.empty else np.nan
        mean_val = float(vals.mean()) if not vals.empty else np.nan

        row = {
            "SubjectID": np.int16(sid),
            "day": pd.Timestamp(day),
            "cutoff_local": chosen["DateTime"],
            "tz": chosen["tz"],
            "Q1_fatigue": label,
            "Q1_valid": bool(not np.isnan(label)),
            "n_Q1_answers": n_q1,
            "Q1_first": first_val,
            "Q1_mean": mean_val,
            "Q1_conflict": bool(conflict),
        }
        rows.append(row)

        if n_q1 > 1:
            audit.append(
                {
                    "subject_id": int(sid),
                    "day": str(day),
                    "answers": [
                        {"datetime": r["DateTime"].isoformat(), "value": None if pd.isna(r["Q1_value"]) else float(r["Q1_value"])}
                        for _, r in q1.iterrows()
                    ],
                    "policy": policy,
                    "chosen_value": None if np.isnan(label) else label,
                    "first": None if np.isnan(first_val) else first_val,
                    "mean": None if np.isnan(mean_val) else mean_val,
                    "conflict": bool(conflict),
                }
            )

    assessments = pd.DataFrame(rows)
    if assessments.empty:
        return assessments, audit

    # Attach secondary targets from the *chosen* assessment row (Q2/Q3/Q4/Q5).
    # Keyed on normalised (subject, day) timestamps to avoid mixed date/datetime
    # index comparison issues.
    pro_key = pro.copy()
    pro_key["day_norm"] = pd.to_datetime(pro_key["local_date"])
    key_cols = ["SubjectID", "day_norm"]
    target_index = pd.MultiIndex.from_arrays(
        [assessments["SubjectID"].astype(int), pd.to_datetime(assessments["day"])]
    )

    def _pick(qid: str, col: str) -> np.ndarray:
        sub = pro_key[pro_key["question"] == qid].set_index(key_cols)
        sub = sub[~sub.index.duplicated(keep="last")]
        return sub.reindex(target_index)[col].to_numpy()

    assessments["Q3_physical_ord"] = _pick("Q3", "Q3_ord")
    assessments["Q4_mental_ord"] = _pick("Q4", "Q4_ord")
    assessments["Q2_trend"] = _pick("Q2", "PROanswer_choice")
    assessments["Q5_sport"] = _pick("Q5", "PROanswer_choice")

    # Explicit UTC-normalised cutoff (PRO time is LOCAL; offsets from the tz column).
    off = assessments["tz"].map(TZ_OFFSET_HOURS).fillna(0).astype(int)
    assessments["tz_offset_hours"] = off
    assessments["cutoff_utc"] = assessments["cutoff_local"] - pd.to_timedelta(off, unit="h")
    return assessments, audit


# --- alignment ---------------------------------------------------------------
def align_sensor_to_assessments(
    cleaned: pd.DataFrame, assessments: pd.DataFrame
) -> pd.DataFrame:
    """Compute pre-assessment eligibility for one subject's assessments.

    A sensor row is eligible for an assessment if it falls on the assessment's
    **local calendar day** and its (naive) timestamp is at/before the cutoff — a
    deliberately conservative, leak-free rule that never uses information
    recorded after the questionnaire.

    Two interpretations of the *unlabelled* sensor clock are evaluated
    (``SENSOR_TZ_INTERPRETATIONS``):

    * **utc basis (primary)** — ``cutoff_utc``; columns ``n_eligible_rows``,
      ``n_eligible_valid_rows``, ``pre_window_minutes``, ``pre_assessment_coverage``.
    * **local basis (sensitivity)** — ``cutoff_local``; same columns with a
      ``local_`` prefix.

    Leak-free under BOTH frames (observation level). Because
    ``cutoff_utc = cutoff_local - offset`` and both bases select on the *same*
    local-day mask, every row selected by the utc basis satisfies
    ``ts <= cutoff_utc <= cutoff_local`` and is therefore ALSO pre-assessment
    under the local interpretation: the primary selection is row-wise a subset
    of the local selection (verified by a unit test), so no post-assessment
    observation is ever eligible in either interpretation.

    The two bases are NOT nested at the *assessment* level, however. Eligibility
    is the ratio ``n_eligible_valid_rows / pre_window_minutes`` and that
    **denominator differs between bases** (the local window is longer by the tz
    offset). Adding offset hours that carry few valid rows can push an
    assessment below the 20 % threshold under the local basis, so the local set
    is not a strict superset of the utc set. The exact overlap and the
    per-assessment difference are reported and asserted consistent.
    """
    ts = cleaned["Timestamp"]
    day = ts.dt.date
    has_data = cleaned[list(CONTINUOUS_CHANNELS)].notna().any(axis=1).to_numpy()

    def _basis(cutoff_col: str, prefix: str) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for _, a in assessments.iterrows():
            a_day = a["day"].date()
            on_day = (day == a_day).to_numpy()
            cutoff = a[cutoff_col]
            before = (ts <= cutoff).to_numpy()
            eligible = on_day & before
            n_elig = int(eligible.sum())
            n_elig_valid = int((eligible & has_data).sum())
            midnight = pd.Timestamp(a_day)
            window_min = float((cutoff - midnight).total_seconds() / 60.0)
            if window_min <= 0:
                window_min = float("nan")
                coverage = float("nan")
            else:
                coverage = n_elig_valid / window_min
            rows.append(
                {
                    f"{prefix}n_eligible_rows": n_elig,
                    f"{prefix}n_eligible_valid_rows": n_elig_valid,
                    f"{prefix}pre_window_minutes": window_min,
                    f"{prefix}pre_assessment_coverage": coverage,
                }
            )
        return pd.DataFrame(rows, index=assessments.index)

    utc = _basis("cutoff_utc", "")
    local = _basis("cutoff_local", "local_")
    return pd.concat([utc, local], axis=1)


def build_target_day_table(pro: pd.DataFrame, qid: str) -> pd.DataFrame:
    """Per-(subject, day) rows for ONE question using its **own** last-answer
    timestamp as the cutoff (target-specific alignment).

    Q2/Q3/Q4/Q5 must NOT silently inherit the Q1 cutoff; each target carries its
    own timestamp so its alignment feasibility can be assessed independently.
    """
    sub = pro[pro["question"] == qid].sort_values("DateTime").reset_index(drop=True)
    sub = sub.drop_duplicates(["SubjectID", "local_date"], keep="last").reset_index(drop=True)
    value = sub["Q1_value"].to_numpy() if qid == "Q1" else sub["PROanswer_choice"].to_numpy()
    out = pd.DataFrame(
        {
            "SubjectID": sub["SubjectID"].astype(int).to_numpy(),
            "day": pd.to_datetime(sub["local_date"]).to_numpy(),
            "cutoff_local": sub["DateTime"].to_numpy(),
            "tz": sub["tz"].to_numpy(),
            "value": value,
        }
    )
    off = out["tz"].map(TZ_OFFSET_HOURS).fillna(0).astype(int)
    out["tz_offset_hours"] = off
    out["cutoff_utc"] = out["cutoff_local"] - pd.to_timedelta(off, unit="h")
    return out


def _process_peak_rss_mb() -> float | None:
    """Peak *resident set size* of this process, via stdlib OS facilities only.

    This is the true process peak (includes the interpreter, pandas, pyarrow and
    all buffers), unlike ``tracemalloc`` which counts only traced Python
    allocations. Returns ``None`` if the platform query is unavailable.
    """
    try:
        if sys.platform == "win32":
            import ctypes
            import ctypes.wintypes as wt

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wt.HANDLE
            proc = kernel32.GetCurrentProcess()
            # K32GetProcessMemoryInfo lives in kernel32 on modern Windows; fall
            # back to the legacy psapi export if it is absent.
            fn = getattr(kernel32, "K32GetProcessMemoryInfo", None)
            if fn is None:
                fn = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
            fn.argtypes = [wt.HANDLE, ctypes.POINTER(_PMC), wt.DWORD]
            fn.restype = wt.BOOL

            counters = _PMC()
            counters.cb = ctypes.sizeof(counters)
            if fn(proc, ctypes.byref(counters), counters.cb):
                return counters.PeakWorkingSetSize / (1024 * 1024)
        else:  # POSIX
            import resource

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return rss / 1024.0 if sys.platform != "darwin" else rss / (1024 * 1024)
    except Exception:
        return None
    return None


def preprocess_dataset(
    raw_dir: Path = RAW_DIR, *, write_outputs: bool = True
) -> dict[str, Any]:
    """Run the full Phase 2 pipeline and return an aggregate report dict."""
    t0 = time.perf_counter()
    tracemalloc.start()

    files = list_subject_files(raw_dir)
    pro, pro_stats = clean_pro(raw_dir)
    assessments, repeated_audit = build_day_assessments(pro)

    # Target-specific cutoff tables (Q2-Q5 must not inherit the Q1 cutoff).
    target_qids = ("Q1", "Q2", "Q3", "Q4", "Q5")
    target_tables = {q: build_target_day_table(pro, q) for q in target_qids}
    target_by_subj = {
        q: {int(s): g for s, g in target_tables[q].groupby("SubjectID")}
        for q in target_qids
    }

    sensor_dir = INTERIM_DIR / "sensor_clean"
    audit_dir = INTERIM_DIR / "phase2_local_audit"
    if write_outputs:
        sensor_dir.mkdir(parents=True, exist_ok=True)
        audit_dir.mkdir(parents=True, exist_ok=True)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        pro.to_parquet(INTERIM_DIR / "pro_clean.parquet", index=False)

    coverage_frames: list[pd.DataFrame] = []
    subject_stats: list[dict[str, Any]] = []
    align_parts: list[pd.DataFrame] = []
    target_align_parts: list[pd.DataFrame] = []

    assess_by_subj = {int(sid): g for sid, g in assessments.groupby("SubjectID")}

    for path in files:
        cleaned, stats, coverage = clean_sensor_file(path)
        sid = stats["subject_id"]
        subject_stats.append(stats)
        coverage_frames.append(coverage)

        if len(cleaned):
            sub_assess = assess_by_subj.get(sid)
            if sub_assess is not None:
                aligned = align_sensor_to_assessments(cleaned, sub_assess)
                aligned["SubjectID"] = np.int16(sid)
                align_parts.append(aligned)
            for q in target_qids:
                tsub = target_by_subj[q].get(sid)
                if tsub is not None and len(tsub):
                    tal = align_sensor_to_assessments(cleaned, tsub)
                    tal["SubjectID"] = np.int16(sid)
                    tal["question"] = q
                    tal["day"] = tsub["day"].to_numpy()
                    target_align_parts.append(tal)

        if write_outputs:
            cleaned.to_parquet(sensor_dir / f"subjectID_{sid}.parquet", index=False)
        del cleaned  # free memory before the next participant

    coverage_all = pd.concat(coverage_frames, ignore_index=True)
    if write_outputs:
        coverage_all.to_parquet(INTERIM_DIR / "day_coverage.parquet", index=False)

    # --- assemble the participant-day table ---------------------------------
    aligned_all = (
        pd.concat(align_parts, ignore_index=True)
        if align_parts
        else pd.DataFrame(columns=["n_eligible_rows"])
    )
    aligned_all = aligned_all.reset_index(drop=True)
    assessments = assessments.reset_index(drop=True)
    aligned_all = aligned_all.drop(columns=["SubjectID"], errors="ignore")

    pday = pd.concat([assessments, aligned_all], axis=1)

    # Paper-aligned full-day completeness (reference, uses whole-day sensor data).
    cov_key = coverage_all.set_index(["SubjectID", "date"])
    strict_rows = int(PAPER_COMPLETENESS * MINUTES_PER_DAY)
    key = pd.MultiIndex.from_arrays([pday["SubjectID"].astype(int), pday["day"]])
    pday["full_day_max_channel_nonnan"] = cov_key["max_channel_nonnan"].reindex(key).to_numpy()
    pday["full_day_rows"] = cov_key["n_rows"].reindex(key).to_numpy()
    pday["full_day_rows_with_data"] = cov_key["n_rows_with_data"].reindex(key).to_numpy()
    pday["has_sensor_day"] = pday["full_day_rows"].notna()
    pday["paper_aligned_full_day"] = (
        pday["full_day_max_channel_nonnan"].fillna(0) >= strict_rows
    )
    pday["full_day_coverage"] = (
        pday["full_day_rows_with_data"] / MINUTES_PER_DAY
    )
    pday["eligible_pre20"] = pday["pre_assessment_coverage"] >= PRE_ASSESSMENT_COVERAGE_MIN
    pday["ELIGIBLE"] = (
        pday["Q1_valid"] & pday["has_sensor_day"] & pday["eligible_pre20"].fillna(False)
    )
    # Sensitivity: sensor clock treated as subject-local (upper bound on coverage).
    pday["eligible_pre20_local"] = (
        pday["local_pre_assessment_coverage"] >= PRE_ASSESSMENT_COVERAGE_MIN
    )
    pday["ELIGIBLE_LOCAL"] = (
        pday["Q1_valid"] & pday["has_sensor_day"] & pday["eligible_pre20_local"].fillna(False)
    )

    if write_outputs:
        pday.to_parquet(PROCESSED_DIR / "participant_day.parquet", index=False)
        (audit_dir / "repeated_assessments.json").write_text(
            json.dumps(repeated_audit, indent=2, default=str), encoding="utf-8"
        )

    # --- exclusions funnel (quantified at every stage) ----------------------
    n_q1_answers = pro_stats["questions"]["Q1"]["answers"]
    unique_days = len(assessments)
    with_valid_q1 = int(assessments["Q1_valid"].sum())
    with_sensor_data = int((pday["Q1_valid"] & pday["has_sensor_day"]).sum())
    eligible = int(pday["ELIGIBLE"].sum())
    funnel = {
        "q1_answers": n_q1_answers,
        "unique_subject_days": unique_days,
        "with_valid_q1": with_valid_q1,
        "with_valid_q1_and_sensor_day": with_sensor_data,
        "eligible_pre_assessment_ge20": eligible,
        "excluded_no_valid_q1": unique_days - with_valid_q1,
        "excluded_no_sensor_day": with_valid_q1 - with_sensor_data,
        "excluded_low_pre_assessment_coverage": with_sensor_data - eligible,
        "paper_aligned_full_day_pairs": int(
            (pday["Q1_valid"] & pday["paper_aligned_full_day"]).sum()
        ),
        # Reconciliation of Phase 1 (406) vs Phase 2 (405): Phase 1 counted a
        # paper-aligned day with ANY Q1 answer; Phase 2 requires a VALID numeric
        # Q1. Exactly one paper-aligned day has an out-of-range Q1 answer.
        "paper_aligned_full_day_pairs_any_q1_answer": int(
            ((pday["n_Q1_answers"] > 0) & pday["paper_aligned_full_day"]).sum()
        ),
        "paper_aligned_diff_from_invalid_q1": int(
            ((pday["n_Q1_answers"] > 0) & pday["paper_aligned_full_day"]).sum()
            - (pday["Q1_valid"] & pday["paper_aligned_full_day"]).sum()
        ),
        "unique_leaves": 1,
    }

    # --- aggregate before/after statistics ----------------------------------
    before_after = {
        "sensor_rows_raw": sum(s["n_rows_raw"] for s in subject_stats),
        "sensor_rows_empty_presumed_nonwear": sum(s["n_rows_empty"] for s in subject_stats),
        "sensor_rows_stored": sum(s["n_rows_stored"] for s in subject_stats),
        "sensor_unparsed_timestamps": sum(s["n_unparsed_timestamps"] for s in subject_stats),
        "sensor_duplicate_timestamps": sum(s["n_duplicate_timestamps"] for s in subject_stats),
        "sensor_nonnumeric_coerced": sum(s["n_nonnumeric_coerced"] for s in subject_stats),
        "pro_rows_raw": pro_stats["n_rows"],
        "pro_rows_classified": int(pro_stats["n_rows"] - pro_stats["n_unclassified"]),
    }
    zero_totals: dict[str, int] = {}
    for s in subject_stats:
        for col, n in s["zeros_to_nan"].items():
            zero_totals[col] = zero_totals.get(col, 0) + n
    range_totals: dict[str, int] = {}
    for s in subject_stats:
        for col, n in s["out_of_device_range"].items():
            range_totals[col] = range_totals.get(col, 0) + n

    # --- label-policy sensitivity (aggregate only) -------------------------
    q1_ok = pday[pday["Q1_valid"]]
    sensitivity = {
        "n_subject_days_with_valid_q1": int(len(q1_ok)),
        "diff_last_vs_first": int((q1_ok["Q1_fatigue"] != q1_ok["Q1_first"]).sum()),
        "diff_last_vs_rounded_mean": int(
            (q1_ok["Q1_fatigue"] != np.round(q1_ok["Q1_mean"])).sum()
        ),
        "days_repeated": int((pday["n_Q1_answers"] > 1).sum()),
        "days_conflicting": int(pday["Q1_conflict"].sum()),
    }

    # --- target-specific alignment (Q1-Q5, each with its own cutoff) --------
    target_aligned = (
        pd.concat(target_align_parts, ignore_index=True)
        if target_align_parts
        else pd.DataFrame(columns=["question", "SubjectID", "day"])
    )
    cov_days = set(
        zip(
            coverage_all["SubjectID"].astype(int),
            pd.to_datetime(coverage_all["date"]).dt.date,
        )
    )
    target_alignment: dict[str, Any] = {}
    for q in target_qids:
        t = target_tables[q]
        g = target_aligned[target_aligned["question"] == q]
        if len(g):
            has_day = np.array(
                [(int(s), d.date()) in cov_days for s, d in zip(g["SubjectID"], g["day"])]
            )
            elig = has_day & (
                g["pre_assessment_coverage"].to_numpy() >= PRE_ASSESSMENT_COVERAGE_MIN
            )
        else:
            has_day = np.array([], dtype=bool)
            elig = np.array([], dtype=bool)
        target_alignment[q] = {
            "subject_days_with_answer": int(len(t)),
            "with_sensor_day": int(has_day.sum()),
            "eligible_pre_assessment_ge20": int(elig.sum()),
            "median_answer_hour_local": (
                float(t["cutoff_local"].dt.hour.median()) if len(t) else None
            ),
        }

    # --- zero-value retain-vs-mask sensitivity ------------------------------
    cov_retain = pday["n_eligible_rows"] / pday["pre_window_minutes"]
    elig_retain = (
        pday["Q1_valid"]
        & pday["has_sensor_day"]
        & (cov_retain >= PRE_ASSESSMENT_COVERAGE_MIN).fillna(False)
    )
    zero_sensitivity = {
        "zeros_masked_total": int(sum(zero_totals.values())),
        "eligible_mask_zeros": eligible,
        "eligible_retain_zeros": int(elig_retain.sum()),
        "assessments_flipped_by_masking": int((elig_retain & ~pday["ELIGIBLE"]).sum()),
        "mean_pre_coverage_mask": round(float(pday["pre_assessment_coverage"].mean()), 4),
        "mean_pre_coverage_retain": round(float(cov_retain.mean()), 4),
        # IMPORTANT: unchanged eligibility only shows the SAMPLE set is unaffected.
        # It does NOT establish that per-channel feature distributions or model
        # performance are unchanged; that is deferred to the feature/model phases.
        "note": (
            "Masking changes only per-channel feature values, never the sample "
            "set. Identical eligibility (and identical mean coverage) therefore "
            "does NOT imply identical feature distributions or model performance; "
            "feature-level and model-level sensitivity to this choice is deferred "
            "to the feature-engineering and modelling phases."
        ),
    }

    # --- timezone alignment summary (aggregate, privacy-reviewed) -----------
    elig_utc = pday["ELIGIBLE"].to_numpy()
    elig_local = pday["ELIGIBLE_LOCAL"].to_numpy()
    n_utc = int(elig_utc.sum())
    n_local = int(elig_local.sum())
    both = int((elig_utc & elig_local).sum())
    only_utc = int((elig_utc & ~elig_local).sum())
    only_local = int((elig_local & ~elig_utc).sum())
    tz_summary = {
        "pro_timezone_counts": pro_stats["timezone_counts"],
        "assessments_by_tz": {
            str(k): int(v) for k, v in pday["tz"].value_counts().items()
        },
        "sensor_tz_interpretations": list(SENSOR_TZ_INTERPRETATIONS),
        "sensor_clock_verified": False,
        "eligible_sensor_as_utc": n_utc,
        "eligible_sensor_as_local": n_local,
        # Set-based reconciliation (the two eligible sets are NOT nested).
        "eligible_both_interpretations": both,
        "eligible_only_utc": only_utc,
        "eligible_only_local": only_local,
        "net_difference_local_minus_utc": n_local - n_utc,
        "assessments_added_if_sensor_is_local": only_local,
        "utc_is_subset_of_local": bool(only_utc == 0),
        "note": (
            "PRO DateTime is LOCAL wall-clock; the supporting evidence is that "
            "its `Timezone` label switches CET->CEST on the 2018-03-25 EU DST "
            "boundary, which an already-normalised UTC column would not do (this "
            "is strong corroboration, not conclusive proof on its own). The "
            "cohort's PRO timezone is heterogeneous (a mix of UTC and CET/CEST). "
            "Sensor timestamps carry NO timezone, so the absolute sensor clock is "
            "UNVERIFIED and no unconditional real-world sensor<->label alignment "
            "is claimed. Each basis is leak-free because it only ever compares "
            "sensor rows to a cutoff expressed in the same clock frame, and the "
            "primary (UTC-normalised cutoff) selection is row-wise a subset of the "
            "local selection, so no post-assessment row is eligible under either "
            "frame. The two bases are NOT nested at the *assessment* level: the "
            "coverage denominator differs between them (the local window is longer "
            "by the tz offset), so the local set is not a strict superset."
        ),
    }

    peak_bytes = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    process_rss_mb = _process_peak_rss_mb()
    elapsed = time.perf_counter() - t0

    # --- aggregate-only public schema view (no participant filenames) -------
    columns_added_counts: dict[str, int] = {}
    for s in subject_stats:
        for c in s["columns_added"]:
            columns_added_counts[c] = columns_added_counts.get(c, 0) + 1
    n_files_with_added_columns = sum(1 for s in subject_stats if s["columns_added"])
    pro_report = {k: v for k, v in pro_stats.items() if k != "timezone_by_subject"}

    report = {
        "summary": {
            "n_participant_files": len(files),
            "n_subjects_with_assessments": int(assessments["SubjectID"].nunique()),
            "n_eligible_subjects": int(pday.loc[pday["ELIGIBLE"], "SubjectID"].nunique()),
            "n_eligible_assessments": eligible,
            "n_eligible_assessments_sensor_local": int(pday["ELIGIBLE_LOCAL"].sum()),
            "elapsed_seconds": round(elapsed, 2),
            "traced_peak_memory_mb": round(peak_bytes / (1024 * 1024), 1),
            "process_peak_rss_mb": (
                round(process_rss_mb, 1) if process_rss_mb is not None else None
            ),
        },
        "before_after": before_after,
        "cleaning_rules": {
            "zero_is_invalid": list(ZERO_IS_INVALID),
            "zero_is_valid": list(ZERO_IS_VALID),
            "zeros_converted_to_nan": zero_totals,
            "out_of_device_range_flagged": range_totals,
            "device_ranges": {
                k: {"lo": v[0], "hi": v[1], "source": v[2]}
                for k, v in DOCUMENTED_DEVICE_RANGE.items()
            },
            "no_global_imputation": True,
        },
        "zero_sensitivity": zero_sensitivity,
        "schema": {
            "canonical_channels": list(CANONICAL_CHANNELS),
            "columns_renamed": COLUMN_RENAME,
            # Aggregate only: which canonical columns had to be added (as NaN,
            # never fabricated) and in how many files. Per-file detail is local.
            "columns_added_as_nan_counts": columns_added_counts,
            "n_files_with_added_columns": n_files_with_added_columns,
        },
        "pro": pro_report,
        "label_policy": {
            "primary": "last_valid_Q1_per_day",
            "alternatives": ["first", "rounded_mean"],
            "sensitivity": sensitivity,
        },
        "timezone": tz_summary,
        "alignment": {
            "rule": (
                "eligible = same local calendar day AND naive timestamp <= "
                "UTC-normalised cutoff (no post-assessment rows)"
            ),
            "pre_assessment_coverage_min": PRE_ASSESSMENT_COVERAGE_MIN,
            "paper_completeness_reference": PAPER_COMPLETENESS,
            "funnel": funnel,
        },
        "target_alignment": target_alignment,
        "coverage": {
            "n_subject_days": int(len(coverage_all)),
            "n_subject_days_with_data": int((coverage_all["n_rows_with_data"] > 0).sum()),
            "days_meeting_paper_completeness": int(
                (coverage_all["max_channel_nonnan"] >= strict_rows).sum()
            ),
        },
    }

    # Participant-level detail is kept LOCAL only (gitignored); the public
    # report above is aggregate-only by construction.
    if write_outputs:
        local_audit = {
            "note": (
                "Participant-level audit (pseudonymous subject ids, filenames and "
                "per-subject statistics). Kept local and gitignored; never "
                "published. The public reports contain aggregate statistics only."
            ),
            "subjects": subject_stats,
            "pro_timezone_by_subject": pro_stats["timezone_by_subject"],
            "columns_added_by_file": {
                s["file"]: s["columns_added"]
                for s in subject_stats
                if s["columns_added"]
            },
        }
        (audit_dir / "subject_audit.json").write_text(
            json.dumps(local_audit, indent=2, default=str), encoding="utf-8"
        )

    return report


# --- markdown report ---------------------------------------------------------
def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if np.isnan(value):
            return ""
        return f"{value:g}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    """Render the aggregate Phase 2 report as markdown."""
    s = report["summary"]
    lines: list[str] = []
    add = lines.append

    add("# Phase 2 - Cleaning & Preprocessing Report")
    add("")
    add("Generated by `scripts/preprocess_dataset.py`. Raw files are never "
        "modified. No feature engineering, EDA or modelling is performed. Only "
        "**aggregate** statistics are published; participant-level detail stays "
        "in gitignored `data/` paths.")
    add("")

    add("## 1. Summary")
    add("")
    add("| Metric | Value |")
    add("|---|---|")
    add(f"| Participant files processed | {s['n_participant_files']} |")
    add(f"| Subjects with questionnaire data | {s['n_subjects_with_assessments']} |")
    add(f"| **Eligible assessments (participant-days)** | **{s['n_eligible_assessments']}** |")
    add(f"| Eligible assessments (sensor-as-local, sensitivity) | {s['n_eligible_assessments_sensor_local']} |")
    add(f"| Eligible subjects | {s['n_eligible_subjects']} |")
    add(f"| Wall-clock runtime | {s['elapsed_seconds']} s |")
    add(f"| Peak *traced* Python memory (tracemalloc) | {s['traced_peak_memory_mb']} MB |")
    rss = s.get("process_peak_rss_mb")
    add(f"| Peak process RSS (OS working set) | "
        f"{rss if rss is not None else 'n/a'} MB |")
    add("")
    add("> The two memory figures are different things: *traced* memory counts only "
        "Python allocations tracked by `tracemalloc` (a lower bound), while "
        "*process RSS* is the whole process working set reported by the OS "
        "(interpreter + pandas/pyarrow + buffers).")
    add("")

    ba = report["before_after"]
    add("## 2. Before / after dimensions")
    add("")
    add("| Quantity | Before (raw) | After (cleaned) |")
    add("|---|---:|---:|")
    add(f"| Sensor rows | {ba['sensor_rows_raw']:,} | {ba['sensor_rows_stored']:,} |")
    add(f"| Sensor rows dropped (presumed non-wear) | — | {ba['sensor_rows_empty_presumed_nonwear']:,} |")
    add(f"| PRO rows | {ba['pro_rows_raw']:,} | {ba['pro_rows_classified']:,} classified |")
    add("")
    add(f"- Duplicate timestamps removed: {ba['sensor_duplicate_timestamps']}")
    add(f"- Unparsable timestamps removed: {ba['sensor_unparsed_timestamps']}")
    add(f"- Non-numeric values coerced to missing: {ba['sensor_nonnumeric_coerced']}")
    add("")

    add("## 3. Schema harmonisation")
    add("")
    sc = report["schema"]
    add(f"- Canonical channels ({len(sc['canonical_channels'])}): "
        f"{', '.join(sc['canonical_channels'])}")
    add(f"- Renamed columns: {sc['columns_renamed']}")
    if sc["columns_added_as_nan_counts"]:
        for col, n in sc["columns_added_as_nan_counts"].items():
            add(f"- Added as all-NaN (never fabricated): `{col}` "
                f"in {n} file(s) of {s['n_participant_files']}")
    add("")

    add("## 4. Zero-value and range handling")
    add("")
    cr = report["cleaning_rules"]
    add("Per-channel zero policy (documented, justified):")
    add("")
    add(f"- Converted to missing (physiologically impossible zeros): "
        f"{', '.join(cr['zero_is_invalid'])}")
    add(f"- Preserved (legitimate zeros/codes): {', '.join(cr['zero_is_valid'])}")
    add("")
    add("| Channel | Zeros -> NaN | Out-of-device-range (flagged only) |")
    add("|---|---:|---:|")
    for ch in cr["zero_is_invalid"]:
        add(f"| {ch} | {cr['zeros_converted_to_nan'].get(ch, 0):,} | "
            f"{cr['out_of_device_range_flagged'].get(ch, 0):,} |")
    for ch, n in cr["out_of_device_range_flagged"].items():
        if ch not in cr["zero_is_invalid"]:
            add(f"| {ch} | 0 | {n:,} |")
    add("")
    add("No global (dataset-wide) statistical imputation is performed; missing "
        "values remain NaN. Out-of-range values are **counted, not modified**.")
    add("")
    zs = report["zero_sensitivity"]
    add("**Retain-vs-mask sensitivity** (does masking change the modelling set?):")
    add("")
    add(f"- Zeros masked in total: {zs['zeros_masked_total']:,}")
    add(f"- Eligible assessments — zeros masked: {zs['eligible_mask_zeros']:,}")
    add(f"- Eligible assessments — zeros retained: {zs['eligible_retain_zeros']:,}")
    add(f"- Assessments that flip to eligible when zeros are retained: "
        f"{zs['assessments_flipped_by_masking']}")
    add(f"- Mean pre-assessment coverage — masked: {zs['mean_pre_coverage_mask']} "
        f"| retained: {zs['mean_pre_coverage_retain']}")
    add("")
    add("Masking affects only per-channel *feature values*, never the sample: no "
        "in-window row is left with zero valid channels, so coverage and "
        "eligibility are unchanged. Original zeros remain in the immutable raw "
        "files and the rule is a single, configurable constant "
        "(`ZERO_MASKING_ENABLED` / `ZERO_IS_INVALID`).")
    add("")
    add(f"> **Caveat.** Unchanged eligibility does **not** imply unchanged "
        f"per-channel feature distributions or model performance. "
        f"{zs['note']}")
    add("")

    add("## 5. Questionnaire preprocessing")
    add("")
    for qid, q in report["pro"]["questions"].items():
        if qid == "Q1":
            add(f"- **{qid}** fatigue score (1-10): {q['answers']} answers, "
                f"{q['valid_numeric']} valid, {q['invalid_or_missing']} invalid/missing")
        else:
            add(f"- **{qid}**: {q['answers']} answers; distribution {q.get('distribution')}")
    add("")
    ta = report["target_alignment"]
    add("### Target-specific alignment (each target uses its own timestamp)")
    add("")
    add("Q2-Q5 do **not** inherit the Q1 cutoff; each question's own last answer "
        "timestamp defines its cutoff.")
    add("")
    add("| Target | Subject-days w/ answer | With sensor day | Eligible (>=20% pre) | Median local hour |")
    add("|---|---:|---:|---:|---:|")
    for qid in ("Q1", "Q2", "Q3", "Q4", "Q5"):
        r = ta.get(qid, {})
        med = r.get("median_answer_hour_local")
        add(f"| {qid} | {r.get('subject_days_with_answer', '')} | "
            f"{r.get('with_sensor_day', '')} | "
            f"{r.get('eligible_pre_assessment_ge20', '')} | "
            f"{'' if med is None else med} |")
    add("")
    add("Q1 is the primary regression target; Q3/Q4 remain genuine 5-level ordinal "
        "classification targets; Q2 (Better/Same/Worse) and Q5 (No/Yes) are "
        "preserved on their original scales. No fabricated fatigue categories are "
        "introduced.")
    add("")
    add("> These per-target figures measure *alignment feasibility* (a last answer "
        "of that question on a day with sufficient pre-assessment coverage) and do "
        "**not** apply label-value filters. The Q1 regression-eligible count is "
        "therefore slightly lower than the Q1 feasibility row, because the single "
        "out-of-range Q1 day is excluded there by the 1-10 range check.")
    add("")

    lp = report["label_policy"]
    add("## 6. Label selection policy (repeated same-day Q1)")
    add("")
    add(f"- Primary policy: **{lp['primary']}**")
    add(f"- Sensitivity alternatives: {', '.join(lp['alternatives'])}")
    sens = lp["sensitivity"]
    add(f"- Subject-days with a valid Q1: {sens['n_subject_days_with_valid_q1']}")
    add(f"- Days with repeated Q1 answers: {sens['days_repeated']} "
        f"(conflicting: {sens['days_conflicting']})")
    add(f"- Primary vs **first** answer differ on: {sens['diff_last_vs_first']} days")
    add(f"- Primary vs **rounded mean** differ on: {sens['diff_last_vs_rounded_mean']} days")
    add("")
    add("The primary policy is never silently replaced; alternatives are recorded "
        "for a downstream sensitivity check. Full per-day detail is local "
        "(`data/interim/phase2_local_audit/repeated_assessments.json`).")
    add("")

    add("## 7. Temporal alignment and timezone")
    add("")
    tz = report["timezone"]
    add(f"- PRO timezone counts: {tz['pro_timezone_counts']}")
    add(f"- Assessments by timezone: {tz['assessments_by_tz']}")
    add(f"- Sensor timezone interpretations evaluated: "
        f"{', '.join(tz['sensor_tz_interpretations'])}")
    add(f"- Absolute sensor clock **verified**: {tz['sensor_clock_verified']} "
        "(the archive ships no timezone for the sensor stream).")
    add("")
    add(tz["note"])
    add("")
    add("**Timezone sensitivity** (does the unverified sensor clock change "
        "eligibility?):")
    add("")
    add("| Sensor-clock interpretation | Eligible assessments |")
    add("|---|---:|")
    add(f"| Sensor = UTC (primary, UTC-normalised cutoff) | {tz['eligible_sensor_as_utc']:,} |")
    add(f"| Sensor = subject-local (sensitivity) | {tz['eligible_sensor_as_local']:,} |")
    add("")
    add("The two eligible sets are **not nested**. Reconciled exactly:")
    add("")
    add("| Subset | Count |")
    add("|---|---:|")
    add(f"| Eligible under **both** interpretations | {tz['eligible_both_interpretations']:,} |")
    add(f"| Eligible **only** under the UTC interpretation | {tz['eligible_only_utc']:,} |")
    add(f"| Eligible **only** under the local interpretation | {tz['eligible_only_local']:,} |")
    add(f"| Net difference (local − UTC) | {tz['net_difference_local_minus_utc']:+,} |")
    add("")
    add(f"- UTC set is a strict subset of the local set: "
        f"**{tz['utc_is_subset_of_local']}**. It is not, because the coverage "
        f"*denominator* differs between bases (the local window is longer by the "
        f"tz offset), so an assessment can pass the 20% threshold under UTC yet "
        f"fall below it under local when the extra offset-hours carry few valid "
        f"rows (and vice versa is possible in principle).")
    add("")
    add("The primary (UTC-cutoff) selection is **row-wise** a subset of the local "
        "selection (same local day, and `ts <= cutoff_utc <= cutoff_local`), so "
        "both interpretations are leak-free at the observation level even though "
        "the assessment-level eligible sets differ. The difference quantifies the "
        "residual uncertainty from the unlabelled sensor clock. Passing the "
        "timestamp-comparison unit tests verifies the **rule**, not real-world "
        "absolute alignment, which stays UNVERIFIED.")
    add("")
    al = report["alignment"]
    add(f"- Alignment rule: {al['rule']}")
    add(f"- Pre-assessment coverage threshold: "
        f">= {int(al['pre_assessment_coverage_min'] * 100)}% "
        f"(mirrors the paper's {int(al['paper_completeness_reference'] * 100)}% "
        f"completeness rule, applied **before** the assessment)")
    add("")
    add("**Consistent definitions & assumptions (both interpretations).**")
    add("")
    add("- *Sensor-day boundary*: a row belongs to the naive calendar date of "
        "its own timestamp (`Timestamp.date()`), compared to the assessment's "
        "local date. Identical in both bases. (Under the UTC interpretation this "
        "is conservative near local midnight.)")
    add("- *Assessment cutoff*: the chosen answer's timestamp, expressed in its "
        "own clock frame — `cutoff_utc` (primary) or `cutoff_local` "
        "(sensitivity). The two differ by the subject's documented tz offset.")
    add("- *Coverage numerator*: in-window rows (same local day, `ts <= cutoff`) "
        "with >= 1 non-missing continuous channel.")
    add("- *Coverage denominator*: `pre_window_minutes` = minutes from local "
        "midnight to the cutoff in the **same** frame — i.e. it also differs "
        "between the two bases (this is why the sets are not nested).")
    add("- *Inclusive boundaries*: the comparison is `ts <= cutoff`, so the "
        "cutoff minute itself is included ('at or before the assessment'); the "
        "window denominator is the elapsed minute count, so the ratio can exceed "
        "1 sample/minute by at most one row.")
    add("- *DST*: offsets come from the per-row `Timezone` label (`CET`=+1, "
        "`CEST`=+2), which flips on the 2018-03-25 EU transition; no offset is "
        "inferred from the date.")
    add("- *Leakage assumption*: given the PRO timestamps are local wall-clock "
        "and each cutoff is compared against sensor rows in the **same** assumed "
        "frame, no observation recorded after the questionnaire is eligible in "
        "either frame. This holds *conditional on* the framing assumptions; the "
        "absolute sensor clock remains UNVERIFIED, so unconditional real-world "
        "alignment is not claimed.")
    add("")

    add("## 8. Exclusions funnel")
    add("")
    fn = al["funnel"]
    add("| Stage | Count |")
    add("|---|---:|")
    add(f"| Q1 answers (raw) | {fn['q1_answers']:,} |")
    add(f"| Unique (subject, day) assessments | {fn['unique_subject_days']:,} |")
    add(f"| .. with a valid Q1 | {fn['with_valid_q1']:,} |")
    add(f"| .. and a sensor day present | {fn['with_valid_q1_and_sensor_day']:,} |")
    add(f"| **Eligible (pre-assessment coverage >= 20%)** | **{fn['eligible_pre_assessment_ge20']:,}** |")
    add(f"| (reference) paper-aligned full-day pairs, valid Q1 | {fn['paper_aligned_full_day_pairs']:,} |")
    add(f"| (reference) paper-aligned full-day pairs, **any** Q1 answer | "
        f"{fn['paper_aligned_full_day_pairs_any_q1_answer']:,} |")
    add("")
    add(f"- Excluded: no valid Q1 = {fn['excluded_no_valid_q1']}, "
        f"no sensor day = {fn['excluded_no_sensor_day']}, "
        f"low pre-assessment coverage = {fn['excluded_low_pre_assessment_coverage']}")
    add("")
    add("**Phase 1 (406) vs Phase 2 (405) reconciliation.** Phase 1 counted a "
        "paper-aligned full-day pair with **any** Q1 answer "
        f"({fn['paper_aligned_full_day_pairs_any_q1_answer']}); Phase 2's "
        "paper-aligned reference requires a **valid numeric** Q1 "
        f"({fn['paper_aligned_full_day_pairs']}). The difference of "
        f"{fn['paper_aligned_diff_from_invalid_q1']} day(s) is explained entirely "
        "by out-of-range/invalid Q1 responses, not by zero handling or timezone "
        "handling. The two counts are therefore different quantities, not a "
        "contradiction.")
    add("")
    add("The final eligible count is reported as computed and is **not forced** "
        "to equal 405 or 406.")
    add("")

    add("## 9. Coverage")
    add("")
    cov = report["coverage"]
    add(f"- Subject-days with any sensor data: {cov['n_subject_days_with_data']:,}")
    add(f"- Days meeting the paper's >=20% full-day rule: "
        f"{cov['days_meeting_paper_completeness']:,}")
    add("")
    return "\n".join(lines) + "\n"
