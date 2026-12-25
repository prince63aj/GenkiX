"""Phase 1 dataset profiling and validation.

Produces a structured, reproducible profile of the raw dataset WITHOUT
modifying it and WITHOUT performing any cleaning or feature engineering.

Memory strategy: participant files are processed one at a time; only compact
summaries are retained, so peak memory stays well within ~8 GB.

Key distinction captured here:
  * "recorded day"  - a calendar day with at least one timestamp row
    (rows may be empty when the sensor was not worn/recording).
  * "data day"      - a calendar day with at least one NON-EMPTY row
    (i.e. at least one real measurement).
This matters because the long-duration participants contain many empty rows.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import INTERIM_DIR, RAW_DIR
from .load import list_subject_files, load_pro, load_subject, subject_id_from_path

FATIGUE_QUESTION_PREFIX: str = "Describe fatigue"

# Official MD5 checksums published by the Zenodo record 4266157 REST API.
# Used to verify download integrity (Phase 1 verification task).
OFFICIAL_MD5: dict[str, str] = {
    "subjectID_1.csv": "26c0aaf862a34f54c5e019e69483f6d6",
    "subjectID_2.csv": "4b9e7781e1c27c919ef970936c6d02af",
    "subjectID_3.csv": "b0412841bbcba228e1a0266a8b88e4ea",
    "subjectID_4.csv": "6e2c2774b55812a8551552fd4f4605e8",
    "subjectID_5.csv": "bf4587be5c8d14569058582a393d9152",
    "subjectID_6.csv": "6154a1c6575e2c1406015372c0565fd8",
    "subjectID_7.csv": "5fa45a7f663834257e2da67dbb5be9e6",
    "subjectID_8.csv": "ec9b34a401be85294a87f214b6727b57",
    "subjectID_9.csv": "507ccb7db17a831d16d16345384b14cc",
    "subjectID_10.csv": "ef8043c42caa81856049e4cda87adbc7",
    "subjectID_11.csv": "d36cdda268a273153ebfda21c032cb76",
    "subjectID_12.csv": "e9d0afaa6aa816a17b7ad5380d327802",
    "subjectID_13.csv": "7abfc7c4ec379d1a6869048f6f4b490d",
    "subjectID_14.csv": "6b2b5e7bc9f75cce426ee1f9f47168ad",
    "subjectID_15.csv": "e27e9df8db7a9bbd7ef332ccb58aaa02",
    "subjectID_16.csv": "9bf2ee6080a881e28b1123518df73403",
    "subjectID_17.csv": "bdfc800bb6c82e7165d88d4d9071a87e",
    "subjectID_18.csv": "b863c7ad784d562f911c82099715b7d8",
    "subjectID_19.csv": "5a746e72fa2976741133356dc39715d4",
    "subjectID_20.csv": "e5d8ae36e1a539839733117b3e9cdb61",
    "subjectID_21.csv": "4ac01207286224842f715f0557d9a97b",
    "subjectID_22.csv": "bcde75219a697914df35a4f5097702f7",
    "subjectID_23.csv": "60c64c8a12f8f60dcba5d618fc452956",
    "subjectID_24.csv": "cd9a5f25a5b95c37b51dac40e8a9a089",
    "subjectID_25.csv": "791f46a45627aa092bbb4daf6ba74d7a",
    "subjectID_26.csv": "73c9c7e99913da58b94f7550a5d3a731",
    "subjectID_27.csv": "f70229ec0b987e805b1fef44c6d38c59",
    "subjectID_28.csv": "adf172739de674e978b28f6b5fbff89d",
    "fatiguePROs.csv": "c0f930f49f26ded623da7b812247e439",
}

# A calendar day has 1,440 one-minute samples; the source paper excluded
# (subject, day, parameter) cells with >80% missing samples, i.e. kept cells
# with >= 20% (288) non-missing samples.
MINUTES_PER_DAY: int = 1440
COMPLETENESS_THRESHOLD: float = 0.20
NUMERIC_PARAMS: tuple[str, ...] = (
    "ActivityCounts", "Barometer", "BloodPerfusion", "BloodPulseWave",
    "EnergyExpenditure", "GalvanicSkinResponse", "HR", "HRV", "RESP",
    "Steps", "SkinTemperature", "SkinTemperature.Value",
)


# --- helpers -----------------------------------------------------------------
def file_md5(path: Path, chunk: int = 1 << 20) -> str:
    """Stream a file through MD5 (low memory) and return the lowercase hex."""
    h = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_checksums(raw_dir: Path = RAW_DIR) -> dict[str, Any]:
    """Compare every local CSV against the official Zenodo MD5 checksums."""
    records: list[dict[str, Any]] = []
    n_ok = n_bad = n_unknown = 0
    for path in sorted(raw_dir.glob("*.csv")):
        expected = OFFICIAL_MD5.get(path.name)
        actual = file_md5(path)
        if expected is None:
            status = "no_official_checksum"
            n_unknown += 1
        elif actual == expected:
            status = "match"
            n_ok += 1
        else:
            status = "mismatch"
            n_bad += 1
        records.append(
            {
                "file": path.name,
                "size_bytes": int(path.stat().st_size),
                "md5_local": actual,
                "md5_official": expected,
                "status": status,
            }
        )
    return {
        "n_files_checked": len(records),
        "n_match": n_ok,
        "n_mismatch": n_bad,
        "n_no_official": n_unknown,
        "all_verified": n_bad == 0 and n_unknown == 0 and n_ok > 0,
        "files": records,
    }


def _write_local_audit(
    subjects: list[dict[str, Any]],
    recon: dict[str, Any],
    integrity: dict[str, Any],
    alignment: list[dict[str, Any]],
    pro_days_by_subject: dict[int, int],
) -> Path | None:
    """Persist the per-participant exact-day audit LOCALLY (never committed).

    The shared reports publish only aggregate statistics; every particle of
    participant-level detail (pseudonymous ids, filenames, per-subject day
    statistics, the per-file integrity list and per-subject day counts) is kept
    here in ``data/interim`` (gitignored) and never enters the public reports.
    """
    try:
        INTERIM_DIR.mkdir(parents=True, exist_ok=True)
        out = INTERIM_DIR / "phase1_participant_audit.json"
        payload = {
            "note": (
                "Participant-level audit derived from the public, de-identified "
                "Zenodo dataset 4266157. Kept local and gitignored; not published."
            ),
            "subjects": [
                {
                    "subject_id": s["subject_id"],
                    "timestamp_min": s["timestamp_min"],
                    "timestamp_max": s["timestamp_max"],
                    "recorded_days": s["recorded_days"],
                    "data_days": s["data_days"],
                    "day_stats": s["day_stats"],
                    "empty_blocks": s["empty_blocks"],
                }
                for s in subjects
            ],
            "integrity_files": integrity.get("files", []),
            "alignment_by_subject": alignment,
            "pro_days_per_subject": {str(k): int(v) for k, v in pro_days_by_subject.items()},
            "days_dropped_by_threshold": recon.get("days_dropped_by_threshold", []),
            "n_days_dropped_by_threshold": recon.get("n_days_dropped_by_threshold", 0),
        }
        out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return out
    except OSError:
        return None


def _round(value: Any, nd: int = 4) -> float | None:
    """Round to ``nd`` decimals, mapping NaN/inf/None to None (JSON-safe)."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(f) or np.isinf(f):
        return None
    return round(f, nd)


def _sampling_stats(ts: pd.Series) -> dict[str, float | None]:
    """Describe the gap (minutes) between consecutive timestamps."""
    deltas = ts.dropna().sort_values().diff().dt.total_seconds().div(60.0)
    deltas = deltas[deltas > 0]
    if deltas.empty:
        return {"median_min": None, "mode_min": None, "p05_min": None, "p95_min": None}
    mode = deltas.mode()
    return {
        "median_min": _round(deltas.median()),
        "mode_min": _round(mode.iloc[0]) if not mode.empty else None,
        "p05_min": _round(deltas.quantile(0.05)),
        "p95_min": _round(deltas.quantile(0.95)),
    }


def _iso_days(dates) -> list[str]:
    return sorted({d.strftime("%Y-%m-%d") for d in dates})


# --- participant files -------------------------------------------------------
def profile_subject_file(path: Path) -> dict[str, Any]:
    """Profile one participant file (loads a single file at a time)."""
    df = load_subject(path)
    n = int(len(df))
    ts = df["Timestamp"]
    body = df.drop(columns=["Timestamp"])

    all_nan_mask = body.isna().all(axis=1)
    data_mask = ~all_nan_mask
    n_all_nan = int(all_nan_mask.sum())
    n_data_rows = int(data_mask.sum())

    column_stats: list[dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        missing = int(s.isna().sum())
        entry: dict[str, Any] = {
            "name": col,
            "dtype": str(s.dtype),
            "n_missing": missing,
            "pct_missing": _round(100.0 * missing / n) if n else None,
        }
        if col != "Timestamp" and pd.api.types.is_numeric_dtype(s):
            entry.update(min=_round(s.min()), max=_round(s.max()), mean=_round(s.mean()))
        column_stats.append(entry)

    ts_valid = ts.dropna()
    channels = body[data_mask].notna().sum(axis=1) if n_data_rows else pd.Series(dtype=int)

    # Zero counts per numeric channel (zeros among non-NaN entries only).
    numeric = body.select_dtypes(include=[np.number])
    zero_counts = {c: int((numeric[c] == 0).sum()) for c in numeric.columns}

    # Structure of the fully-empty (all-NaN) rows: consecutive run lengths.
    empty_blocks: list[int] = []
    run = 0
    for flag in all_nan_mask.to_numpy():
        if flag:
            run += 1
        elif run:
            empty_blocks.append(run)
            run = 0
    if run:
        empty_blocks.append(run)

    # Per-day coverage: non-empty rows and per-channel non-NaN extents.
    day = ts.dt.date
    nonempty_per_day = body.notna().any(axis=1).groupby(day).sum()
    per_channel_per_day = body.notna().groupby(day).sum()
    day_stats: dict[str, dict[str, int]] = {}
    for d in per_channel_per_day.index:
        row = per_channel_per_day.loc[d]
        present = [int(row.get(c, 0)) for c in NUMERIC_PARAMS if c in per_channel_per_day.columns]
        day_stats[d.strftime("%Y-%m-%d")] = {
            "nonempty_rows": int(nonempty_per_day.get(d, 0)),
            "max_channel_nonnan": max(present) if present else 0,
            "min_channel_nonnan": min(present) if present else 0,
        }

    return {
        "file": path.name,
        "subject_id": subject_id_from_path(path),
        "size_bytes": int(path.stat().st_size),
        "n_rows": n,
        "columns": list(df.columns),
        "timestamp_min": ts_valid.min().isoformat() if not ts_valid.empty else None,
        "timestamp_max": ts_valid.max().isoformat() if not ts_valid.empty else None,
        "n_rows_all_nan": n_all_nan,
        "n_rows_with_data": n_data_rows,
        "pct_rows_all_nan": _round(100.0 * n_all_nan / n) if n else None,
        "median_channels_populated": _round(channels.median()) if n_data_rows else None,
        "n_recorded_days": int(ts_valid.dt.date.nunique()) if not ts_valid.empty else 0,
        "n_data_days": len(_iso_days(ts[data_mask].dropna().dt.date)),
        "recorded_days": _iso_days(ts_valid.dt.date) if not ts_valid.empty else [],
        "data_days": _iso_days(ts[data_mask].dropna().dt.date),
        "n_missing_timestamps": int(ts.isna().sum()),
        "n_duplicate_timestamps": int(ts.duplicated().sum()),
        "sampling": _sampling_stats(ts),
        "zero_counts": zero_counts,
        "empty_blocks": empty_blocks,
        "day_stats": day_stats,
        "column_stats": column_stats,
    }


# --- PRO file ----------------------------------------------------------------
def profile_pro(raw_dir: Path = RAW_DIR, df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Profile the daily PRO questionnaire file."""
    if df is None:
        df = load_pro(raw_dir)

    questions: list[dict[str, Any]] = []
    for question, count in df["PROquestion"].value_counts().items():
        sub = df[df["PROquestion"] == question]
        values = pd.to_numeric(sub["PROanswer_value"], errors="coerce").dropna()
        choices = sub["PROanswer_choice"].dropna().value_counts()
        questions.append(
            {
                "question": question,
                "n_answers": int(count),
                "numeric_stats": {
                    "n_numeric": int(values.size),
                    "min": _round(values.min()),
                    "max": _round(values.max()),
                    "mean": _round(values.mean()),
                    "distribution": {
                        str(k): int(v) for k, v in values.value_counts().sort_index().items()
                    },
                }
                if values.size
                else None,
                "choice_counts": {str(k): int(v) for k, v in choices.items()},
            }
        )

    dt = df["DateTime"]
    per_subject_days = (
        df.dropna(subset=["DateTime"])
        .groupby("SubjectID")["DateTime"]
        .apply(lambda s: s.dt.date.nunique())
    )

    # Repeated same-day fatigue assessments (label-policy input).
    fat = df[df["PROquestion"].str.startswith(FATIGUE_QUESTION_PREFIX, na=False)].dropna(
        subset=["DateTime"]
    )
    per_day = fat.groupby(["SubjectID", fat["DateTime"].dt.date]).size()
    n_differ = 0
    for _, grp in fat.groupby(["SubjectID", fat["DateTime"].dt.date]):
        if len(grp) > 1:
            vals = pd.to_numeric(grp["PROanswer_value"], errors="coerce").dropna()
            if vals.nunique() > 1:
                n_differ += 1
    hours = fat["DateTime"].dt.hour

    return {
        "columns": list(df.columns),
        "n_rows": int(len(df)),
        "n_subjects": int(df["SubjectID"].nunique()),
        "n_unparsed_datetimes": int(dt.isna().sum()),
        "datetime_min": dt.min().isoformat() if dt.notna().any() else None,
        "datetime_max": dt.max().isoformat() if dt.notna().any() else None,
        "n_unique_days_union": int(dt.dropna().dt.date.nunique()),
        "total_subject_days": int(per_subject_days.sum()),
        "days_per_subject": {str(int(k)): int(v) for k, v in per_subject_days.items()},
        "questions": questions,
        "repeated_assessments": {
            "answers": int(len(fat)),
            "unique_subject_days": int(per_day.size),
            "days_with_multiple": int((per_day > 1).sum()),
            "days_with_conflicting_values": n_differ,
            "max_answers_in_a_day": int(per_day.max()) if per_day.size else 0,
            "answer_count_distribution": {
                str(k): int(v) for k, v in per_day.value_counts().sort_index().items()
            },
        },
        "response_hour": {
            "min": int(hours.min()),
            "median": float(hours.median()),
            "max": int(hours.max()),
        }
        if hours.size
        else None,
    }


# --- whole dataset -----------------------------------------------------------
def profile_dataset(raw_dir: Path = RAW_DIR) -> dict[str, Any]:
    """Profile the full dataset and return a JSON-serializable structure."""
    files = list_subject_files(raw_dir)
    subjects = [profile_subject_file(p) for p in files]
    pro_df = load_pro(raw_dir)
    pro = profile_pro(raw_dir, pro_df)

    # Schema consistency across participant files.
    schema_counter = Counter(tuple(s["columns"]) for s in subjects)
    majority_columns, majority_count = schema_counter.most_common(1)[0]
    schema_variants = [
        {"columns": list(cols), "n_files": n} for cols, n in schema_counter.most_common()
    ]
    inconsistent_files = [
        s["file"] for s in subjects if tuple(s["columns"]) != majority_columns
    ]

    # Dataset-level per-column aggregation (missingness + value ranges).
    total_sensor_rows = sum(s["n_rows"] for s in subjects)
    column_stats: list[dict[str, Any]] = []
    for col in majority_columns:
        if col == "Timestamp":
            continue
        n_missing = 0
        mins: list[float] = []
        maxs: list[float] = []
        present_in = 0
        for s in subjects:
            entry = next((c for c in s["column_stats"] if c["name"] == col), None)
            if entry is None:
                continue
            present_in += 1
            n_missing += entry["n_missing"]
            if entry.get("min") is not None:
                mins.append(entry["min"])
            if entry.get("max") is not None:
                maxs.append(entry["max"])
        column_stats.append(
            {
                "name": col,
                "present_in_files": present_in,
                "n_missing": n_missing,
                "pct_missing": _round(100.0 * n_missing / total_sensor_rows)
                if total_sensor_rows
                else None,
                "min_across_subjects": min(mins) if mins else None,
                "max_across_subjects": max(maxs) if maxs else None,
            }
        )

    # Daily PRO days per subject (any question answered).
    pro_days_by_subject = {
        int(sid): {d.strftime("%Y-%m-%d") for d in grp["DateTime"].dropna().dt.date}
        for sid, grp in pro_df.groupby("SubjectID")
    }

    # Fatigue-specific target days per subject (numeric fatigue score answered).
    fatigue_df = pro_df[
        pro_df["PROquestion"].str.startswith(FATIGUE_QUESTION_PREFIX, na=False)
    ].dropna(subset=["DateTime"])
    fatigue_days_by_subject = {
        int(sid): {d.strftime("%Y-%m-%d") for d in grp["DateTime"].dt.date}
        for sid, grp in fatigue_df.groupby("SubjectID")
    }
    fatigue_answers = int(len(fatigue_df))
    strict_rows = int(COMPLETENESS_THRESHOLD * MINUTES_PER_DAY)

    alignment: list[dict[str, Any]] = []
    for s in subjects:
        recorded = set(s["recorded_days"])
        data_days = set(s["data_days"])
        pro_days = pro_days_by_subject.get(s["subject_id"], set())
        f_days = fatigue_days_by_subject.get(s["subject_id"], set())
        ds = s["day_stats"]
        overlap_strict = sum(
            1 for d in (set(ds) & f_days) if ds[d]["max_channel_nonnan"] >= strict_rows
        )
        alignment.append(
            {
                "subject_id": s["subject_id"],
                "recorded_days": len(recorded),
                "data_days": len(data_days),
                "pro_days": len(pro_days),
                "fatigue_days": len(f_days),
                "fatigue_overlap_recorded": len(recorded & f_days),
                "fatigue_overlap_data": len(data_days & f_days),
                "fatigue_overlap_strict": overlap_strict,
                "pro_days_without_sensor": len(pro_days - recorded),
            }
        )

    # --- zero-value analysis (aggregated across participants) ---------------
    zero_totals: dict[str, dict[str, int]] = {}
    for s in subjects:
        for col, n_zero in s["zero_counts"].items():
            agg = zero_totals.setdefault(col, {"n_zero": 0, "n_nonnan": 0})
            agg["n_zero"] += n_zero
            entry = next((c for c in s["column_stats"] if c["name"] == col), None)
            if entry is not None:
                agg["n_nonnan"] += s["n_rows"] - entry["n_missing"]
    zero_analysis = [
        {
            "name": col,
            "n_nonnan": v["n_nonnan"],
            "n_zero": v["n_zero"],
            "pct_zero": _round(100.0 * v["n_zero"] / v["n_nonnan"]) if v["n_nonnan"] else None,
        }
        for col, v in sorted(zero_totals.items())
    ]

    # --- empty-row (non-wear) block structure -------------------------------
    all_blocks = [b for s in subjects for b in s["empty_blocks"]]
    arr = np.array(all_blocks) if all_blocks else np.array([0], dtype=int)
    empty_blocks_summary = {
        "n_blocks": int(len(all_blocks)),
        "total_empty_rows": int(arr.sum()),
        "min": int(arr.min()),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "max": int(arr.max()),
        "n_blocks_ge_60min": int((arr >= 60).sum()),
    }

    # --- coverage reconciliation (lax vs paper-aligned strict filter) -------
    recon: dict[str, Any] = {
        "minutes_per_day": MINUTES_PER_DAY,
        "completeness_threshold": COMPLETENESS_THRESHOLD,
        "strict_threshold_rows": strict_rows,
        "data_days_any_row": 0,
        "days_meeting_threshold": 0,
        "subjects_meeting_threshold": 0,
        "overlap_lax": 0,
        "overlap_strict": 0,
        "subjects_overlap_lax": 0,
        "subjects_overlap_strict": 0,
        "days_dropped_by_threshold": [],
    }
    strict_subj: set[int] = set()
    overlap_lax_subj: set[int] = set()
    overlap_strict_subj: set[int] = set()
    for s in subjects:
        sid = s["subject_id"]
        f_days = fatigue_days_by_subject.get(sid, set())
        for d, st in s["day_stats"].items():
            nonempty = st["nonempty_rows"]
            meets = st["max_channel_nonnan"] >= strict_rows
            if nonempty > 0:
                recon["data_days_any_row"] += 1
            if meets:
                recon["days_meeting_threshold"] += 1
                strict_subj.add(sid)
            if d in f_days:
                if nonempty > 0:
                    recon["overlap_lax"] += 1
                    overlap_lax_subj.add(sid)
                if meets:
                    recon["overlap_strict"] += 1
                    overlap_strict_subj.add(sid)
                elif nonempty > 0:
                    recon["days_dropped_by_threshold"].append(
                        {"subject_id": sid, "day": d, "nonempty_rows": nonempty}
                    )
    recon["subjects_meeting_threshold"] = len(strict_subj)
    recon["subjects_overlap_lax"] = len(overlap_lax_subj)
    recon["subjects_overlap_strict"] = len(overlap_strict_subj)
    recon["n_days_dropped_by_threshold"] = len(recon["days_dropped_by_threshold"])

    integrity = verify_checksums(raw_dir)

    # --- privacy: keep participant-level detail local, publish aggregates ---
    _write_local_audit(subjects, recon, integrity, alignment, pro["days_per_subject"])
    # Public integrity view: aggregate counts only (no per-file md5/filenames).
    integrity_public = {k: v for k, v in integrity.items() if k != "files"}
    # Public PRO view: drop the per-subject day counts.
    pro_public = {k: v for k, v in pro.items() if k != "days_per_subject"}
    dropped = recon.pop("days_dropped_by_threshold")
    bands = {"<1%": 0, "1-5%": 0, "5-10%": 0, "10-20%": 0}
    for d in dropped:
        pct = 100.0 * d["nonempty_rows"] / MINUTES_PER_DAY
        if pct < 1:
            bands["<1%"] += 1
        elif pct < 5:
            bands["1-5%"] += 1
        elif pct < 10:
            bands["5-10%"] += 1
        else:
            bands["10-20%"] += 1
    recon["days_dropped_by_threshold_summary"] = {
        "total": len(dropped),
        "subjects_affected": len({d["subject_id"] for d in dropped}),
        "coverage_bands_pct": bands,
    }
    recon["detail_location"] = (
        "data/interim/phase1_participant_audit.json (local, gitignored)"
    )

    summary = {
        "n_subject_files": len(subjects),
        "total_sensor_rows": total_sensor_rows,
        "total_sensor_rows_all_nan": sum(s["n_rows_all_nan"] for s in subjects),
        "total_sensor_rows_with_data": sum(s["n_rows_with_data"] for s in subjects),
        "total_recorded_days": sum(a["recorded_days"] for a in alignment),
        "total_data_days": sum(a["data_days"] for a in alignment),
        "total_pro_rows": pro["n_rows"],
        "total_pro_subject_days": sum(a["pro_days"] for a in alignment),
        "fatigue_answers": fatigue_answers,
        "total_fatigue_subject_days": sum(a["fatigue_days"] for a in alignment),
        "total_fatigue_overlap_recorded": sum(a["fatigue_overlap_recorded"] for a in alignment),
        "total_fatigue_overlap_data": sum(a["fatigue_overlap_data"] for a in alignment),
        "total_fatigue_overlap_strict": sum(a["fatigue_overlap_strict"] for a in alignment),
        "days_meeting_completeness": recon["days_meeting_threshold"],
        "n_schema_variants": len(schema_variants),
        # Aggregate only: number of files deviating from the majority schema
        # (per-file names are participant-specific and stay in the local audit).
        "n_inconsistent_files": len(inconsistent_files),
        "checksums_all_verified": integrity["all_verified"],
        "n_checksum_mismatch": integrity["n_mismatch"],
    }

    return {
        "summary": summary,
        "integrity": integrity_public,
        "schema": {
            "majority_columns": list(majority_columns),
            "majority_count": majority_count,
            "variants": schema_variants,
        },
        "dataset_column_stats": column_stats,
        "zero_analysis": zero_analysis,
        "empty_blocks_summary": empty_blocks_summary,
        "coverage_reconciliation": recon,
        "pro": pro_public,
    }


# --- markdown report ---------------------------------------------------------
def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def render_markdown(profile: dict[str, Any]) -> str:
    """Render the profile as a human-readable markdown report."""
    s = profile["summary"]
    lines: list[str] = []
    add = lines.append

    add("# Phase 1 - Dataset Profiling Report")
    add("")
    add("Generated by `scripts/profile_dataset.py` from `data/raw`. Raw files are")
    add("never modified. No cleaning or feature engineering is performed.")
    add("")

    add("## 1. Summary")
    add("")
    add("| Metric | Value |")
    add("|---|---|")
    add(f"| Participant files | {s['n_subject_files']} |")
    add(f"| Total sensor rows | {s['total_sensor_rows']:,} |")
    add(f"| ... of which empty (all NaN except Timestamp) | {s['total_sensor_rows_all_nan']:,} |")
    add(f"| ... rows with real data | {s['total_sensor_rows_with_data']:,} |")
    add(f"| Recorded subject-days (any timestamp) | {s['total_recorded_days']:,} |")
    add(f"| Data subject-days (>=1 real measurement) | {s['total_data_days']:,} |")
    add(f"| PRO rows | {s['total_pro_rows']:,} |")
    add(f"| PRO subject-days (any question) | {s['total_pro_subject_days']:,} |")
    add(f"| Fatigue-score answers | {s['fatigue_answers']:,} |")
    add(f"| Fatigue-score subject-days | {s['total_fatigue_subject_days']:,} |")
    add(
        f"| Fatigue x sensor overlap (recorded days) | {s['total_fatigue_overlap_recorded']:,} |"
    )
    add(
        f"| Fatigue x sensor overlap (data days) | {s['total_fatigue_overlap_data']:,} |"
    )
    add(
        f"| Fatigue x sensor overlap (>=20% complete day, paper-aligned) | "
        f"{s['total_fatigue_overlap_strict']:,} |"
    )
    add(f"| Days meeting >=20% completeness (any channel) | {s['days_meeting_completeness']:,} |")
    add(f"| Distinct schema variants | {s['n_schema_variants']} |")
    add(
        f"| Zenodo MD5 checksums verified | {'YES' if s['checksums_all_verified'] else 'NO'}"
        f" (mismatches: {s['n_checksum_mismatch']}) |"
    )
    add("")

    add("## 2. Participant inventory (aggregate)")
    add("")
    add("> Per-participant details (pseudonymous ids, exact days, per-file rows) are "
        "deliberately **excluded** from this public report and kept only in the "
        "local, gitignored audit `data/interim/phase1_participant_audit.json`.")
    add("")
    add("| Quantity | Value |")
    add("|---|---:|")
    add(f"| Participant files | {s['n_subject_files']} |")
    add(f"| Total sensor rows | {s['total_sensor_rows']:,} |")
    add(f"| ... empty rows (all NaN except Timestamp) | {s['total_sensor_rows_all_nan']:,} |")
    add(f"| ... rows with real data | {s['total_sensor_rows_with_data']:,} |")
    add(f"| Recorded subject-days (any timestamp) | {s['total_recorded_days']:,} |")
    add(f"| Data subject-days (>=1 real measurement) | {s['total_data_days']:,} |")
    add("")

    add("## 3. Schema")
    add("")
    add(f"Majority schema ({profile['schema']['majority_count']} files):")
    add("")
    add("```text")
    add(", ".join(profile["schema"]["majority_columns"]))
    add("```")
    add("")
    if s["n_schema_variants"] > 1:
        add("Schema variants detected:")
        add("")
        for v in profile["schema"]["variants"]:
            add(f"- {v['n_files']} file(s): `{', '.join(v['columns'])}`")
        add("")
        add(f"Files deviating from the majority schema: **{s['n_inconsistent_files']}** "
            "(participant-specific filenames are kept in the local audit, not here).")
    else:
        add("All participant files share an identical schema.")
    add("")

    add("## 4. Dataset-level column statistics (sensor)")
    add("")
    add("| Column | Present in | Missing | Missing % | Min | Max |")
    add("|---|---:|---:|---:|---:|---:|")
    for c in profile["dataset_column_stats"]:
        add(
            f"| {c['name']} | {c['present_in_files']} | {c['n_missing']:,} | "
            f"{_fmt(c['pct_missing'])} | {_fmt(c['min_across_subjects'])} | "
            f"{_fmt(c['max_across_subjects'])} |"
        )
    add("")

    add("## 5. PRO questionnaire inventory")
    add("")
    pro = profile["pro"]
    add(f"- Rows: {pro['n_rows']:,}")
    add(f"- Participants: {pro['n_subjects']}")
    add(f"- Date range (month): {(pro['datetime_min'] or '')[:7]} -> "
        f"{(pro['datetime_max'] or '')[:7]}")
    add(f"- Unique calendar days (union): {pro['n_unique_days_union']}")
    add(f"- Total subject-days: {pro['total_subject_days']}")
    add(f"- Unparsed datetimes: {pro['n_unparsed_datetimes']}")
    add("")
    add("| Question | Answers | Range | Distribution |")
    add("|---|---:|---|---|")
    for q in pro["questions"]:
        if q["numeric_stats"]:
            nstats = q["numeric_stats"]
            rng = f"{_fmt(nstats['min'])}-{_fmt(nstats['max'])} (n={nstats['n_numeric']})"
            detail = str(nstats["distribution"])
        else:
            rng = "-"
            detail = str(q["choice_counts"])
        add(f"| {q['question'][:60]} | {q['n_answers']} | {rng} | {detail} |")
    add("")

    add("## 6. Sensor/PRO day alignment (aggregate)")
    add("")
    add("> Per-subject rows are deliberately excluded from this public report; the "
        "per-subject alignment table is kept in the local, gitignored audit "
        "(`data/interim/phase1_participant_audit.json`).")
    add("")
    add("| Quantity | Value |")
    add("|---|---:|")
    add(f"| Recorded subject-days (any timestamp) | {s['total_recorded_days']:,} |")
    add(f"| Data subject-days (>=1 real measurement) | {s['total_data_days']:,} |")
    add(f"| PRO subject-days (any question) | {s['total_pro_subject_days']:,} |")
    add(f"| Fatigue-score subject-days | {s['total_fatigue_subject_days']:,} |")
    add(f"| Fatigue x recorded overlap | {s['total_fatigue_overlap_recorded']:,} |")
    add(f"| Fatigue x data overlap (lax) | {s['total_fatigue_overlap_data']:,} |")
    add(f"| Fatigue x >=20% overlap (paper-aligned) | {s['total_fatigue_overlap_strict']:,} |")
    add("")

    add("## 7. Download integrity (Zenodo MD5)")
    add("")
    integ = profile["integrity"]
    add(f"- Files checked: {integ['n_files_checked']}")
    add(f"- MD5 match: {integ['n_match']} | mismatch: {integ['n_mismatch']} | "
        f"no official checksum: {integ['n_no_official']}")
    add(f"- **All 29 files verified against the official Zenodo checksums: "
        f"{'YES' if integ['all_verified'] else 'NO'}**")
    add("")

    add("## 8. Zero-value analysis (zeros among non-NaN entries)")
    add("")
    add("| Channel | Non-NaN | Zeros | Zero % |")
    add("|---|---:|---:|---:|")
    for z in profile["zero_analysis"]:
        add(f"| {z['name']} | {z['n_nonnan']:,} | {z['n_zero']:,} | {_fmt(z['pct_zero'])} |")
    add("")
    add("Zeros are NOT treated as blanket missing. `Steps = 0` is a valid "
        "measurement (no stepping in that minute); the near-zero zero rates in "
        "`HR`, `HRV`, `RESP`, `BloodPerfusion` and `BloodPulseWave` are "
        "physiologically implausible and are flagged as suspected sensor "
        "artifacts for Phase 2 handling.")
    add("")

    add("## 9. Empty-row (non-wear) block structure")
    add("")
    eb = profile["empty_blocks_summary"]
    add(f"- Fully-empty contiguous blocks: {eb['n_blocks']:,}")
    add(f"- Total empty rows: {eb['total_empty_rows']:,}")
    add(f"- Block length (min): min={eb['min']} median={_fmt(eb['median'])} "
        f"p90={_fmt(eb['p90'])} max={eb['max']}")
    add(f"- Blocks >= 60 min: {eb['n_blocks_ge_60min']:,} "
        f"({_fmt(100.0 * eb['n_blocks_ge_60min'] / eb['n_blocks'])}% of blocks)")
    add("")
    add("Empty rows occur as long contiguous runs, consistent with periods when "
        "the device was not worn (e.g. charging). The archive contains **no wear "
        "flag**, so these are **presumed** (not confirmed) non-wear periods.")
    add("")

    add("## 10. Coverage reconciliation (416 vs paper's 405)")
    add("")
    r = profile["coverage_reconciliation"]
    add(f"- Rule: a day is kept if at least one channel has >= "
        f"{r['strict_threshold_rows']} non-missing samples "
        f"(= >= {int(r['completeness_threshold'] * 100)}% of {r['minutes_per_day']} minutes).")
    add("")
    add("| Definition | Days | Subjects |")
    add("|---|---:|---:|")
    add(f"| Sensor data days (>=1 non-empty row) | {r['data_days_any_row']:,} | — |")
    add(f"| Days meeting >=20% completeness (any channel) | "
        f"{r['days_meeting_threshold']:,} | {r['subjects_meeting_threshold']} |")
    add(f"| Fatigue x data overlap (lax) | {r['overlap_lax']:,} | "
        f"{r['subjects_overlap_lax']} |")
    add(f"| Fatigue x data overlap (>=20%, paper-aligned) | {r['overlap_strict']:,} | "
        f"{r['subjects_overlap_strict']} |")
    add("")
    add(f"Days dropped by the >=20% filter (fatigue answered, some data): "
        f"{r['n_days_dropped_by_threshold']}")
    add("")
    dsum = r.get("days_dropped_by_threshold_summary")
    if dsum:
        add(f"- Affected participants: {dsum['subjects_affected']}")
        add(f"- Dropped-day coverage bands (share of the {r['minutes_per_day']}-min day): "
            f"{dsum['coverage_bands_pct']}")
        add("")
        add("Per-participant day-level detail is kept locally in "
            "`data/interim/phase1_participant_audit.json` (gitignored); only "
            "aggregate statistics are published.")
        add("")

    add("## 11. Repeated same-day assessments and response timing")
    add("")
    ra = profile["pro"]["repeated_assessments"]
    add(f"- Fatigue answers: {ra['answers']} over {ra['unique_subject_days']} subject-days")
    add(f"- Subject-days with >1 answer: {ra['days_with_multiple']} "
        f"(max {ra['max_answers_in_a_day']} answers in one day)")
    add(f"- Subject-days with **conflicting** values: {ra['days_with_conflicting_values']}")
    add(f"- Answers-per-day distribution: {ra['answer_count_distribution']}")
    rh = profile["pro"]["response_hour"]
    if rh:
        add(f"- Response hour: min={rh['min']} median={_fmt(rh['median'])} max={rh['max']}")
    add("")

    return "\n".join(lines) + "\n"
