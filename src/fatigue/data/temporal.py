"""Phase 7.2: deterministic sensor-only extension for frozen development rows."""
import hashlib
import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..config import INTERIM_DIR, REPORTS_DIR
from .features import (FEATURE_PARQUET, PRIMARY_COVERAGE, REDUNDANCY_THRESHOLD,
                       SENSOR_CLEAN_DIR, TARGET_COLUMN, predictor_columns)
from .preprocess import _process_peak_rss_mb

CHANNELS = ["HR", "HRV", "RESP", "SkinTemperature", "ActivityCounts"]
KEY = ["SubjectID", "day"]
SPLITS = INTERIM_DIR / "phase5_splits"
OUTPUT = INTERIM_DIR / "phase7_2_temporal_dev.parquet"
REPORT = REPORTS_DIR / "phase7_2_temporal_report"
FOLD_HASH = "81ecfcb74dc1d95a39771ca9ccbae55e"
DAY = pd.Timedelta(days=1)


def development_rows():
    """Validate the frozen manifest before reading any sensor or predictor data."""
    manifest = json.loads((SPLITS / "participant_splits.json").read_text(encoding="utf-8"))
    splits = pd.read_parquet(SPLITS / "assessment_splits.parquet")
    dev = splits.loc[splits.split == "dev"]
    ids = manifest["dev"]
    folds = {int(k): v for k, v in manifest["fold_of_participant"].items()}
    if not (manifest["frozen"] and len(dev) == 318 and len(ids) == 22
            and len(splits) == 389 and not splits.duplicated(KEY).any()
            and set(dev.SubjectID) == set(ids) == set(folds)
            and set(splits.loc[splits.split == "holdout", "SubjectID"]) == set(manifest["holdout"])
            and not set(ids).intersection(manifest["holdout"])
            and dev.SubjectID.map(folds).equals(dev.fold)
            and hashlib.md5(splits.fold.to_numpy().tobytes()).hexdigest() == FOLD_HASH):
        raise ValueError("Frozen Phase 5 assignments do not match")
    columns = [c for c in pq.read_schema(FEATURE_PARQUET).names if c != TARGET_COLUMN]
    base = pd.read_parquet(FEATURE_PARQUET, columns=columns, filters=[("SubjectID", "in", ids)])
    if not (base[KEY].equals(dev[KEY].reset_index(drop=True)) and base.basis.eq("utc").all()
            and len(predictor_columns(base)) == 128):
        raise ValueError("Phase 4 development keys, basis or schema changed")
    return base


def window_features(today, history):
    """Minute grids end at the inclusive cutoff. History is D-1, D-2, D-3."""
    recent = today[-180:]
    last = recent[-60:]
    prior = recent[-120:-60]
    observed = np.isfinite(recent)
    valid = np.flatnonzero(observed.any(axis=1))
    rec = {
        "selected_missing_1h": 1 - np.isfinite(last).mean(),
        "longest_gap_3h_min": int(np.diff(np.r_[-1, valid, len(recent)]).max() - 1),
        "last_seen_3h_min": len(recent) - 1 - valid[-1] if valid.size else np.nan,
        "previous_day_coverage": history[0][1],
        "history_streak_days": next((i for i, (_, cov) in enumerate(history)
                                     if cov < PRIMARY_COVERAGE), 3),
    }
    for j, c in enumerate(CHANNELS):
        x = np.flatnonzero(observed[:, j])
        a, b = last[:, j], prior[:, j]
        enough = np.isfinite(a).sum() >= 30
        if c in ("HR", "HRV", "RESP"):
            rec[c + "_coverage_3h"] = len(x) / len(recent)
        rec[c + "_std_1h"] = np.nanstd(a, ddof=1) if enough else np.nan
        rec[c + "_delta_1h"] = (np.nanmean(a) - np.nanmean(b)
                                if enough and np.isfinite(b).sum() >= 30 else np.nan)
        slope = np.nan
        if len(x) >= 90 and x[-1] - x[0] >= 90:
            # Positions on the complete minute grid preserve elapsed time across gaps.
            hours = (x - x.mean()) / 60
            slope = hours @ recent[x, j] / (hours @ hours)
        rec[c + "_slope_3h"] = slope
        means = np.array([m[j] for m, _ in history])
        rec[c + "_prev_day_mean"] = means[0]
        current = today[:, j]
        rec[c + "_dev_3d"] = (np.nanmean(current) - means.mean()
                              if np.isfinite(means).all() and np.isfinite(current).mean()
                              >= PRIMARY_COVERAGE else np.nan)
    return rec


def participant_features(sensor, assessments):
    sid = assessments.SubjectID.iloc[0]
    if not (sensor.SubjectID.eq(sid).all() and assessments.SubjectID.eq(sid).all()):
        raise ValueError("Mixed participants")
    data = sensor.set_index("Timestamp")[CHANNELS].astype(float)
    if not data.index.is_unique:
        raise ValueError("Duplicate sensor timestamps")
    if not data.index.equals(data.index.floor("min")):
        raise ValueError("Expected minute-aligned sensor data")
    data = data.where(np.isfinite(data))
    cache = {}
    rows = []
    for row in assessments.itertuples(index=False):
        day = pd.Timestamp(row.day)
        # Reuse Phase 4's exact UTC cutoff offset, never the local answer hour.
        if not 0 <= row.window_minutes < 1440:
            raise ValueError("Invalid assessment offset")
        current = data.reindex(pd.date_range(day, periods=int(row.window_minutes) + 1,
                                             freq="min")).to_numpy()
        history = []
        for lag in (1, 2, 3):
            date = day - lag * DAY
            if date not in cache:
                block = data.reindex(pd.date_range(date, periods=1440, freq="min"))
                means = block.mean().where(block.count() >= 1440 * PRIMARY_COVERAGE)
                cache[date] = means.to_numpy(), block.notna().any(axis=1).mean()
            history.append(cache[date])
        rows.append(window_features(current, history))
    return pd.DataFrame(rows, index=assessments.index)


def build_temporal(base):
    parts = []
    for sid, group in base.groupby("SubjectID", sort=False):
        sensor = pd.read_parquet(SENSOR_CLEAN_DIR / f"subjectID_{sid}.parquet",
                                 columns=["Timestamp", "SubjectID", *CHANNELS])
        parts.append(participant_features(sensor, group[KEY + ["window_minutes"]]))
        del sensor
    extra = pd.concat(parts).loc[base.index]
    if len(extra.columns) != 33 or set(extra).intersection(base) or np.isinf(extra).any().any():
        raise ValueError("Unexpected temporal schema or nonfinite results")
    return extra


def summarize(base, extra):
    old = predictor_columns(base)
    combined = pd.concat([base[old], extra], axis=1)
    corr = combined.corr(method="spearman", min_periods=30)
    pairs = {}
    for i, name in enumerate(extra):
        for other, rho in corr[name].iloc[:len(old) + i].items():
            if abs(rho) >= REDUNDANCY_THRESHOLD:
                pairs[f"{name} / {other}"] = round(float(rho), 4)
    prev = extra.filter(regex="_prev_day_mean$").notna()
    personal = extra.filter(regex="_dev_3d$").notna()
    recent = extra.filter(regex="_(std_1h|delta_1h|slope_3h)$").notna().any(axis=1)
    cold = ~prev.any(axis=1)
    return {
        "assessments": len(base), "participants": base.SubjectID.nunique(),
        "existing": len(old), "added": len(extra.columns), "total": len(combined.columns),
        "fold_hash": FOLD_HASH, "missing_fraction": round(float(extra.isna().to_numpy().mean()), 5),
        "missing_counts": extra.isna().sum().to_dict(),
        "availability_counts": {
            "previous_day_any": int(prev.any(axis=1).sum()),
            "previous_day_all": int(prev.all(axis=1).sum()),
            "personal_any": int(personal.any(axis=1).sum()),
            "personal_all": int(personal.all(axis=1).sum()),
            "no_personal_baseline": int((~personal.any(axis=1)).sum()),
            "cold_start": int(cold.sum()), "cold_start_with_recent_signal": int((cold & recent).sum()),
            "recent_signal": int(recent.sum()),
        },
        "high_spearman_pairs": pairs,
    }


def run_temporal():
    start = time.perf_counter()
    base = development_rows()
    extra = build_temporal(base)
    report = summarize(base, extra)
    pd.concat([base[KEY], extra], axis=1).to_parquet(OUTPUT, index=False)
    report.update(runtime_seconds=round(time.perf_counter() - start, 3),
                  peak_rss_mb=_process_peak_rss_mb())
    lines = [
        "# Phase 7.2 — Temporal features (development only)", "",
        f"{len(base)} assessments, {report['participants']} participants, "
        f"{report['existing']} original + {report['added']} new = {report['total']} predictors.",
        f"New cells missing: {report['missing_fraction']:.2%}. Frozen fold hash `{FOLD_HASH}`.",
        f"Build and analysis: {report['runtime_seconds']} s, peak process RSS {report['peak_rss_mb']} MB.",
        "", "## History and cold start", "",
        "Counts refer to assessments. Cold start means no qualifying previous-day channel. "
        "Recent signal means at least one usable rolling SD, slope or change. "
        "Recent features can work without history. Personal deviations require three consecutive "
        "prior days and current coverage. Availability does not establish predictive utility.", "",
        *[f"- {k} = {v}" for k, v in report["availability_counts"].items()],
        "", "## Redundancy", "",
        "Absolute Spearman correlation ≥ 0.95 with at least 30 shared observations, "
        "including comparisons to Phase 4. Gap duration describes contiguous outages, "
        "unlike row counts. No supervised selection or imputation.", "",
        *([f"- {k} = {v}" for k, v in report["high_spearman_pairs"].items()] or ["None."]),
        "", "## Missingness by feature", "", "| Predictor | Missing | Fraction |", "|---|---:|---:|",
        *[f"| {k} | {v} | {v / len(base):.1%} |" for k, v in report["missing_counts"].items()],
        "", "Sensor UTC alignment remains unverified. See the [data dictionary](../docs/DATA_DICTIONARY.md) "
        "for coverage rules and unit limitations.",
    ]
    REPORT.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    REPORT.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
