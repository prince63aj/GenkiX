"""Exploratory next-calendar-day Q1 forecasts for unseen participants."""
import json
import time

import numpy as np
import pandas as pd

from ..config import INTERIM_DIR, REPORTS_DIR
from ..data.preprocess import TZ_OFFSET_HOURS, _process_peak_rss_mb, build_target_day_table
from ..data.temporal import KEY, development_rows
from .advanced import domain_feature_subset, oof_predict
from .classification import development_folds
from .optimization import summarize
from .preprocessing import N_FOLDS

OUTPUT = INTERIM_DIR / "phase10_forecast_oof.parquet"
REPORT = REPORTS_DIR / "phase10_forecast_report"
DAY = pd.Timedelta(days=1)


def calendar_pairs(pro):
    """Form exact within-person D to D+1 pairs before applying sensor eligibility."""
    valid = pro.loc[pro.Q1_value.between(1, 10)]
    daily = build_target_day_table(valid, "Q1")
    if not daily.tz.isin(TZ_OFFSET_HOURS).all() or not daily.cutoff_local.dt.normalize().eq(daily.day).all():
        raise ValueError("Invalid local assessment day")
    targets = daily[KEY + ["cutoff_local", "value"]].rename(
        columns={"day": "target_day", "cutoff_local": "target_time", "value": "y_true"})
    daily = daily.rename(columns={"value": "persistence"})
    daily["target_day"] = daily.day + DAY
    pairs = daily.merge(targets, on=["SubjectID", "target_day"], validate="one_to_one")
    return daily, pairs


def align_origins(base, daily, pairs, folds):
    """Return only origin indices and metadata, independent of model representation."""
    origins = base[KEY + ["window_minutes", "tz_offset_hours"]].reset_index(drop=True)
    origins["position"] = np.arange(len(origins))
    verified = origins.merge(daily, on=KEY, validate="one_to_one", suffixes=("", "_q1"))
    cutoff = verified.day + pd.to_timedelta(verified.window_minutes * 60, unit="s")
    if (len(verified) != len(base) or not cutoff.eq(verified.cutoff_utc).all()
            or not verified.tz_offset_hours.eq(verified.tz_offset_hours_q1).all()):
        raise ValueError("Origin features must match the last valid Q1 cutoff")
    rows = origins[KEY + ["position"]].merge(pairs, on=KEY, validate="one_to_one")
    rows["fold"] = rows.SubjectID.map(folds)
    if (rows.fold.isna().any() or not rows.target_time.dt.normalize().eq(rows.day + DAY).all()
            or not rows.cutoff_utc.le(rows.cutoff_local).all()
            or not rows.cutoff_local.lt(rows.target_time).all()):
        raise ValueError("Invalid participant or forecast horizon")
    return rows


def fold_support(rows):
    support = []
    for k in range(N_FOLDS):
        train = rows[rows.fold != k]
        valid = rows[rows.fold == k]
        if set(train.SubjectID) & set(valid.SubjectID):
            raise ValueError("Participant crosses forecast folds")
        singleton = valid.SubjectID.nunique() == 1
        support.append(dict(train_people=train.SubjectID.nunique(), valid_people=valid.SubjectID.nunique(),
                            train_rows=None if singleton else len(train),
                            valid_rows=None if singleton else len(valid)))
    feasible = all(s["valid_people"] and s["train_people"] >= 2
                   for s in support) and rows.y_true.nunique() >= 2
    return support, feasible


def audit():
    folds = development_folds()
    pro = pd.read_parquet(INTERIM_DIR / "pro_clean.parquet",
                          columns=["SubjectID", "DateTime", "local_date", "question", "tz", "Q1_value"],
                          filters=[("SubjectID", "in", list(folds)), ("question", "==", "Q1")])
    daily, pairs = calendar_pairs(pro)
    base = development_rows()
    rows = align_origins(base, daily, pairs, folds)
    columns = domain_feature_subset(base.columns)
    if len(columns) != 36:
        raise ValueError("Expected Phase 7 domain predictors")
    X = base[columns].iloc[rows.position].reset_index(drop=True)
    support, feasible = fold_support(rows)
    info = dict(responses=len(pro), invalid_answers=int((~pro.Q1_value.between(1, 10).fillna(False)).sum()),
                valid_days=len(daily), consecutive_pairs=len(pairs), paired_people=pairs.SubjectID.nunique(),
                development_people=len(folds), eligible_origins=len(base),
                no_next_label=len(base) - len(rows), pairs_without_origin_features=len(pairs) - len(rows),
                evaluated_pairs=len(rows), people=rows.SubjectID.nunique(), folds=support, feasible=bool(feasible),
                predictors=len(columns), missing_cells=int(X.isna().sum().sum()),
                feature_cells=int(X.size), missing_by_feature=X.isna().sum().to_dict(),
                rows_with_missing=int(X.isna().any(axis=1).sum()))
    if len(rows):
        hours = (rows.target_time - rows.target_day).dt.total_seconds() / 3600
        info["local_hours_min_median_max"] = [round(float(x), 2) for x in (hours.min(), hours.median(), hours.max())]
    return X, rows, info


def forecast(X, rows):
    y, groups, folds = (rows[c].to_numpy() for c in ("y_true", "SubjectID", "fold"))
    mean, median = np.empty(len(y)), np.empty(len(y))
    for k in range(N_FOLDS):
        train = y[folds != k]
        mean[folds == k], median[folds == k] = train.mean(), np.median(train)
    pred = {"dummy_mean": mean, "persistence": rows.persistence.to_numpy()}
    for model in ("ridge", "extra_trees"):
        pred[model] = oof_predict(model, X, y, folds)[0]
    if not np.isfinite(np.column_stack([y, median, *pred.values()])).all():
        raise ValueError("Incomplete paired forecasts")
    metrics = summarize(y, groups, median, pred)
    saved = rows[KEY + ["cutoff_local", "cutoff_utc", "target_day", "target_time", "fold", "y_true"]]
    return saved.assign(dummy_median=median, **pred), metrics


def markdown(r):
    a = r["audit"]
    lines = ["# Phase 10 — Exploratory next-day Q1 forecasting", "",
             "Forecast immediately before local midnight ending D. The target is the same person's "
             "last valid Q1 on D+1. Missing days are never bridged. The horizon is one calendar "
             "day ahead, not a fixed 24 hours. Local clock hours can differ from elapsed time at DST.",
             "", "Origin sensors stop at the conservative UTC cutoff of D's last valid Q1. "
             "Sensor timezones remain unverified. D+1 sensor availability is irrelevant. "
             "The cohort requires observed origin Q1 and adequate sensors, so findings apply only "
             "to reporting days with follow-up. Persistence alone uses D's known score at inference.",
             "", "## Development support", "",
             f"- {a['responses']} Q1 responses, {a['invalid_answers']} invalid, {a['valid_days']} valid person-days.",
             f"- {a['consecutive_pairs']} consecutive pairs from {a['paired_people']} people before sensor filtering. "
             f"{a['pairs_without_origin_features']} pairs lacked eligible origin features.",
             f"- {a['eligible_origins']} eligible origins, {a['no_next_label']} without a next-day label "
             "(including possible end of observation).",
             f"- {a['evaluated_pairs']} aligned pairs from {a['people']} of {a['development_people']} people.",
             f"- {a['missing_cells']} of {a['feature_cells']} predictor cells missing across "
             f"{a['rows_with_missing']} incomplete rows. Per-feature counts are in JSON.",
             "", "| Fold | Training people | Validation people | Training pairs | Validation pairs |",
             "|---|---:|---:|---:|---:|"]
    for k, f in enumerate(a["folds"]):
        train = f["train_rows"] if f["train_rows"] is not None else "withheld"
        valid = f["valid_rows"] if f["valid_rows"] is not None else "withheld"
        lines.append(f"| {k} | {f['train_people']} | {f['valid_people']} | {train} | {valid} |")
    lines += ["", "Exploratory fitting requires validation support in every frozen fold, at least "
              "two training participants per fold and variation in the pooled target. "
              "Single-person validation folds cannot establish stable fold-level performance. "
              "Their pair counts are withheld for privacy."]
    if a["feasible"]:
        lines += ["", f"Local target hours after midnight (min, median, max) = {a['local_hours_min_median_max']}.",
                  "", "## Paired out-of-fold evaluation", "",
                  "Mean and median use training targets only. Ridge (alpha 100) and ExtraTrees "
                  "(300 trees, depth 4, minimum leaf 5) use 36 fixed domain predictors. "
                  "Median imputation, constant removal and Ridge scaling fit within each training fold. "
                  "All methods use identical pairs. Validation participants are unseen. This design "
                  "does not simulate deployment across a single global chronological split.",
                  "", "| Method | Participant MAE | Participant RMSE | Pooled RMSE | Pooled R² | Gain vs median | 95% interval |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for name, m in r["metrics"].items():
            lines.append(f"| {name} | {m['participant_macro_mae']} | {m['participant_macro_rmse']} | "
                         f"{m['pooled_rmse']} | {m['pooled_r2']} | {m['improvement']} | {m['ci95']} |")
        lines += ["", "Positive gain means lower participant-macro MAE. Percentile intervals resample "
                  "paired participant errors 5,000 times (seed 42), keeping overlapping days together. "
                  "They condition on fitted forecasts and omit refitting uncertainty and prior exploration bias."]
    else:
        lines += ["", "Insufficient grouped support or target variation. No models fitted."]
    lines += ["", f"Runtime {r['seconds']} s. Peak process RSS {r['peak_rss_mb']} MB."]
    return "\n".join(lines) + "\n"


def run_forecast():
    start = time.perf_counter()
    X, rows, info = audit()
    report = {"audit": info}
    if info["feasible"]:
        predictions, report["metrics"] = forecast(X, rows)
        predictions.to_parquet(OUTPUT, index=False)
    report.update(seconds=round(time.perf_counter() - start, 2), peak_rss_mb=_process_peak_rss_mb())
    REPORT.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    REPORT.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    return report
