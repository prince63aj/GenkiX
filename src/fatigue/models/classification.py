"""Phase 8: genuine questionnaire classes, development-only grouped predictions."""
import json
import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

from ..config import INTERIM_DIR, RANDOM_STATE, REPORTS_DIR
from ..data.features import (PRIMARY_COVERAGE, SENSOR_CLEAN_DIR, _assessment_feature_row,
                             predictor_columns)
from ..data.preprocess import (CONTINUOUS_CHANNELS, Q3Q4_SCALE, _process_peak_rss_mb,
                               align_sensor_to_assessments, build_target_day_table)
from ..data.temporal import KEY, participant_features
from .preprocessing import (ASSESSMENT_SPLIT_PARQUET, N_FOLDS, PARTICIPANT_SPLIT_JSON,
                            make_pipelines)

CLASSES = {"Q2": ["Better", "Same", "Worse"], "Q3": list(Q3Q4_SCALE), "Q4": list(Q3Q4_SCALE)}
OUTPUT = INTERIM_DIR / "phase8_predictions.parquet"
REPORT = REPORTS_DIR / "phase8_classification_report"


def development_folds():
    manifest = json.loads(PARTICIPANT_SPLIT_JSON.read_text(encoding="utf-8"))
    folds = {int(k): v for k, v in manifest["fold_of_participant"].items()}
    frozen = pd.read_parquet(ASSESSMENT_SPLIT_PARQUET, columns=["SubjectID", "fold"],
                             filters=[("split", "==", "dev")])
    if not (manifest["frozen"] and len(folds) == 22 and len(frozen) == 318
            and set(folds) == set(manifest["dev"]) == set(frozen.SubjectID)
            and set(folds.values()) == set(range(N_FOLDS))
            and frozen.SubjectID.map(folds).equals(frozen.fold)):
        raise ValueError("Inconsistent frozen development assignments")
    return folds


def sensor_features(sensor, assessments):
    """One participant, possibly several different cutoffs on the same day."""
    coverage = align_sensor_to_assessments(sensor, assessments)
    eligible = assessments.loc[coverage.pre_assessment_coverage >= PRIMARY_COVERAGE]
    if eligible.empty:
        return pd.DataFrame()
    ts = sensor.Timestamp.to_numpy()
    days = sensor.Timestamp.dt.normalize().to_numpy()
    channels = {c: sensor[c].to_numpy(dtype=float) for c in CONTINUOUS_CHANNELS}
    activity = sensor.ActivityClass.to_numpy(dtype=float)
    base = pd.DataFrame([
        _assessment_feature_row(ts, days, channels, activity, row, include_q1=False)
        for _, row in eligible.iterrows()
    ], index=eligible.index)
    return pd.concat([base[predictor_columns(base)], participant_features(sensor, base)], axis=1)


def counts(values, labels):
    return values.value_counts().reindex(labels, fill_value=0).astype(int).tolist()


def build_data(folds):
    pro = pd.read_parquet(INTERIM_DIR / "pro_clean.parquet",
                          filters=[("SubjectID", "in", list(folds)), ("question", "in", list(CLASSES))],
                          columns=["SubjectID", "question", "DateTime", "local_date", "tz", "PROanswer_choice"])
    audit, tables = {}, []
    for q, labels in CLASSES.items():
        raw = pro.loc[pro.question == q, "PROanswer_choice"]
        days = build_target_day_table(pro, q)
        valid = days[days.value.isin(labels)]
        audit[q] = dict(labels=labels, responses=len(raw), raw_counts=counts(raw, labels),
                        days=len(days), valid_days=len(valid), valid_counts=counts(valid.value, labels))
        tables.append(valid.assign(question=q))
    rows = pd.concat(tables, ignore_index=True)
    pieces = []
    for sid, group in rows.groupby("SubjectID"):
        sensor = pd.read_parquet(SENSOR_CLEAN_DIR / f"subjectID_{sid}.parquet")
        pieces.append(sensor_features(sensor, group))
        del sensor
    X = pd.concat(pieces).sort_index() if pieces else pd.DataFrame()
    meta = rows.loc[X.index, KEY + ["question", "value", "cutoff_utc"]].copy()
    meta["fold"] = meta.SubjectID.map(folds)
    if (len(X) and len(X.columns) != 161) or meta.duplicated(KEY + ["question"]).any() or meta.fold.isna().any():
        raise ValueError("Unexpected features or assessment assignments")
    return X, meta, audit


def support(rows, labels):
    train, valid = [], []
    for k in range(N_FOLDS):
        train.append(counts(rows.loc[rows.fold != k, "value"], labels))
        valid.append(counts(rows.loc[rows.fold == k, "value"], labels))
    reason = None
    if any(sum(v) == 0 for v in valid):
        reason = "No eligible validation observations in at least one frozen fold."
    elif any(np.count_nonzero(t) < 2 for t in train):
        reason = "Fewer than two classes in a training fold."
    return dict(eligible=len(rows), participants=rows.SubjectID.nunique(),
                eligible_counts=counts(rows.value, labels),
                class_participants=rows.groupby("value").SubjectID.nunique().reindex(labels, fill_value=0).tolist(),
                train_counts=train, validation_counts=valid,
                absent_train=[label for label, n in zip(labels, np.min(train, axis=0)) if not n],
                absent_validation=[label for label, n in zip(labels, np.min(valid, axis=0)) if not n],
                skipped=reason)


def classifiers():
    tree = dict(n_estimators=100, max_depth=6, min_samples_leaf=5, max_features="sqrt",
                class_weight="balanced", n_jobs=1, random_state=RANDOM_STATE)
    return {"DummyClassifier": DummyClassifier(strategy="most_frequent"),
            "LogisticRegression": LogisticRegression(alpha=10, class_weight="balanced", max_iter=1500),
            "RandomForest": RandomForestClassifier(**tree),
            "ExtraTrees": ExtraTreesClassifier(**tree)}


def metrics(q, rows, pred):
    y = rows.value.to_numpy()
    labels = CLASSES[q]
    result = dict(balanced_accuracy=round(float(balanced_accuracy_score(y, pred)), 4),
                  macro_f1=round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
                  participant_macro_accuracy=round(float(pd.Series(y == pred).groupby(
                      rows.SubjectID.to_numpy()).mean().mean()), 4),
                  confusion=confusion_matrix(y, pred, labels=labels).tolist())
    if q != "Q2":
        result["ordinal_mae"] = round(float(np.mean([abs(Q3Q4_SCALE[a] - Q3Q4_SCALE[b])
                                                     for a, b in zip(y, pred)])), 4)
    return result


def evaluate(X, rows, q):
    if rows.groupby("SubjectID").fold.nunique().max() != 1:
        raise ValueError("Participant crosses folds")
    scores = {}
    for name, model in classifiers().items():
        pred = np.full(len(rows), None, dtype=object)
        for k in range(N_FOLDS):
            test = rows.fold.to_numpy() == k
            mode = "linear" if name == "LogisticRegression" else "tree"
            pipe = make_pipeline(make_pipelines()[mode], model)
            pipe.fit(X.loc[~test], rows.value.loc[~test])
            pred[test] = pipe.predict(X.loc[test])
        scores[name] = metrics(q, rows, pred)
        rows[name] = pred
    return scores


def markdown(report):
    lines = ["# Phase 8 — Grouped fatigue classification", "",
             "Development only. Each question uses its last daily answer and own conservative UTC cutoff. "
             "Invalid final answers are excluded. At least 20% pre-assessment coverage is required. "
             "All 161 predictors are rebuilt at that cutoff. Absolute sensor clock alignment remains uncertain.",
             "", "Five frozen participant folds. Training-only median imputation and constant removal, "
             "plus scaling for logistic regression (alpha=10). Most-frequent dummy. Learned models use "
             "balanced class weights. Forests use 100 trees, depth 6, minimum leaf 5, sqrt features, seed 42.",
             "", "Metrics pool out-of-fold predictions except participant accuracy, which weights people equally. "
             "Ordinal MAE counts steps from Never (0) to Always (4). Matrix rows are actual and columns predicted. "
             "Missing validation classes prevent fold-specific recall. Rare-class estimates are exploratory. "
             "Raw class counts omit unanswered items. Fold counts follow frozen fold order 0–4.",
             "", f"Runtime {report['seconds']} s, peak process RSS {report['peak_rss_mb']} MB."]
    for q, a in report["targets"].items():
        lines += ["", f"## {q} — " + {"Q2": "Daily change", "Q3": "Physical exhaustion",
                                     "Q4": "Mental exhaustion"}[q], "",
                  f"{a['responses']} responses → {a['days']} days → {a['valid_days']} valid days → "
                  f"{a['eligible']} eligible days from {a['participants']} participants.", "",
                  "| Class | Raw | Valid days | Eligible | People | Train by fold | Validation by fold |",
                  "|---|---:|---:|---:|---:|---|---|"]
        for i, label in enumerate(a["labels"]):
            lines.append(f"| {label} | {a['raw_counts'][i]} | {a['valid_counts'][i]} | "
                         f"{a['eligible_counts'][i]} | {a['class_participants'][i]} | "
                         f"{[v[i] for v in a['train_counts']]} | {[v[i] for v in a['validation_counts']]} |")
        if "Always" in a["labels"]:
            people = a["class_participants"][a["labels"].index("Always")]
            lines += ["", f"Always has support from {people} participants. "
                      "This is insufficient for reliable participant-level generalization of that class."]
        for part in ("train", "validation"):
            if a["absent_" + part]:
                lines += ["", f"Absent in at least one {part} fold — " + ", ".join(a["absent_" + part])]
        if a["skipped"]:
            lines += ["", a["skipped"]]
            continue
        lines += ["", "| Model | Balanced accuracy | Macro-F1 | Participant accuracy | Ordinal MAE |",
                  "|---|---:|---:|---:|---:|"]
        for name, m in a["models"].items():
            lines.append(f"| {name} | {m['balanced_accuracy']} | {m['macro_f1']} | "
                         f"{m['participant_macro_accuracy']} | {m.get('ordinal_mae', '—')} |")
        lines += ["", "Confusion matrices in the class order above", ""]
        lines.extend(f"- {name} `{m['confusion']}`" for name, m in a["models"].items())
    return "\n".join(lines) + "\n"


def run_classification():
    start = time.perf_counter()
    X, meta, audit = build_data(development_folds())
    predictions = []
    for q, a in audit.items():
        rows = meta.loc[meta.question == q].copy()
        a.update(support(rows, a["labels"]))
        if not a["skipped"]:
            a["models"] = evaluate(X.loc[rows.index], rows, q)
            predictions.append(rows)
    if predictions:
        pd.concat(predictions).to_parquet(OUTPUT, index=False)
    report = dict(targets=audit, predictors=X.shape[1], seconds=round(time.perf_counter() - start, 2),
                  peak_rss_mb=_process_peak_rss_mb())
    REPORT.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    REPORT.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    return report
