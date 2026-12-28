"""Phase 11. Validation explanations for fixed Phase 7 Q1 models."""
import json
import time

import numpy as np
import pandas as pd

from ..config import FIGURES_DIR, INTERIM_DIR, RANDOM_STATE, REPORTS_DIR
from ..data.features import predictor_columns
from ..data.preprocess import CONTINUOUS_CHANNELS, _process_peak_rss_mb
from ..data.temporal import KEY, development_rows
from ..models.advanced import make_model
from ..models.baselines import participant_macro_metrics, regression_metrics
from ..models.classification import development_folds
from ..models.optimization import participant_weights
from ..models.preprocessing import N_FOLDS

REPORT = REPORTS_DIR / "phase11_explainability_report"
PRIVATE = INTERIM_DIR / "phase11_local_explanations.parquet"
MODELS = ("ridge", "extra_trees")
PROBES = ("HR_mean", "SkinTemperature_mean")
QUANTILES = [10, 25, 50, 75, 90]
REPEATS = 5
CAUTION = ("Exploratory model behavior only. Neither causal effects nor personal advice. "
           "Correlated summaries can substitute for each other. Permutations and one-variable "
           "changes can create implausible combinations. Group shuffling preserves relationships "
           "within a channel but breaks relationships across groups.")


def feature_groups(columns):
    """Partition the reference predictors by channel, timing and data quality."""
    groups = {}
    for col in columns:
        prefix = col.split("_")[0]
        if prefix in CONTINUOUS_CHANNELS or prefix == "ActivityClass":
            group = prefix
        else:
            group = "timing" if col.startswith("assessment_") or col == "window_minutes" else "coverage"
        groups.setdefault(group, []).append(col)
    return groups


def permutation_scores(pipe, X, y, groups, blocks, seed):
    """Use the same validation-row permutation across all columns in a block."""
    weights = participant_weights(groups) / len(y)
    baseline = np.abs(pipe.predict(X) - y) @ weights
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(X)) for _ in range(REPEATS)]
    values = X.to_numpy(dtype=float)
    scores = {}
    # Batch predictions to avoid launching each forest separately for every shuffle.
    names = list(blocks)
    for start in range(0, len(names), 12):
        batch = names[start:start + 12]
        variants = np.tile(values, (len(batch), REPEATS, 1, 1))
        for i, name in enumerate(batch):
            idx = X.columns.get_indexer(blocks[name])
            if (idx < 0).any():
                raise KeyError(name)
            for j, order in enumerate(orders):
                variants[i, j][:, idx] = values[order][:, idx]
        stacked = pd.DataFrame(variants.reshape(-1, X.shape[1]), columns=X.columns)
        pred = pipe.predict(stacked).reshape(len(batch), REPEATS, len(y))
        delta = (np.abs(pred - y) @ weights).mean(axis=1) - baseline
        scores.update(zip(batch, delta))
    return scores


def stability(fold_scores, sizes):
    """Participant-weighted average, unweighted fold spread and rank agreement."""
    table = pd.DataFrame(fold_scores)
    averages = np.average(table, axis=0, weights=sizes)
    ranks = table.rank(axis=1, ascending=False, method="average")
    corr = ranks.T.corr().to_numpy()
    pairs = corr[np.triu_indices(len(table), 1)]
    records = {}
    for i in np.argsort(-averages):
        name = table.columns[i]
        records[name] = dict(delta_mae=round(float(averages[i]), 6),
                             fold_sd=round(float(table[name].std()), 6),
                             positive_folds=int((table[name] > 1e-12).sum()),
                             top5_folds=int((ranks[name] <= 5).sum()))
    return dict(mean_rank_correlation=round(float(np.nanmean(pairs)), 4)
                if np.isfinite(pairs).any() else None, importance=records)


def sensitivity(pipe, train, valid):
    """Private row-level prediction curves on training-only percentile grids."""
    curves = {}
    for feature in PROBES:
        grid = np.nanpercentile(train[feature], QUANTILES)
        changed = pd.concat([valid.assign(**{feature: value}) for value in grid], ignore_index=True)
        curves[feature] = pipe.predict(changed).reshape(len(grid), len(valid)).T
    return curves


def attributions(pipe, train, valid, model):
    import shap

    prep, fitted = pipe[:-1], pipe[-1]
    data = prep.transform(valid)
    if model == "ridge":
        background = shap.maskers.Independent(prep.transform(train), max_samples=len(train))
        explainer = shap.LinearExplainer(fitted, background)
    else:
        explainer = shap.TreeExplainer(fitted, feature_perturbation="tree_path_dependent")
    values = explainer.shap_values(data)
    base = float(np.asarray(explainer.expected_value).item())
    np.testing.assert_allclose(base + values.sum(axis=1), pipe.predict(valid), atol=1e-6)
    # Constant columns dropped in this training fold have no model contribution.
    aligned = pd.DataFrame(values, columns=prep.get_feature_names_out(), index=valid.index)
    return base, aligned.reindex(columns=valid.columns, fill_value=0.0)


def explain_model(model, X, meta):
    folds, y, groups = (meta[c].to_numpy() for c in ("fold", "y_true", "SubjectID"))
    blocks = feature_groups(X.columns)
    single = {name: [name] for name in X}
    feature_scores, group_scores, sizes, local = [], [], [], []
    curves = {c: np.empty((len(X), len(QUANTILES))) for c in PROBES}
    reference = meta[f"pred_{model}@full"].to_numpy()
    for k in range(N_FOLDS):
        test = folds == k
        train, valid = X.loc[~test], X.loc[test]
        if not len(valid) or set(groups[test]) & set(groups[~test]):
            raise ValueError("Missing or overlapping validation participants")
        pipe = make_model(model)
        if model == "extra_trees":
            pipe.set_params(model__n_jobs=1)
        pipe.fit(train, y[~test])
        np.testing.assert_allclose(pipe.predict(valid), reference[test], rtol=1e-6, atol=1e-7)
        sizes.append(len(np.unique(groups[test])))
        for dest, mapping in ((feature_scores, single), (group_scores, blocks)):
            dest.append(permutation_scores(pipe, valid, y[test], groups[test], mapping, RANDOM_STATE + k))
        expected, contributions = attributions(pipe, train, valid, model)
        part = meta.loc[test, KEY + ["fold"]].assign(model=model, expected=expected, prediction=reference[test])
        for feature, matrix in sensitivity(pipe, train, valid).items():
            curves[feature][test] = matrix
            part["sensitivity_" + feature] = matrix[:, 3] - matrix[:, 1]
        local.append(pd.concat([part, contributions.add_prefix("shap_")], axis=1))
    private = pd.concat(local).sort_index()
    weights = participant_weights(groups)
    mean_abs = np.average(private.filter(regex="^shap_").abs(), axis=0, weights=weights)
    shap_summary = pd.Series(mean_abs, index=X.columns).sort_values(ascending=False).round(6).to_dict()
    result = dict(participant_macro_mae=round(participant_macro_metrics(y, reference, groups)["mae"], 4),
                  pooled_r2=round(regression_metrics(y, reference)["r2"], 4),
                  features=stability(feature_scores, sizes), groups=stability(group_scores, sizes),
                  mean_absolute_shap=shap_summary,
                  partial_dependence={c: np.average(v, axis=0, weights=weights).round(6).tolist()
                                      for c, v in curves.items()},
                  mean_absolute_sensitivity={c: round(float(np.average(abs(v[:, 3]-v[:, 1]),
                                                                       weights=weights)), 6)
                                             for c, v in curves.items()})
    return result, private


def load_report():
    """Return the aggregate explanation payload without reading private artifacts."""
    return json.loads(REPORT.with_suffix(".json").read_text(encoding="utf-8"))


def markdown(report):
    lines = ["# Phase 11 — Q1 model explanations", "", report["caution"], "",
             "318 development assessments, 22 participants, 128 original predictors. "
             "The five frozen folds reconstruct Phase 7 Ridge (alpha 100) and ExtraTrees "
             "(300 trees, depth 4, minimum leaf 5). All validation predictions matched saved "
             "values. The median dummy MAE was 2.064. Both models have negative pooled R². "
             "The small ExtraTrees MAE gain was inconclusive and subject to prior model selection.",
             "", "## Reading the estimates", "",
             "Importance is the increase in participant-macro MAE after shuffling validation "
             "rows five times within each fold. Positive values indicate worse predictions after "
             "shuffling. Negative values are retained. The same row order moves each channel's "
             "summaries together. Shuffling mixes people and days and can disrupt temporal structure.",
             "", "Fold means are weighted by participant count. SD and mean pairwise Spearman "
             "rank correlation describe variation across five folds, not confidence intervals. "
             "Two validation folds contain only one person. Full signed rankings and group membership "
             "are in JSON. No participant-level values are published.",
             "", "SHAP magnitudes average absolute Q1 contributions equally across participants. "
             "Ridge uses the training background with independent masking. ExtraTrees uses tree "
             "path frequencies. Attribution magnitude does not measure predictive benefit. "
             "Local sensitivity is predicted Q1 at training P75 minus P25 with other columns fixed. "
             "The report averages absolute changes. Partial dependence averages predictions over "
             "validation rows with equal participant weight at fold-specific training percentiles. "
             "Sensor timezone alignment remains uncertain."]
    for name, model in report["models"].items():
        lines += ["", f"## {name}", "", f"Participant-macro MAE {model['participant_macro_mae']}, "
                  f"pooled R² {model['pooled_r2']}."]
        for key in ("features", "groups"):
            section = model[key]
            lines += ["", f"Top {key} by signed increase in MAE. Mean fold rank correlation "
                      f"{section['mean_rank_correlation']}.", "",
                      "| Name | Δ MAE | Fold SD | Positive folds | Top five folds |", "|---|---:|---:|---:|---:|"]
            for label, row in list(section["importance"].items())[:5]:
                lines.append(f"| {label} | {row['delta_mae']} | {row['fold_sd']} | "
                             f"{row['positive_folds']} | {row['top5_folds']} |")
        lines += ["", "Largest mean absolute SHAP values in Q1 points", ""]
        lines.extend(f"- {c} = {v}" for c, v in list(model["mean_absolute_shap"].items())[:5])
        lines += ["", "| Probe | Mean absolute sensitivity | P10 | P25 | P50 | P75 | P90 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for c, values in model["partial_dependence"].items():
            lines.append(f"| {c} | {model['mean_absolute_sensitivity'][c]} | " +
                         " | ".join(map(str, values)) + " |")
    lines += ["", f"Runtime {report['seconds']} s. Peak process RSS {report['peak_rss_mb']} MB."]
    return "\n".join(lines) + "\n"


def run_explanations():
    start = time.perf_counter()
    folds = development_folds()
    base = development_rows()
    X = base[predictor_columns(base)]
    meta = pd.read_parquet(INTERIM_DIR / "phase7_oof_predictions.parquet",
                           columns=KEY + ["fold", "y_true"] + [f"pred_{m}@full" for m in MODELS])
    if not meta[KEY].equals(base[KEY]) or not meta.SubjectID.map(folds).equals(meta.fold):
        raise ValueError("Phase 7 rows do not match frozen development assignments")
    results, private = {}, []
    for model in MODELS:
        results[model], part = explain_model(model, X, meta)
        private.append(part)
    pd.concat(private).to_parquet(PRIVATE, index=False)
    report = dict(target="Q1", scope="development validation only", caution=CAUTION,
                  participants=len(folds), assessments=len(X), folds=N_FOLDS, repeats=REPEATS,
                  percentiles=QUANTILES, feature_groups=feature_groups(X.columns), models=results)
    from .plots import figures
    for name, fig in figures(report).items():
        fig.savefig(FIGURES_DIR / f"phase11_{name}.png", dpi=145, bbox_inches="tight")
    report.update(seconds=round(time.perf_counter()-start, 2), peak_rss_mb=_process_peak_rss_mb())
    REPORT.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    REPORT.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    return report
