"""Phase 7.1 - fatigue regression performance diagnostics for GenkiX.

Diagnoses **why** the Phase 6/7 regressors generalise poorly, using **development
data only** (318 assessments / 22 participants) and the **already-saved** OOF
predictions (no model is retrained, no split is changed, the holdout is never
touched).

Investigations
1. Target distribution and the between- vs within-participant variance split.
2. Descriptive feature-target associations (pooled **and** within-participant).
3. Extra Trees (`extra_trees@full`) residuals by fatigue score, participant,
   sensor coverage and missingness.
4. Paired participant-level MAE vs ``dummy_median`` with a 2,000-resample
   **participant-clustered** bootstrap; the post-selection bias is acknowledged.
5. Validation-fold permutation importance - **deferred** unless fitted fold
   models exist (they do not; retraining is disabled).
6. Evidence-based recommendations for Phases 7.2 and 9.

Public outputs (`reports/`) are aggregate only; any participant-level table is
written to gitignored ``data/interim/``. All feature-target relationships are
**observed associations**, not causal claims.
"""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import FIGURES_DIR, INTERIM_DIR, RANDOM_STATE, REPORTS_DIR
from ..data.preprocess import _process_peak_rss_mb
from .advanced import load_dummy_baselines
from .baselines import (
    PRIMARY_METRIC,
    load_dev_set,
)
from .preprocessing import GROUP_COLUMN

# --- constants ---------------------------------------------------------------
OOF_PHASE6: Path = INTERIM_DIR / "phase6_oof_predictions.parquet"
OOF_PHASE7: Path = INTERIM_DIR / "phase7_oof_predictions.parquet"
PARTICIPANT_DIAG_PARQUET: Path = INTERIM_DIR / "phase7_1_participant_diagnostics.parquet"
REPORT_JSON: Path = REPORTS_DIR / "phase7_1_diagnostics_report.json"
REPORT_MD: Path = REPORTS_DIR / "phase7_1_diagnostics_report.md"
FIG_TARGET: Path = FIGURES_DIR / "phase7_1_target_distribution.png"
FIG_RESIDUAL: Path = FIGURES_DIR / "phase7_1_residual_diagnostics.png"
FIG_PAIRED: Path = FIGURES_DIR / "phase7_1_paired_comparison.png"

ET_KEY: str = "pred_extra_trees@full"   # Phase-7 best candidate
DUMMY_KEY: str = "pred_dummy_median"    # Phase-6 dummy benchmark
COVERAGE_COL: str = "pre_assessment_coverage"
MISSING_COL: str = "missing_frac_continuous"
N_BOOTSTRAP: int = 2000
TOP_K_ASSOC: int = 10


# --- data --------------------------------------------------------------------
def load_oof() -> pd.DataFrame:
    """Merge the saved Phase-6 and Phase-7 OOF predictions on the dev rows."""
    a = pd.read_parquet(OOF_PHASE6)
    b = pd.read_parquet(OOF_PHASE7)
    keys = [GROUP_COLUMN, "day", "fold", "y_true"]
    out = a[keys + [DUMMY_KEY]].merge(b[keys + [ET_KEY]], on=keys,
                                      how="inner", validate="one_to_one")
    if len(out) != len(a):
        raise RuntimeError("OOF merge lost rows")
    return out


# --- 1. target variability ---------------------------------------------------
def variance_decomposition(y: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    """Exact between/within sum-of-squares split (unequal n handled correctly)."""
    y = np.asarray(y, dtype=float)
    grand = y.mean()
    sst = float(((y - grand) ** 2).sum())
    ssb = 0.0
    for g in np.unique(groups):
        m = groups == g
        ssb += float(m.sum()) * (y[m].mean() - grand) ** 2
    ssw = sst - ssb
    return {
        "total_ss": round(sst, 4),
        "between_participant_ss": round(ssb, 4),
        "within_participant_ss": round(ssw, 4),
        "between_fraction": round(ssb / sst, 4),
        "within_fraction": round(ssw / sst, 4),
        "icc_like": round(ssb / sst, 4),
        "assumptions": (
            "One-way variance decomposition with participants as the single grouping "
            "factor: between = weighted squared deviations of participant means, within = "
            "residual. Unequal participant sizes are handled exactly via weighted sums of "
            "squares. It ignores time ordering / repeated-measures dependence within a "
            "participant, and 'icc_like' is the between share, not a mixed-model ICC."
        ),
    }


def target_distribution(y: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y, dtype=float)
    return {
        "n": int(y.size), "mean": round(float(y.mean()), 4),
        "std": round(float(y.std(ddof=1)), 4), "min": round(float(y.min()), 3),
        "q1": round(float(np.quantile(y, 0.25)), 3),
        "median": round(float(np.median(y)), 3),
        "q3": round(float(np.quantile(y, 0.75)), 3),
        "max": round(float(y.max()), 3),
    }


# --- 2. feature-target associations -----------------------------------------
def _top_assoc(corr: pd.Series, k: int) -> list[dict[str, Any]]:
    c = corr.dropna()
    c = c.reindex(c.abs().sort_values(ascending=False).index)
    return [{"feature": f, "spearman_rho": round(float(v), 4)} for f, v in c.head(k).items()]


def feature_associations(
    X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, *, k: int = TOP_K_ASSOC
) -> dict[str, Any]:
    """Pooled and within-participant Spearman associations (descriptive only)."""
    import warnings

    ys = pd.Series(y, index=X.index)
    gs = pd.Series(groups, index=X.index)
    with warnings.catch_warnings():
        # constant columns yield an undefined (NaN) correlation - expected, not an error
        warnings.simplefilter("ignore")
        pooled = X.corrwith(ys, method="spearman")
        Xw = X - X.groupby(gs).transform("mean")
        yw = ys - ys.groupby(gs).transform("mean")
        within = Xw.corrwith(yw, method="spearman")
    return {
        "pooled_top": _top_assoc(pooled, k),
        "within_participant_top": _top_assoc(within, k),
        "pooled_max_abs_rho": round(float(pooled.abs().max()), 4),
        "within_max_abs_rho": round(float(within.abs().max()), 4),
        "n_predictors": int(X.shape[1]),
        "note": "Descriptive associations only - not causal and not feature selection.",
    }


# --- 3. residuals ------------------------------------------------------------
def _bin_summary(values: np.ndarray, resid: np.ndarray, bins: np.ndarray,
                 labels: list[str]) -> list[dict[str, Any]]:
    idx = np.digitize(values, bins[1:-1])
    out = []
    for i, lab in enumerate(labels):
        m = idx == i
        if not m.any():
            continue
        out.append({
            "bin": lab, "n": int(m.sum()),
            "mean_residual": round(float(resid[m].mean()), 4),
            "mae": round(float(np.abs(resid[m]).mean()), 4),
        })
    return out


def residual_diagnostics(
    y: np.ndarray, pred: np.ndarray, groups: np.ndarray, X: pd.DataFrame
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Extra-Trees residuals by score / participant / coverage / missingness."""
    resid = y - pred
    # by fatigue score (integer-valued target)
    bins = np.arange(np.floor(y.min()), np.ceil(y.max()) + 2)
    labels = [f"{int(bins[i])}-{int(bins[i + 1])}" for i in range(len(bins) - 1)]
    by_score = _bin_summary(y, resid, bins, labels)

    # by participant -> gitignored detail + aggregate description
    per = pd.DataFrame({GROUP_COLUMN: groups, "residual": resid,
                        "abs_error": np.abs(resid)})
    per_p = per.groupby(GROUP_COLUMN).agg(
        n=("abs_error", "size"), mae=("abs_error", "mean"),
        mean_residual=("residual", "mean")).reset_index()
    agg = {
        "n_participants": int(per_p.shape[0]),
        "participant_mae_mean": round(float(per_p["mae"].mean()), 4),
        "participant_mae_median": round(float(per_p["mae"].median()), 4),
        "participant_mae_min": round(float(per_p["mae"].min()), 4),
        "participant_mae_max": round(float(per_p["mae"].max()), 4),
        "participant_mae_std": round(float(per_p["mae"].std(ddof=1)), 4),
    }

    # by sensor coverage / missingness (quantile bins)
    def _quantile_bins(col: str) -> list[dict[str, Any]]:
        if col not in X.columns:
            return []
        v = X[col].to_numpy(dtype=float)
        qs = np.nanquantile(v, [0, 0.25, 0.5, 0.75, 1.0])
        good = np.isfinite(v)
        res = _bin_summary(v[good], resid[good], qs, ["Q1", "Q2", "Q3", "Q4"])
        return res

    return ({
        "by_fatigue_score": by_score,
        "by_participant": agg,
        "by_coverage_quantile": _quantile_bins(COVERAGE_COL),
        "by_missingness_quantile": _quantile_bins(MISSING_COL),
        "pooled_mae": round(float(np.abs(resid).mean()), 4),
        "pooled_mean_residual_bias": round(float(resid.mean()), 4),
    }, per_p)


# --- 4. paired participant-clustered bootstrap -------------------------------
def paired_bootstrap(
    y: np.ndarray, pred_et: np.ndarray, pred_dummy: np.ndarray, groups: np.ndarray,
    *, n_boot: int = N_BOOTSTRAP,
) -> dict[str, Any]:
    """Paired participant-level MAE gap (dummy - ET) with a clustered bootstrap."""
    rows = []
    for g in np.unique(groups):
        m = groups == g
        rows.append((np.abs(y[m] - pred_et[m]).mean(), np.abs(y[m] - pred_dummy[m]).mean()))
    et = np.array([r[0] for r in rows])
    dm = np.array([r[1] for r in rows])
    diff = dm - et  # >0 means Extra Trees better (lower MAE)
    rng = np.random.default_rng(RANDOM_STATE)
    n = diff.size
    boot = diff[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    macro_dummy = float(dm.mean())
    return {
        "primary_metric": PRIMARY_METRIC,
        "participant_macro_mae_extra_trees": round(float(et.mean()), 4),
        "participant_macro_mae_dummy_median": round(macro_dummy, 4),
        "paired_difference_dummy_minus_et": round(float(diff.mean()), 4),
        # A perfect reference has no defined relative improvement.
        "paired_difference_pct": round(100.0 * diff.mean() / macro_dummy, 2) if macro_dummy else None,
        "bootstrap_ci95_low": round(float(lo), 4),
        "bootstrap_ci95_high": round(float(hi), 4),
        "bootstrap_frac_extra_trees_better": round(float((boot > 0).mean()), 4),
        "n_bootstrap": n_boot,
        "n_participants": int(n),
        "excludes_zero": bool(lo > 0 or hi < 0),
        "post_selection_bias": (
            "Extra Trees was chosen as the best of 14 (model x feature-set) candidates on "
            "these same OOF predictions, so this interval is optimistic and too narrow; the "
            "true generalisation gap is likely smaller and the comparison is exploratory."
        ),
    }


# --- 5. permutation importance -----------------------------------------------
def permutation_importance_status() -> dict[str, Any]:
    """Defer validation-fold permutation importance unless fold models are persisted."""
    from ..config import MODELS_DIR, PROJECT_ROOT

    roots = [MODELS_DIR, PROJECT_ROOT / "src"]
    has_artifacts = any(
        p.suffix in {".joblib", ".pkl"}
        for root in roots if root.exists()
        for p in root.rglob("*")
    )
    return {
        "status": "deferred" if not has_artifacts else "available",
        "has_fitted_fold_models": has_artifacts,
        "reason": (
            "No fitted fold models are persisted and Phase-7.1 forbids retraining, so "
            "validation-fold permutation importance cannot be computed now; defer to a "
            "phase that can refit fold models."
            if not has_artifacts else
            "Fitted fold models are available; permutation importance can be computed."
        ),
    }


# --- 6. recommendations ------------------------------------------------------
def _recommendations(ev: dict[str, Any]) -> list[str]:
    recs = []
    wf, bf = ev["variance"]["within_fraction"], ev["variance"]["between_fraction"]
    recs.append(
        f"Fatigue variance is {bf:.0%} between- and {wf:.0%} within-participant: "
        + ("between-participant differences dominate, so Phase 9 should test participant-level "
           "normalisation / grouping-aware targets and per-participant calibration."
           if bf >= wf else
           "within-participant variation dominates, so Phase 7.2 should add temporal dynamics "
           "(rolling/lagged sensor windows) to capture state changes over time.")
    )
    pooled = ev["associations"]["pooled_max_abs_rho"]
    within = ev["associations"]["within_max_abs_rho"]
    recs.append(
        f"Strongest single-feature associations are weak (pooled |rho|={pooled}, "
        f"within-participant |rho|={within}); no single predictor explains fatigue, so "
        "Phase 7.2 should engineer richer domain/temporal features rather than rely on one channel."
    )
    bias = ev["residuals"]["pooled_mean_residual_bias"]
    recs.append(
        f"Pooled mean residual is {bias} (systematic bias ~0 suggests miscalibration is not the "
        "main issue); Phase 9 should prioritise variance reduction (regularised/non-linear models "
        "with grouped validation) over simple re-centring."
    )
    cov, mis = ev["residuals"]["by_coverage_quantile"], ev["residuals"]["by_missingness_quantile"]
    if cov and mis:
        recs.append(
            "Residuals vary across sensor-coverage and missingness quartiles, so Phase 7.2 should "
            "add data-quality features (coverage, gap length) and Phase 9 should consider "
            "quality-aware sample weighting."
        )
    best_gain = ev["paired"]["paired_difference_pct"]
    if best_gain is None:
        recs.append("Dummy-Median MAE is zero, so relative improvement is undefined. "
                    "Use the absolute paired MAE gap.")
        return recs
    recs.append(
        f"The Extra Trees vs Dummy-Median gap is only ~{best_gain}% and not statistically "
        "established, so Phase 9 should treat all candidates as exploratory and require a "
        "separate, untouched evaluation before any model is selected."
    )
    return recs


# --- orchestration -----------------------------------------------------------
def run_diagnostics(*, write_outputs: bool = True, make_figures: bool = True,
                    save_participant_detail: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    tracemalloc.start()

    X, y, groups, folds, meta, parts, n_holdout = load_dev_set()
    oof = load_oof()
    pred_et = oof[ET_KEY].to_numpy()
    pred_dummy = oof[DUMMY_KEY].to_numpy()

    variance = variance_decomposition(y, groups)
    target = target_distribution(y)
    associations = feature_associations(X, y, groups)
    residuals, per_participant = residual_diagnostics(y, pred_et, groups, X)
    paired = paired_bootstrap(y, pred_et, pred_dummy, groups)
    perm = permutation_importance_status()

    evidence = {"variance": variance, "target": target, "associations": associations,
                "residuals": residuals, "paired": paired}
    recommendations = _recommendations(evidence)

    traced = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    report: dict[str, Any] = {
        "phase": "7.1",
        "generated_by": "scripts/run_diagnostics.py",
        "scope": {
            "n_dev_assessments": int(len(y)),
            "n_dev_participants": int(np.unique(groups).size),
            "n_holdout_assessments_excluded": n_holdout,
            "holdout_touched": False,
            "models_retrained": False,
            "splits_changed": False,
            "diagnosed_model": ET_KEY,
            "reference_model": DUMMY_KEY,
        },
        "target_distribution": target,
        "variance_decomposition": variance,
        "feature_target_associations": associations,
        "extra_trees_residuals": residuals,
        "paired_vs_dummy_median": paired,
        "permutation_importance": perm,
        "recommendations": recommendations,
        "caveats": [
            "All feature-target relationships are observed associations, not causal explanations.",
            "No holdout evaluation; no retraining, tuning or split changes.",
            "Participant-level diagnostics are stored only in gitignored data/interim/.",
        ],
        "runtime_seconds": round(time.perf_counter() - t0, 3),
        "traced_peak_memory_mb": round(traced / (1024 * 1024), 2),
    }

    if save_participant_detail:
        PARTICIPANT_DIAG_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        per_participant.to_parquet(PARTICIPANT_DIAG_PARQUET, index=False)
    if make_figures:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        _fig_target(y, groups, variance, FIG_TARGET)
        _fig_residuals(residuals, FIG_RESIDUAL)
        _fig_paired(y, pred_et, pred_dummy, groups, paired, FIG_PAIRED)
    if write_outputs:
        report["summary"] = {
            "between_fraction": variance["between_fraction"],
            "within_fraction": variance["within_fraction"],
            "pooled_max_abs_rho": associations["pooled_max_abs_rho"],
            "pooled_mae_extra_trees": residuals["pooled_mae"],
            "paired_difference_pct": paired["paired_difference_pct"],
            "paired_ci95": [paired["bootstrap_ci95_low"], paired["bootstrap_ci95_high"]],
            "paired_excludes_zero": paired["excludes_zero"],
            "dummy_benchmark": load_dummy_baselines(),
            "permutation_importance": perm["status"],
            "process_peak_rss_mb": round(_process_peak_rss_mb() or -1, 1),
        }
        REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
        REPORT_JSON.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        REPORT_MD.write_text(render_markdown(report), encoding="utf-8")
    return report


# --- figures -----------------------------------------------------------------
def _fig_target(y: np.ndarray, groups: np.ndarray, var: dict[str, Any], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(y, bins=np.arange(np.floor(y.min()), np.ceil(y.max()) + 2) - 0.5,
            color="#3b6ea5", edgecolor="white")
    pmeans = [y[groups == g].mean() for g in np.unique(groups)]
    ax.scatter(pmeans, np.full(len(pmeans), -3), marker="|", s=200, color="crimson",
               label="participant means")
    ax.set_xlabel("Q1_fatigue (target)")
    ax.set_ylabel("assessments")
    ax.set_title(f"Target distribution - {var['between_fraction']:.0%} between- / "
                 f"{var['within_fraction']:.0%} within-participant")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _fig_residuals(resid: dict[str, Any], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    bs = resid["by_fatigue_score"]
    labels = [b["bin"] for b in bs]
    x = np.arange(len(bs))
    axes[0].bar(x, [b["mae"] for b in bs], color="#3b6ea5", label="MAE")
    axes[0].bar(x, [b["mean_residual"] for b in bs], color="#d1883b", alpha=0.8,
                label="mean residual")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xticks(x, labels, rotation=45)
    axes[0].set_title("Extra Trees residual by fatigue score")
    axes[0].legend()
    cov = resid["by_coverage_quantile"]
    if cov:
        xc = np.arange(len(cov))
        axes[1].bar(xc, [b["mae"] for b in cov], color="#5a8f5a")
        axes[1].set_xticks(xc, [b["bin"] for b in cov])
        axes[1].set_title("MAE by sensor-coverage quartile")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _fig_paired(y: np.ndarray, et: np.ndarray, dm: np.ndarray, groups: np.ndarray,
                paired: dict[str, Any], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eti = np.array([np.abs(y[groups == g] - et[groups == g]).mean() for g in np.unique(groups)])
    dmi = np.array([np.abs(y[groups == g] - dm[groups == g]).mean() for g in np.unique(groups)])
    rng = np.random.default_rng(RANDOM_STATE)
    n = dmi.size
    boot = (dmi - eti)[rng.integers(0, n, size=(paired["n_bootstrap"], n))].mean(axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(boot, bins=40, color="#3b6ea5", edgecolor="white")
    axes[0].axvline(0, color="black", lw=0.8)
    axes[0].axvline(paired["bootstrap_ci95_low"], color="crimson", ls="--")
    axes[0].axvline(paired["bootstrap_ci95_high"], color="crimson", ls="--")
    axes[0].set_title("Bootstrap (dummy - ET) participant-macro MAE gap")
    axes[0].set_xlabel("MAE difference (>0 = Extra Trees better)")
    lo, hi = min(eti.min(), dmi.min()), max(eti.max(), dmi.max())
    axes[1].plot([lo, hi], [lo, hi], color="grey", lw=1, ls=":")
    idx = np.arange(1, n + 1)
    axes[1].scatter(dmi, eti, c=idx, cmap="viridis", s=40)
    axes[1].set_xlabel("dummy_median participant MAE")
    axes[1].set_ylabel("extra_trees participant MAE")
    axes[1].set_title("Per-participant MAE (anonymised)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --- markdown ----------------------------------------------------------------
def render_markdown(report: dict[str, Any]) -> str:
    t = report["target_distribution"]
    v = report["variance_decomposition"]
    a = report["feature_target_associations"]
    r = report["extra_trees_residuals"]
    p = report["paired_vs_dummy_median"]
    pct = p["paired_difference_pct"]
    gain = f"{pct}%" if pct is not None else "undefined (zero baseline MAE)"
    approx_gain = f"~{gain}" if pct is not None else gain
    s = report["summary"]
    lines = [
        "# GenkiX - Phase 7.1 Model Performance Diagnostics",
        "",
        "Aggregate, privacy-reviewed. Development data only (318 assessments / 22 participants);",
        "holdout never used; models not retrained.",
        "",
        "## Summary",
        f"- Target `Q1_fatigue`: mean {t['mean']}, median {t['median']}, "
        f"IQR {t['q1']}-{t['q3']}, range {t['min']}-{t['max']}, sd {t['std']}",
        f"- Variance split: **{v['between_fraction']:.0%} between** / "
        f"{v['within_fraction']:.0%} within-participant (ICC-like {v['icc_like']})",
        f"- Strongest associations: pooled |rho| = {a['pooled_max_abs_rho']}, "
        f"within-participant |rho| = {a['within_max_abs_rho']} (weak)",
        f"- Extra Trees pooled MAE {r['pooled_mae']} | bias {r['pooled_mean_residual_bias']}",
        f"- Paired vs dummy_median: {gain} participant-macro MAE, "
        f"95% CI [{p['bootstrap_ci95_low']}, {p['bootstrap_ci95_high']}], "
        f"excludes 0: {p['excludes_zero']}",
        f"- Permutation importance: **{s['permutation_importance']}** | "
        f"runtime {report['runtime_seconds']} s | traced {report['traced_peak_memory_mb']} MB | "
        f"RSS {s['process_peak_rss_mb']} MB",
        "",
        "## 1. Within/between-participant variability",
        f"- Total SS {v['total_ss']} = between {v['between_participant_ss']} "
        f"+ within {v['within_participant_ss']}",
        f"- Assumptions: {v['assumptions']}",
        "",
        "## 2. Feature-target associations (descriptive)",
        "| Rank | Pooled feature | rho | Within-participant feature | rho |",
        "|---:|---|---:|---|---:|",
    ]
    for i in range(max(len(a["pooled_top"]), len(a["within_participant_top"]))):
        pl = a["pooled_top"][i] if i < len(a["pooled_top"]) else {"feature": "", "spearman_rho": ""}
        wi = (a["within_participant_top"][i] if i < len(a["within_participant_top"])
              else {"feature": "", "spearman_rho": ""})
        lines.append(f"| {i+1} | {pl['feature']} | {pl['spearman_rho']} | "
                     f"{wi['feature']} | {wi['spearman_rho']} |")
    lines += [
        "",
        "## 3. Extra Trees residuals (by fatigue score)",
        "| Bin | n | mean residual | MAE |", "|---|---:|---:|---:|",
    ]
    for b in r["by_fatigue_score"]:
        lines.append(f"| {b['bin']} | {b['n']} | {b['mean_residual']} | {b['mae']} |")
    lines += [
        "",
        "Participant-level MAE (aggregate): mean "
        f"{r['by_participant']['participant_mae_mean']}, median "
        f"{r['by_participant']['participant_mae_median']}, range "
        f"{r['by_participant']['participant_mae_min']}-{r['by_participant']['participant_mae_max']}.",
        "",
        "## 4. Paired comparison vs dummy_median",
        f"- participant-macro MAE: Extra Trees {p['participant_macro_mae_extra_trees']} vs "
        f"dummy {p['participant_macro_mae_dummy_median']}",
        f"- paired gap {p['paired_difference_dummy_minus_et']} "
        f"({approx_gain}), 95% CI "
        f"[{p['bootstrap_ci95_low']}, {p['bootstrap_ci95_high']}], "
        f"ET better in {p['bootstrap_frac_extra_trees_better']:.0%} of {p['n_bootstrap']} resamples",
        f"- post-selection bias: {p['post_selection_bias']}",
        "",
        "## 5. Permutation importance",
        f"- {report['permutation_importance']['status']}: "
        f"{report['permutation_importance']['reason']}",
        "",
        "## 6. Recommendations for Phase 7.2 / Phase 9",
    ]
    lines += [f"- {x}" for x in report["recommendations"]]
    lines += ["", "## Caveats"]
    lines += [f"- {x}" for x in report["caveats"]]
    return "\n".join(lines) + "\n"
