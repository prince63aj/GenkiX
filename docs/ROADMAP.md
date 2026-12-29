# GenkiX — AI-Powered Fatigue Prediction and Adaptive Wellness System

**Development Roadmap (living document)**

> Status legend: ✅ Completed · 🚧 In progress · ⏳ Planned · 🔬 Requires dataset verification

---

## 1. Project Overview and Objectives

GenkiX is a research prototype. It evaluated same-day self-reports,
next-day forecasts and model explanations. Predictive acceptance failed.
The dashboard retains synthetic replay, personal check-ins and rule-based
wellness suggestions. Fatigue inference must abstain.

**Primary objective:** a reproducible, well-documented, laptop-friendly research
prototype that demonstrates an end-to-end ML pipeline on genuine labeled data.

**Scope guardrails**

- This is a **wellness research prototype**, **not** a medical diagnostic device.
- Only **genuine** label data is used for training. No fabricated targets.
- Simulated data is used **only** for pipeline/live-demo plumbing and is always
  clearly labeled as simulated.
- No artificial clinical thresholds are invented.

---

## 2. Dataset Information

**Primary dataset:** *Continuous multi-sensor wearable data and daily
subject-reported fatigue of healthy adults*
— Zenodo record [4266157](https://zenodo.org/records/4266157), DOI
`10.5281/zenodo.4266157` (De Luca V., Luo H., Clay I.; 2020).

Verified in Phase 1 (see `docs/DATA_DICTIONARY.md` and
`reports/phase1_dataset_profile.md`):

| Attribute | Value | Status |
|---|---|---|
| Files | 28 `subjectID_<n>.csv` + 1 `fatiguePROs.csv` (84.9 MB) | ✅ Verified |
| Population | Healthy adults | ✅ Verified |
| Participants | 28 (27 with usable paired data; subject 2 has 1 sensor day) | ✅ Verified |
| Sensor resolution | 1 minute (median gap = 1 min; 0 duplicate timestamps) | ✅ Verified |
| Sensor rows | 1,355,475 total (621,455 with data; 734,020 empty) | ✅ Verified |
| Recorded subject-days | 973 (matches the paper exactly) | ✅ Verified |
| Data subject-days | 563 (≥1 real measurement) | ✅ Verified |
| Sensor channels | 12: ActivityClass, ActivityCounts, Barometer, BloodPerfusion, BloodPulseWave, EnergyExpenditure, GalvanicSkinResponse, HR, HRV, RESP, Steps, SkinTemperature | ✅ Verified |
| Schema drift | `ActivityClass` missing in subject 1; `SkinTemperature.Value` in subject 4 | ✅ Verified |
| Target | Daily self-reported fatigue score, 1–10 (`PROanswer_value`, Q1) | ✅ Verified |
| Extra targets | Better/Worse/Same; physical & mental exhaustion frequency (5 levels); sport today | ✅ Verified |
| Fatigue coverage | 526 answers over 477 subject-days | ✅ Verified |
| Fatigue × sensor overlap | 450 recorded days / 416 data days (lax) / **406 paper-aligned (≥20 % complete day, any Q1 answer)** / **405 paper-aligned with a valid Q1** — the 1-day gap is a single out-of-range Q1, explained, not forced | ✅ Verified |
| Coverage reconciliation | Reproducing the paper's ≥20 %-completeness filter yields **exactly 530 data days from 27 subjects** (exact paper match) | ✅ Verified |
| Phase 2 leak-free eligible set | **389 participant-days / 27 subjects** (≥20 % coverage *before* the assessment cutoff) | ✅ Verified |
| PRO timezone | **Heterogeneous**: `UTC` (subjects 1–22), `CET`/`CEST` (subjects 23–28) | ✅ Verified |
| PRO `DateTime` semantics | **Local wall-clock** (its `Timezone` label flips CET→CEST exactly on the 2018-03-25 EU DST boundary — UTC would not) | ✅ Verified |
| Sensor clock timezone | **Unlabelled in the archive → absolute alignment UNVERIFIED**; eligibility is 389 (sensor=UTC) vs 399 (sensor=local) — both leak-free | ⚠️ Unverified |
| Zero-value masking | 24,315 impossible zeros → NaN; **no effect on eligibility** (389 vs 389, mean coverage identical). Unchanged eligibility ≠ unchanged feature distributions/model performance — feature/model sensitivity deferred | ✅ Verified |
| Download integrity | **29/29** CSVs match official Zenodo MD5 checksums (0 mismatches) | ✅ Verified |
| Reference baseline | RF on engineered features: weighted precision 0.70 ± 0.05, recall 0.72 ± 0.01 | ✅ Verified (paper) |
| Units | Verified against paper Table 1 + Everion manual; `EnergyExpenditure` & `GalvanicSkinResponse` **unverified** (marked) | ✅ Verified / ⚠️ partial |
| License | **CC-BY-4.0** (confirmed from Zenodo record API `metadata.license`) | ✅ Verified |

**Access:** retrieved with `zenodo_get 4266157 -o data/raw` (Zenodo blocks
automated HTTP clients via an anti-bot gateway; `zenodo_get` resolves it). Raw
data is not committed to Git.

---

## 3. System Architecture

```
                 ┌───────────────────────────────────────────────┐
                 │  data/raw  (Zenodo archive, immutable)         │
                 └───────────────┬───────────────────────────────┘
                                 │ load + validate
                 ┌───────────────▼───────────────────────────────┐
                 │  data/interim  (parsed, cleaned, merged)       │
                 └───────────────┬───────────────────────────────┘
                                 │ feature engineering
                 ┌───────────────▼───────────────────────────────┐
                 │  data/processed  (day-level model-ready table) │
                 └───────────────┬───────────────────────────────┘
                                 │ grouped / temporal CV
        ┌────────────────────────┼────────────────────────┐
        ▼                        ▼                        ▼
  Regression               Classification            SHAP explainability
  (fatigue score)          (fatigue category)        (global + local)
        └────────────────────────┼────────────────────────┘
                                 ▼
                 ┌───────────────────────────────┐
                 │  models/  (serialized bundle)  │
                 └───────────────┬───────────────┘
                                 ▼
     ┌───────────────┬───────────────────┬────────────────────┐
     │ Personalization│ Wellness recommender│ Simulated real-time │
     └───────────────┴─────────┬─────────┴────────────────────┘
                               ▼
                 ┌───────────────────────────────┐
                 │  React + FastAPI dashboard     │
                 └───────────────────────────────┘
```

Layers (src/fatigue): `data → features → models → explain → recommend →
monitoring`, with thin orchestration in `scripts/` and presentation in `app/`.

---

## 4. Technology Stack

| Area | Tools |
|---|---|
| Language | Python 3.13 |
| Data | pandas, NumPy, SciPy, **pyarrow** (Parquet engine) |
| ML | scikit-learn |
| Visualization | Matplotlib, Seaborn (static EDA), Plotly (interactive) |
| Explainability | SHAP |
| App | React, TypeScript, Tailwind, React Three Fiber, FastAPI and WebSocket |
| Serialization | joblib |
| VCS | Git + GitHub |
| Optional | optuna (HPO), pytest (tests; Phase 2 uses the stdlib `unittest` runner) |

---

## 5. Folder Structure

```text
GenkiX/
├─ .gitignore
├─ README.md
├─ requirements.txt
├─ data/
│  ├─ raw/          # original Zenodo download (gitignored)
│  ├─ interim/      # parsed / cleaned (gitignored)
│  └─ processed/    # model-ready day-level table (gitignored)
├─ docs/
│  ├─ ROADMAP.md          # this document
│  ├─ DATA_DICTIONARY.md  # confirmed schema (Phase 1)
│  └─ MODEL_CARD.md       # intended use, limits, metrics (Phase 16)
├─ notebooks/
│  ├─ 01_exploratory_data_analysis.ipynb
│  ├─ 07_forecasting_analysis.ipynb  # aggregate support and paired comparisons
│  ├─ 08_explainable_ai.ipynb        # aggregate validation explanations
│  ├─ 09_recommendation_analysis.ipynb # synthetic wellness examples
│  └─ 10_realtime_simulation.ipynb # aggregate replay audit
├─ src/fatigue/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ data/       {load, validate, preprocess, eda, features, temporal}.py
│  ├─ features/   # reserved for future feature modules
│  ├─ models/     {preprocessing, baselines, advanced, diagnostics, train, evaluate, tune, compare}.py  # Phases 5-7.1
│  ├─ explain/    {regression, plots}.py
│  ├─ recommend/  {wellness_rules, scenarios}.py
│  ├─ monitoring/ {replay, simulation}.py
│  └─ utils/      io.py
├─ app/
│  ├─ frontend/  React, Three.js, charts and replay controls
│  └─ backend/   FastAPI aggregates, synthetic demo and stateless self-reports
├─ models/          # serialized artifacts + metadata (gitignored)
├─ reports/figures/ # exported plots
├─ scripts/
│  ├─ profile_dataset.py     # Phase 1 validation
│  ├─ preprocess_dataset.py  # Phase 2 cleaning/preprocessing
│  ├─ run_eda.py             # Phase 3 EDA
│  ├─ build_features.py      # Phase 4 feature engineering
│  ├─ build_ml_splits.py     # Phase 5 ML preprocessing + grouped splits
│  ├─ train_baselines.py     # Phase 6 baseline regression models (grouped OOF)
│  ├─ train_advanced.py      # Phase 7 advanced (regularized + ensemble) models
│  ├─ run_diagnostics.py     # Phase 7.1 regression performance diagnostics
│  ├─ build_temporal.py      # Phase 7.2 development-only temporal features
│  ├─ train_classification.py # Phase 8 grouped Q2/Q3/Q4 classification
│  ├─ optimize_regression.py  # Phase 9 nested Q1 optimization
│  ├─ forecast_q1.py          # Phase 10 next-day feasibility and evaluation
│  ├─ explain_regression.py   # Phase 11 validation explanations
│  ├─ validate_recommendations.py # Phase 12 synthetic validation
│  ├─ replay_wearables.py     # Phase 13 simulated event stream
│  └─ validate_assessments.py # Phase 15 synthetic API validation
└─ tests/
   └─ test_*.py
```

---

## 6. Development Phases

Each phase ends with **validation checks** and a **Git commit**. No phase
proceeds without review.

| Phase | Name | Deliverable |
|---|---|---|
| 0 | Project initialization & environment | venv, repo, scaffold, roadmap |
| 1 | Data acquisition & validation | dataset in `raw/`, schema profile, data dictionary |
| 2 | Cleaning & preprocessing | merged day-level table in `processed/` |
| 3 | Exploratory data analysis | EDA notebook + figures |
| 4 | Physiological feature engineering | physiology feature set |
| 5 | ML preprocessing & grouped validation | leakage-safe sklearn pipelines + participant-disjoint splits |
| 6 | Baseline regression models | grouped OOF dummy/linear/ridge baselines + metrics |
| 7 | Advanced regression models | regularized + ensemble fatigue models + OOF comparison |
| 7.1 | Model performance diagnostics | within/between variance, residuals, paired bootstrap |
| 7.2 | Temporal Feature Engineering | temporal/rolling feature set |
| 8 | Fatigue Classification | genuine Q2/Q3/Q4 classes and grouped classification baselines |
| 9 | Q1 regression optimization | nested grouped tuning, weighting and feature comparisons |
| 10 | Exploratory fatigue forecasting | next-day Q1 feasibility and grouped forecasts |
| 11 | Explainable AI | validation permutation, group stability, SHAP and sensitivity |
| 12 | Adaptive wellness recommendations | deterministic rules, source attribution and abstention |
| 13 | Simulated real-time monitoring | deterministic replay, feature parity and gated assessment events |
| 14 | Interactive 3D dashboard | synthetic replay, aggregate views and wellness scenarios |
| 14.1 | Dashboard motion enhancement | holographic effects, replay transitions and motion preferences |
| 15 | Personalized assessment and recommendation integration | Q1–Q4 self-reports, personal trends, local privacy controls and Phase 12 rules |
| 16 | System testing and final validation | Replay, model comparison, system checks and frozen evaluation protocol |
| 17 | Interactive Streamlit dashboard | multi-tab app (original scope pending review) |
| 18 | Model serialization | versioned bundle + model card |
| 19 | Testing & documentation | pytest suite + docs |

---

## 7. Implementation Milestones

1. **M0 — Environment ready:** reproducible venv, git initialized, imports verified.
2. **M1 — Data understood:** schema documented, quality report produced.
3. **M2 — Data model-ready:** leak-free day-level table with documented features.
4. **M3 — Baselines established:** trivial + linear baselines for both tasks.
5. **M4 — Strong models:** tree ensembles beat baselines under grouped CV.
6. **M5 — Explainable:** quantify model reliance, local sensitivity and uncertainty across folds.
7. **M6 — Actionable:** personalized assessment + wellness recommendations.
8. **M7 — Demonstrable:** dashboard + simulated live monitor working end-to-end.
9. **M8 — Reproducible:** tests green, model card + docs complete.

---

## 8. Validation Criteria

| Check | Criterion |
|---|---|
| Environment | `python --version`, all core imports succeed in venv |
| Data integrity | Loads without error; row/subject/day counts documented and reconciled |
| Schema | Every column typed and described in `DATA_DICTIONARY.md` |
| Leakage | Participant-level (GroupKFold/Leave-One-Subject-Out) and temporal splits; transforms fit on train only |
| Regression | MAE / RMSE / R² reported vs. baseline |
| Classification | Accuracy / Precision / Recall / F1 / ROC-AUC reported vs. baseline |
| Explainability | Verify SHAP additivity on validation rows and report ranking stability across folds |
| App | Production build, typed API tests, synthetic playback and aggregate-only browser checks |
| Reproducibility | Fixed `random_state`; pipeline reruns produce identical outputs |
| Tests | `pytest` suite passes |

---

## 9. Modeling Strategy

**Approach: regression-first, then classification — lightweight & participant-aware.**

- **Primary regression target:** the genuine **Q1 fatigue score on its original
  1–10 scale** (subject-reported). Physical (Q3) and mental (Q4) exhaustion are
  modelled **on their own ordinal 5-level scales**, not rescaled onto 1–10.
- **Classification targets:** use **existing ordinal questionnaire responses**
  as genuine targets — Q3 (physical exhaustion), Q4 (mental exhaustion), Q2
  (Better/Same/Worse). Do **not** invent clinical fatigue categories from the
  regression score. If a fatigue-score category is ever required, cut-points are
  **distribution-based, explicitly non-clinical**, justified for a stated purpose,
  and their thresholds are learned on **training folds only**.
- **Modelling unit:** the **participant-day** (or an assessment-aligned
  observation, per the validated label policy in the data dictionary §6.5).
- **Temporal alignment (leakage control):** PRO answers are typically evening
  (median 20:00). Features used to estimate a day's fatigue must come from
  **at or before the PRO timestamp** — implemented in Phase 2 via an explicit
  UTC-normalised **assessment cutoff**; the leak-free eligible modelling set is
  **389 participant-days from 27 subjects** (see §11 and the data dictionary §10).
- **Timezone uncertainty (preserved):** the PRO `DateTime` column is **local
  wall-clock** (its `Timezone` label flipping CET→CEST on the EU DST boundary is
  *supporting evidence*, not conclusive proof), but the sensor stream ships **no
  timezone**, so *absolute* sensor↔label alignment is **UNVERIFIED**. The primary
  UTC-normalised cutoff is leak-free under **both** plausible interpretations;
  treating the sensor clock as subject-local yields **399** eligible assessments
  vs **389** under UTC (net **+10**). The two eligible sets are reconciled in the
  data dictionary §10.4 and are **not nested** (they share 388; 1 is UTC-only,
  11 local-only) because the coverage denominator differs between bases.
- **Target-specific alignment:** each questionnaire target (Q1–Q5) is aligned
  with **its own** answer timestamp; Q2–Q5 do **not** inherit the Q1 cutoff.
- **Forecasting:** labels are **daily** only → **no minute-level / intra-day
  forecasting is claimed**. Same-day concurrent assessment is primary; next-day
  output is exploratory only.
- **Given only ~389 leak-free eligible participant-days** (406 paper-aligned,
  full-day), prioritise **lightweight classical ML** (`Ridge`,
  `LogisticRegression`, `RandomForest`, `HistGradientBoosting`) with
  **participant-level grouped CV** over deep learning.

**Pipeline**

1. Day-level aggregation of 1-min sensor streams (one row per subject-day).
2. Physiological + temporal feature engineering (past-oriented, in-fold).
3. Baselines: `Ridge` / `LogisticRegression` (with scaling).
4. Ensembles: `RandomForest`, `HistGradientBoosting` (fast, low-memory).
5. HPO: `RandomizedSearchCV` (sklearn-only; Optuna optional).
6. Evaluation with **participant-level grouped cross-validation**.

**Leakage prevention**

- Group splits by subject (GroupKFold / Leave-One-Subject-Out); temporal splits
  where applicable; features aligned to **at/before the PRO timestamp**.
- Imputers/scalers/feature-selection fit inside training folds only.
- No target-derived features; lag features strictly past-oriented.

---

## 10. Technical Limitations

| # | Limitation | Mitigation |
|---|---|---|
| L1 | Small dataset (**389 leak-free eligible / 406 paper-aligned paired days; 27 participants**) | Day-level modeling; grouped CV; no deep learning |
| L2 | Limited short-term forecasting support | Frame as same-day assessment; label forward-looking output exploratory; **no minute-level forecasting claimed** |
| L3 | Sensor = 1 min, label = daily | Aggregate to participant-day |
| L4 | Data leakage risk | Grouped/temporal CV; in-fold transforms; features aligned to **at/before PRO timestamp** |
| L5 | Missing data, possible class imbalance | Report missingness; justified imputation; `class_weight='balanced'` |
| L6 | Schema drift (subject 1/4) + zero/empty handling | ✅ Harmonised & handled in Phase 2 (data dictionary §10.1–10.2) |
| L7 | **~8 GB RAM, 14-core laptop** | `n_jobs` capped; `float32`/`category` dtypes; column-selective reads; cached intermediates |
| L8 | Wellness ≠ medical device | Prominent disclaimers in docs and app |
| L9 | Simulated vs. real confusion | Explicit "SIMULATED" labeling everywhere it applies |
| L10 | **No wear flag** in archive → non-wear periods are *presumed*, not confirmed | Per-day minimum-coverage rule; flag long empty blocks |
| L11 | **Repeated same-day PRO answers** (45 subject-days, 28 conflicting) | Documented label-selection policy + sensitivity check (data dictionary §6.5) |
| L12 | **Units partly unverified** (`EnergyExpenditure`, `GalvanicSkinResponse`) | Marked unverified; treat as unknown, not assumed |
| L13 | **Sensor timestamps carry no timezone** → absolute sensor↔label alignment UNVERIFIED | Primary UTC-normalised cutoff is leak-free under **both** interpretations (the observations it keeps are pre-assessment in either frame); report the local-clock sensitivity count (399 vs 389; net **+10**, sets **not nested**) and keep the caveat in docs |

---

## 11. Phase Completion Status

| Phase | Status | Commit |
|---|---|---|
| 0 — Project initialization & environment | ✅ Completed | `chore: initialize GenkiX project structure and environment` |
| 1 — Data acquisition & validation | ✅ Completed | `feat: implement dataset validation and profiling pipeline` |
| 2 — Cleaning & preprocessing | ✅ Completed | `feat: implement leak-free data cleaning and preprocessing pipeline` |
| 3 — Exploratory data analysis | ✅ Completed | `feat: implement comprehensive exploratory data analysis pipeline` |
| 4 — Physiological feature engineering | ✅ Completed | `feat: implement assessment-level fatigue feature engineering pipeline` |
| 5 — ML preprocessing & grouped validation | ✅ Completed | `feat: implement leakage-safe ML preprocessing and grouped validation` |
| 6 — Baseline regression models | ✅ Completed | `feat: implement grouped baseline fatigue regression models` |
| 7 — Advanced regression models | ✅ Completed | `feat: implement regularized and ensemble fatigue regression models` |
| 7.1 — Model performance diagnostics | ✅ Completed | `feat: implement fatigue regression performance diagnostics` |
| 7.2 — Temporal Feature Engineering | ✅ Completed | `feat: implement leakage-safe temporal fatigue features` |
| 8 — Fatigue Classification | ✅ Completed | `feat: implement grouped fatigue classification pipeline` |
| 9 — Q1 regression optimization | ✅ Completed | `feat: implement participant-aware fatigue model optimization` |
| 10 — Exploratory fatigue forecasting | ✅ Completed | `feat: assess next-day fatigue forecasting feasibility` |
| 11 — Explainable AI | ✅ Completed | `feat: implement fatigue model explainability pipeline` |
| 12 — Adaptive wellness recommendations | ✅ Completed | `feat: implement adaptive wellness recommendation engine` |
| 13 — Simulated real-time monitoring | ✅ Completed | `feat: implement simulated real-time wearable monitoring` |
| 14 — Interactive 3D dashboard | ✅ Completed | `feat: implement interactive 3D GenkiX dashboard` |
| 14.1 — Dashboard motion enhancement | ✅ Completed | `feat: enhance dashboard holographic animations and motion` |
| 15 — Personalized assessment and recommendation integration | ✅ Completed | `feat: integrate personalized fatigue assessments and wellness recommendations` |
| 16 — System testing and final validation | Complete · predictive acceptance failed · holdout permanently consumed | [System limitations](../reports/phase16_validation.md) · [Holdout results](../reports/phase16_3_3_holdout.md) |
| 17 — Interactive Streamlit dashboard | ⏳ Planned | Scope review pending |
| 18 — Model serialization | ⏳ Planned | — |
| 19 — Testing & documentation | ⏳ Planned | — |

**Phase 5 note.** The holdout is a **frozen, deterministic, group-size-aware**
participant-disjoint split: 5 participants holding **71/389 (18.2 %)** of
assessments (max single-participant share 40.9 %), selected from participant ids
and assessment counts only (never labels, sensor values or model performance) to
avoid the dense-participant dominance of a naive random split. Development: 22
participants / 318 assessments with deterministic 5-fold `GroupKFold`.
Preprocessing is fitted on training-fold rows only. Skewed per-participant
assessment counts mean later modelling must report **both** participant-macro and
assessment-weighted metrics; no model is trained in Phase 5.

**Phase 6 note.** Baseline regression models (`DummyRegressor` mean/median,
`LinearRegression`, `Ridge(alpha=1.0)`) are trained **only** on the 318
development assessments (22 participants) using the frozen 5-fold `GroupKFold`;
the 71 holdout assessments are excluded from training, evaluation and model
selection. Preprocessing is fitted inside each training fold via an sklearn
`Pipeline`, and **out-of-fold (OOF)** predictions are produced for every
development assessment exactly once. Model selection uses **participant-macro
MAE** (primary), reported alongside pooled OOF MAE/RMSE/R², per-fold metrics and
fold variability, with flags for out-of-range (outside 1–10) predictions and
possible overfitting. No hyperparameter tuning, no advanced models, no holdout
evaluation. Artefacts: `src/fatigue/models/baselines.py`,
`scripts/train_baselines.py`, `reports/phase6_baseline_models_report.md`/`.json`,
`reports/figures/phase6_model_comparison.png`; per-assessment OOF predictions are
written to gitignored `data/interim/`.

**Phase 7 note.** Advanced regression models (regularized: `Ridge(100)`,
`Lasso(0.1)`, `ElasticNet(0.1, 0.5)`, `SVR`; ensembles: `RandomForest`,
`ExtraTrees`, `HistGradientBoosting`; optional `XGBoost`) are trained with
**fixed conservative hyperparameters** (shallow trees, strong L1/L2) on the same
318 development assessments / frozen 5-fold `GroupKFold`; the 71 holdout
assessments stay excluded. Each model is evaluated on a **full (128) and a
compact, domain-informed (~36) feature subset**; the subset is fixed a priori
(never target-derived) so no data-driven selection leaks across folds. OOF
predictions are complete and compared against the Phase-6 dummy benchmark
(**2.064** participant-macro MAE). Results are largely negative — only
`extra_trees@full` (2.054) marginally beats the benchmark by ~0.5%, which is
**within noise and NOT statistically established** — so rankings are
**exploratory**. Artefacts: `src/fatigue/models/advanced.py`,
`scripts/train_advanced.py`, `reports/phase7_advanced_models_report.md`/`.json`,
`reports/figures/phase7_model_comparison.png`.

**Phase 7.1 note.** Diagnostics explain the weak regression performance using
development data only (no retraining, no new splits, holdout untouched) and the
saved OOF predictions. Findings: fatigue variance is **62% within-participant /
38% between-participant** (state, not just person, matters); the strongest single
feature-target association is weak (pooled |Spearman ρ| ≈ 0.29; even weaker
within-participant); the Extra Trees vs Dummy-Median participant-macro MAE gap is
only ~0.5% with a 2,000-resample **participant-clustered** bootstrap 95% CI
[−0.067, +0.091] that **includes zero** (and is optimistic due to post-selection
bias) — the gain is not statistically established. Validation-fold permutation
importance is **deferred** (no fitted fold models are persisted). Feature-target
relationships are reported as **observed associations, not causal**. Aggregated
recommendations for temporal features and regression are in the report
(historical Phase 8 now maps to Phase 7.2, regression remains Phase 9). Participant-level diagnostics
stay gitignored. Artefacts: `src/fatigue/models/diagnostics.py`,
`scripts/run_diagnostics.py`, `reports/phase7_1_diagnostics_report.md`/`.json`,
`reports/figures/phase7_1_*.png`.

---

**Phase 7.2.** The [temporal report](../reports/phase7_2_temporal_report.md)
and its JSON counterpart describe 33 additional predictors for the 318 frozen
development assessments from 22 participants. The 161 combined predictors
include recent variability, changes, elapsed-time slopes, prior-day summaries,
three-day personal deviations and quality indicators. At least one personal
deviation was available for 254 assessments. Of 23 cold starts, 21 retained
a recent signal. The [data dictionary](DATA_DICTIONARY.md) defines the
coverage rules and private join keys. No models were fitted or holdout
features generated. The incremental benefit of temporal predictors remains untested.

**Phase 8.** Run `.venv\Scripts\python.exe -B scripts/train_classification.py`.
The [classification report](../reports/phase8_classification_report.md) and
matching JSON summarize four classifiers across the frozen development folds.
Each question uses its own final daily answer and UTC cutoff to rebuild 161
predictors. Q2 has 319 eligible assessments, Q3 and Q4 have 318 each.
All 22 development participants contribute. No Q1 bins or holdout data are used.
Only two participants contributed Always responses per exhaustion target.
Three validation folds lack that class for each target. All training folds
contain every class. Pooled balanced accuracy for the strongest learned model
versus the measured most-frequent dummy was 0.3723 vs 0.3333 for Q2,
0.2343 vs 0.2000 for Q3 and 0.1638 vs 0.1542 for Q4. No learned model beat
the dummy on ordinal MAE. Predictions stay in gitignored
`data/interim/phase8_predictions.parquet`.

**Phase 9.** Run `.venv\Scripts\python.exe -B scripts/optimize_regression.py`
after Phases 6 and 7.2. The [optimization report](../reports/phase9_optimization_report.md)
and matching JSON cover 24 predefined configurations, five frozen outer folds
and three inner participant folds. Each outer fold selected a different configuration.
Participant-macro MAE was 2.0454 versus 2.0640 for the median dummy. The paired
gain of 0.0185 was inconclusive (95% participant bootstrap interval −0.0686 to
0.1094). Pooled R² remained negative (−0.0531). All restricted searches had
higher macro MAE than the dummy, including participant-balanced training
(2.1022) and unweighted training (2.0674). The combined feature set had more
settings, so the feature comparisons do not isolate the temporal contribution.
Restricted macro MAE was 2.0685 for original, 2.0718 for combined and 2.2210
for compact predictors. Prior exploration of these development participants
may have influenced the grid and made performance estimates optimistic.

| Outer fold | Selected model | Predictors | Training weights | Parameter |
|---|---|---|---|---|
| 0 | ExtraTrees | Original | Balanced | Minimum leaf 5 |
| 1 | Ridge | Combined | Unweighted | Alpha 1000 |
| 2 | RandomForest | Compact | Unweighted | Minimum leaf 5 |
| 3 | ExtraTrees | Combined | Balanced | Minimum leaf 15 |
| 4 | ExtraTrees | Combined | Unweighted | Minimum leaf 15 |

Predictions stay in gitignored `data/interim/phase9_oof_predictions.parquet`.
The holdout was locked during development. Rare classes preclude reliable classification tuning.

**Phase 10.** Run `.venv\Scripts\python.exe -B scripts/forecast_q1.py`.
The [forecasting report](../reports/phase10_forecast_report.md) and JSON
counterpart cover 244 consecutive pairs from 22 development participants.
The forecast is issued at local day close for the last valid Q1 on the next
calendar day. No next-day sensor coverage is required. The pairing and cutoff
checks are independent of the predictor representation. Future sequence
models must preserve these boundaries and participant folds.

Persistence requires the origin-day Q1 at inference. If that score is
unavailable, the persistence result does not apply. The interval to the
target varies with response time. Days without next-day follow-up cannot
be scored, so performance may differ on days with missing reports.
Persistence's participant-macro
MAE was 1.3387 versus 1.9224 for the training median, a paired improvement
of 0.5837 (95% bootstrap interval 0.0325 to 1.1302). Ridge and ExtraTrees
both underperformed the median. These results are conditional on follow-up
and exploratory given two single-participant validation folds. They do not
establish sensor-only forecasting ability. Predictions stay in gitignored
`data/interim/phase10_forecast_oof.parquet`. No holdout evaluation was run.
The [forecasting notebook](../notebooks/07_forecasting_analysis.ipynb)
reads the saved aggregate JSON to visualize eligibility, validation support
and paired uncertainty. Python modules own alignment, fitting and scoring.

**Phase 11.** Run `.venv\Scripts\python.exe -B scripts/explain_regression.py`.
The [report](../reports/phase11_explainability_report.md) covers 318 validation
assessments from 22 development participants. Five fold-local fits per model
reproduced Phase 7 predictions. SHAP contributions plus the reference value
reconstructed each prediction. Heart rate ranked first by grouped permutation
for both models, but mean pairwise group rank correlations were only 0.2989
for Ridge and −0.0567 for ExtraTrees. Both models had negative pooled R².
These findings describe weak models. Correlated features, sparse folds and
unrealistic perturbations limit interpretation. No causal inference is supported.
Individual feature rankings were unstable across folds (mean pairwise
Spearman ρ of 0.0089 for Ridge and 0.0053 for ExtraTrees). Validation-only
permutations use the fitted training pipeline. SHAP 0.54.1 uses training
rows for Ridge and training path frequencies for ExtraTrees. The saved
contributions reconstruct all 636 out-of-fold predictions within tolerance.

The [notebook](../notebooks/08_explainable_ai.ipynb) and future read-only
consumers can use `fatigue.explain.regression.load_report()` for the aggregate
JSON, including scope, caveats, signed rankings, SHAP magnitudes and curves.
Keep local contributions and sensitivities in gitignored
`data/interim/phase11_local_explanations.parquet`. No holdout evaluation.

**Phase 12.** Run `.venv\Scripts\python.exe -B scripts/validate_recommendations.py`.
The [aggregate report](../reports/phase12_recommendation_report.md) and
[demonstration notebook](../notebooks/09_recommendation_analysis.ipynb)
cover 16 synthetic scenarios. These checks establish deterministic behavior
only. Six cases produced suggestions, seven abstained, two flagged invalid
inputs and one flagged a conflict. These counts reflect the chosen scenarios.
They do not estimate real-world frequencies, safety or wellness outcomes.
The [HSE](https://www.hse.gov.uk/msd/dse/work-routine.htm) supports screen
breaks and [NIMH](https://www.nimh.nih.gov/health/topics/caring-for-your-mental-health)
supports prioritizing tasks and relaxing activities. Neither source validates
the engine's decision rules.

`fatigue.recommend.wellness_rules.recommend(WellnessContext(...), RuleConfig(...))`
returns ordered, deduplicated decisions. Each decision exposes a JSON-compatible
`to_dict()` payload for presentation or retrieval. Preserve the status, source,
rationale and limitations. Invalid, conflicting and abstained decisions carry
no action. Model predictions never select recommendations.

Q1 retains its original no-fatigue anchor. The screen-work rule requires
explicit screen context plus a fatigue report or fully observed zero steps.
The caller supplies one completed window. Coverage is the fraction of expected
minute slots with recorded rows. Missingness is the fraction of those rows
without usable steps. Neither measure is a confidence score. The sources
support general suggestions, while rule eligibility and priority are project
choices. Phase 9 remains the reference for hyperparameter optimization and
the saved candidate grid. Future model comparisons should retain trial logs.

**Phase 13.** Run `.venv\Scripts\python.exe -B scripts/replay_wearables.py --speed 60`.
The [aggregate audit](../reports/phase13_replay_report.md) and
[notebook](../notebooks/10_realtime_simulation.ipynb) cover 512,117 cleaned
sensor events from 22 development participants. The virtual clock divides
elapsed event time by the speed multiplier without sleeping. Each participant
retains at most 5,760 minute rows. Ties process sensors before assessment
markers. Rejected events cannot revise a closed cutoff.

The replay reproduced 161 predictors at 318 retrospective assessment cutoffs,
including all missing positions. The source reads timing metadata without Q1
answers. Offline reference features enter only the separate parity check.
Timing availability in live use and absolute sensor alignment remain uncertain.
An assessment marker and adequate coverage are required for inference.
The current models are weak and no approved pipeline is available, so all
assessments abstained. No continuous fatigue estimate is supported.
Repeated runs produced byte-identical private assessment logs. Exact
comparison verified all 51,198 feature cells, including 2,157 missing
positions. Sensor events alone cannot request a prediction. A future
approved pipeline would still require an explicit assessment marker,
adequate coverage and compatible predictor names.

`Replay.process` accepts typed minute or assessment events and returns a
serializable dashboard event plus an optional private feature frame. Keep
participant events and frames private. Assessment logs stay in gitignored
`data/interim/phase13_replay.jsonl`. The recommendation engine receives only
observed context. The explanation field carries the aggregate Phase 11 caveat.

**Phase 14.** The [local dashboard](../app/README.md) uses a
[CC0 mesh](../app/ASSETS.md), a 30 FPS rendering cap and an SVG fallback.
The WebSocket serves a trailing window of at most 60 synthetic minute readings.
The replay stores only layout geometry locally. Development metrics, explanations
and replay quality come from aggregate reports. No participant logs or
holdout records are served. The final synthetic marker abstains. The wellness
view runs separate fictional check-ins with attributed suggestions.

**Phase 14.1.** [Motion controls](../app/README.md#motion-controls) apply
to the presentation layer only. The replay, inference gates, data sources
and evaluation protocol remain unchanged.

**Phase 15.** The approved scope combines personalized assessment and
recommendation integration in place of the optional v1.0 edge work.
[My check-in](../app/README.md#my-check-in) validates Q1–Q4 and shows
session history with optional local persistence and deletion. Only the
current Q1 and optional screen-work report enter the existing rules.
No personal baseline, severity threshold or prediction is inferred.
Run `.venv\Scripts\python.exe -B scripts/validate_assessments.py` for
the [synthetic API report](../reports/phase15_assessment_report.md).
Phase 17 scope review remains open.

**Phase 16.** See the [model card and frozen protocol](MODEL_CARD.md)
and [defect register](../reports/phase16_defects.md). Phase 17 has not started.

**Phase 16.1.** [Discovery and replay validation](../reports/phase16_validation.md#phase-161-discovery-audit)
separates development checks from 28 restricted comparisons. The ten-minute
single-client run passed at 960×640. The original holdout lock remained in force.

**Phase 16.3.** The [authorized final evaluation](../reports/phase16_3_holdout.md)
stopped at Phase 4 reconstruction before fitting or scoring. Renewed approval
was required for Phase 16.3.3.

**Phase 16.3.1–16.3.2.** [Reconstruction diagnostics and correction](../reports/phase16_3_1_diagnostics.md)
confirmed a lossless seconds-to-milliseconds difference in the day key.
The corrected comparison passed on all 389 rows without outcomes. The
original abort was preserved pending renewed authorization.

**Phase 16.3.3.** The [one-time renewed evaluation](../reports/phase16_3_3_holdout.md)
completed at 3039cc7 under the protocol frozen at 657939c. Extra Trees
participant-macro MAE was 2.1014 versus 2.0866 for the median baseline.
Gain was −0.0148 with a paired 95% interval of [−0.1192, 0.0775].
The primary criterion was not met. Ridge remains descriptive. Abstention
continues, inference is disabled and no rerun or Phase 17 work is authorized.

**Phase 16.4.** Final results approved. The holdout is permanently consumed.
No further tuning, model substitution or evaluation reruns may use this
cohort. Abstention is mandatory. Five clusters limit uncertainty estimates,
and sensor units and clock alignment remain unresolved. The desktop RAM
guard stopped the full-size soak. Only a smaller single-client run completed.
Concurrent load remains unverified. Opt-in check-in history is unencrypted.

## 12. Expansion strategy after v1.0

Complete the existing phases in their current order before considering these
options. They add no v1.0 milestones or dependencies.

| Future option | What to verify before adoption |
|---|---|
| Optional Edge AI (Advanced GenkiX) | Revisit lightweight inference after v1.0 with approved models, privacy checks and a device resource budget. |
| Additional datasets | Map units, timestamps, participant keys and label meanings during ingestion. Validate each dataset independently before pooling. |
| Deep learning and Transformers | Check that sequence coverage and participant counts support the model. Compare against simple baselines under grouped validation and measure memory and latency. |
| Retrieval-augmented generation (RAG) | Evaluate source quality and citation accuracy. Keep private sensor records out of retrieval indexes. |
| Agentic AI | Bound permitted actions and require human approval for external actions. Keep recommendation rules independently testable. |
| MLOps | Version data schemas, models and evaluation results. Test drift detection and rollback without exposing participant records. |

Prefer compatible feature and prediction formats so a new model can reuse
the recommendation and application layers. Any future evaluation needs
independent data and a new protocol.

*This roadmap is maintained as development progresses.*
