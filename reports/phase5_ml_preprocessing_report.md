# GenkiX - Phase 5 ML Preprocessing & Grouped Validation Report

Aggregate, privacy-reviewed summary. Participant-level split assignments live
only in the gitignored `data/interim/phase5_splits/`.

## Summary
- Assessments: **389** | participants: 27 | predictors: 128
- Development: 22 participants / 318 assessments
- Holdout: 5 participants / 71 assessments (participant fraction 0.1852, assessment fraction 0.1825)
- Folds: 5 | validation-size imbalance ratio: 1.804
- Holdout single-participant share (max): 0.4085
- Runtime: 2.0 s | traced peak 14.93 MB | process RSS 208.4 MB
- Fold-assignment hash: `81ecfcb74dc1d95a39771ca9ccbae55e`

## Split selection (frozen)
- Deterministic group-size-aware holdout: among all subsets of round(0.20 x n_participants) participants whose assessment share falls within +/-0.05 of HOLDOUT_FRACTION, keep the subset minimising single-participant dominance (largest participant assessment count), then absolute deviation from the 20% target, then ascending participant id. Uses ONLY participant ids and assessment counts - never the fatigue target, sensor values or model performance.

## Preprocessing pipelines
- Linear: median impute -> drop constant (VarianceThreshold=0) -> StandardScaler
- Tree: median impute -> drop constant (VarianceThreshold=0)
- Fit on training fold only: True

| Fold | n_train | n_val | n_in | n_out | dropped constant |
|---|---:|---:|---:|---:|---:|
| 0 | 226 | 92 | 128 | 125 | 3 |
| 1 | 248 | 70 | 128 | 125 | 3 |
| 2 | 266 | 52 | 128 | 125 | 3 |
| 3 | 265 | 53 | 128 | 125 | 3 |
| 4 | 267 | 51 | 128 | 125 | 3 |

Holdout (fit on all development): n_in 128 -> n_out 125 (dropped 3 constant)

## Validation
- group_separation: PASS
- fold_coverage: PASS
- finite_outputs: PASS
- feature_consistency: PASS
- reproducibility: PASS
- leakage_prevention: PASS

## Leakage controls
- predictors_exclude_ids_target_metadata: True
- preprocessing_fit_on_training_fold_only: True
- no_correlated_feature_removal: True
- no_supervised_feature_selection: True
- no_model_trained: True
- participant_level_artifacts_gitignored: True

## Evaluation plan (later modelling)
- metrics: MAE, RMSE, R2, Spearman
- aggregation: participant-macro: mean of per-participant metrics (each participant weighted equally)
- aggregation: assessment-weighted: pooled over all assessments (dense participants weighted more)

## Limitations
- No model is trained in Phase 5; these are reusable preprocessing/validation utilities.
- Sensor-clock alignment and EnergyExpenditure/GalvanicSkinResponse units remain UNVERIFIED.
- Holdout is a single deterministic participant-disjoint split; no performance-based tuning.
- Per-participant assessment counts are highly skewed; the group-size-aware rule caps single-participant dominance but the holdout still mixes participants with unequal assessment weight, so evaluation must report both participant-macro and assessment-weighted metrics (see evaluation_plan).
- Missing values are imputed per training fold (median); no global imputation.
