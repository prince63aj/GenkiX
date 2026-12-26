# GenkiX - Phase 6 Baseline Regression Models Report

Aggregate, privacy-reviewed summary. OOF predictions are stored only in the
gitignored `data/interim/`. Holdout assessments are never used.

## Summary
- Development: **318** assessments / 22 participants | 5-fold GroupKFold
- Primary metric: `participant_macro_mae` | best model: **dummy_median** (2.064)
- Reproducible: True | runtime 1.112 s | traced peak 8.61 MB | process RSS 206.0 MB

## Model comparison (OOF, development only)
| Model | pooled MAE | pooled RMSE | pooled R2 | P-macro MAE | P-macro RMSE | fold MAE std | train/OOF MAE ratio | out of 1-10 | beats dummies |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:--:|
| dummy_mean | 1.7128 | 2.0855 | -0.0342 | 2.0772 | 2.2851 | 0.352 | 0.9798 | 0 | no |
| dummy_median | 1.827 | 2.1985 | -0.1493 | 2.064 | 2.2868 | 0.1782 | 0.9078 | 0 | no |
| linear | 3.1118 | 4.5447 | -3.9113 | 2.8345 | 3.5633 | 0.9995 | 0.3389 | 50 | no |
| ridge | 2.6802 | 4.2584 | -3.3121 | 2.749 | 3.5828 | 0.7124 | 0.4131 | 30 | no |

## Per-fold metrics
### dummy_mean
| Fold | n_val | participants | MAE | RMSE | R2 | P-macro MAE |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 92 | 1 | 1.1105 | 1.4472 | -0.3156 | 1.1105 |
| 1 | 70 | 1 | 1.9615 | 2.3049 | -0.0348 | 1.9615 |
| 2 | 52 | 4 | 1.9808 | 2.2913 | -0.0387 | 2.1558 |
| 3 | 53 | 8 | 2.0931 | 2.4406 | -0.0 | 2.0425 |
| 4 | 51 | 8 | 1.7896 | 2.123 | -0.2829 | 2.2079 |
### dummy_median
| Fold | n_val | participants | MAE | RMSE | R2 | P-macro MAE |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 92 | 1 | 1.6196 | 2.0189 | -1.5603 | 1.6196 |
| 1 | 70 | 1 | 1.9143 | 2.2804 | -0.0129 | 1.9143 |
| 2 | 52 | 4 | 1.9808 | 2.2913 | -0.0387 | 2.1558 |
| 3 | 53 | 8 | 2.0755 | 2.4418 | -0.001 | 2.0312 |
| 4 | 51 | 8 | 1.6667 | 2.0244 | -0.1664 | 2.125 |
### linear
| Fold | n_val | participants | MAE | RMSE | R2 | P-macro MAE |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 92 | 1 | 4.2535 | 5.9517 | -21.2501 | 4.2535 |
| 1 | 70 | 1 | 2.013 | 2.4868 | -0.2045 | 2.013 |
| 2 | 52 | 4 | 2.2226 | 2.8143 | -0.567 | 2.0623 |
| 3 | 53 | 8 | 2.3918 | 2.9849 | -0.4958 | 2.2823 |
| 4 | 51 | 8 | 4.2155 | 6.2499 | -10.1183 | 3.6982 |
### ridge
| Fold | n_val | participants | MAE | RMSE | R2 | P-macro MAE |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 92 | 1 | 3.1038 | 4.2442 | -10.3147 | 3.1038 |
| 1 | 70 | 1 | 1.9188 | 2.3657 | -0.0901 | 1.9188 |
| 2 | 52 | 4 | 2.0996 | 2.649 | -0.3884 | 2.1559 |
| 3 | 53 | 8 | 2.3974 | 2.9562 | -0.4672 | 2.33 |
| 4 | 51 | 8 | 3.847 | 7.5272 | -15.1271 | 3.524 |

## Flags
- Possibly overfitting (train/OOF MAE ratio < 0.5): linear, ridge
- Predictions outside the 1-10 scale are counted per model above.

## Limitations
- Baselines only - no hyperparameter tuning or advanced models.
- Holdout (71 assessments / 5 participants) is deliberately NOT evaluated; all reported metrics are out-of-fold on development participants.
- Sensor-clock alignment and EnergyExpenditure/GalvanicSkinResponse units remain UNVERIFIED.
- Skewed per-participant assessment counts: participant-macro MAE is primary, pooled MAE is reported alongside.
