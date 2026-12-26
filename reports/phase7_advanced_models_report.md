# GenkiX - Phase 7 Advanced Regression Models Report

Aggregate, privacy-reviewed summary. OOF predictions are stored only in the
gitignored `data/interim/`. Holdout assessments are never used.

## Summary
- Development: **318** assessments / 22 participants | 5-fold GroupKFold
- Feature sets: full = 128 predictors, compact = 36 domain-informed predictors
- Primary metric: `participant_macro_mae` | Phase-6 dummy benchmark: **2.064** (dummy_mean 2.0772, dummy_median 2.064)
- Best candidate: **extra_trees@full** (2.0537), improvement vs benchmark 0.0103 (~0.5%, NOT statistically established)
- Models beating benchmark: 1 / 14
- Reproducible: True | runtime 108.859 s | traced peak 11.8 MB | process RSS 195.4 MB

> Rankings are **exploratory** pending later validation. Negative results are kept.

## Model comparison (OOF, development only, best first)
| Rank | Model@features | n_feat | pooled MAE | pooled RMSE | pooled R2 | P-macro MAE | P-macro RMSE | fold MAE std | train/OOF ratio | out of 1-10 | beats dummy |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|
| 1 | extra_trees@full | 128 | 1.7121 | 2.0824 | -0.0312 | 2.0537 | 2.2647 | 0.3644 | 0.8494 | 0 | yes |
| 2 | extra_trees@compact | 36 | 1.7147 | 2.0945 | -0.0431 | 2.0797 | 2.2915 | 0.3698 | 0.8866 | 0 | no |
| 3 | svr@full | 128 | 1.7964 | 2.1825 | -0.1326 | 2.0833 | 2.3061 | 0.3702 | 0.6521 | 0 | no |
| 4 | random_forest@full | 128 | 1.7517 | 2.1152 | -0.0639 | 2.0845 | 2.3008 | 0.3543 | 0.7051 | 0 | no |
| 5 | random_forest@compact | 36 | 1.7653 | 2.1445 | -0.0936 | 2.1429 | 2.3593 | 0.3598 | 0.723 | 0 | no |
| 6 | lasso@full | 128 | 1.8887 | 2.3302 | -0.2912 | 2.1543 | 2.4024 | 0.2372 | 0.7604 | 5 | no |
| 7 | svr@compact | 36 | 1.8144 | 2.2216 | -0.1736 | 2.1557 | 2.3939 | 0.382 | 0.7074 | 0 | no |
| 8 | ridge@full | 128 | 1.968 | 2.4943 | -0.4794 | 2.1558 | 2.4779 | 0.1722 | 0.6718 | 5 | no |
| 9 | lasso@compact | 36 | 1.8958 | 2.3013 | -0.2593 | 2.1696 | 2.4098 | 0.2015 | 0.8349 | 1 | no |
| 10 | elasticnet@full | 128 | 1.9821 | 2.5509 | -0.5473 | 2.1704 | 2.4699 | 0.1737 | 0.6831 | 7 | no |
| 11 | ridge@compact | 36 | 1.8887 | 2.2704 | -0.2257 | 2.1776 | 2.4221 | 0.2107 | 0.8163 | 0 | no |
| 12 | elasticnet@compact | 36 | 1.9416 | 2.3392 | -0.3012 | 2.1959 | 2.4495 | 0.1657 | 0.7909 | 5 | no |
| 13 | hist_gradient_boosting@full | 128 | 1.8855 | 2.314 | -0.2732 | 2.244 | 2.5132 | 0.3492 | 0.1992 | 0 | no |
| 14 | hist_gradient_boosting@compact | 36 | 1.9815 | 2.4 | -0.3697 | 2.2951 | 2.5532 | 0.308 | 0.2947 | 0 | no |

## Flags
- Possibly overfitting (train/OOF MAE ratio < 0.5): hist_gradient_boosting@full, hist_gradient_boosting@compact
- Predictions outside the 1-10 scale are counted per model above.
- Models beating the dummy benchmark: 1.

## Limitations
- Fixed conservative hyperparameters only - no tuning, no deep learning.
- Holdout (71 assessments / 5 participants) is deliberately NOT evaluated; all reported metrics are out-of-fold on development participants.
- The compact feature subset is domain-informed and fixed a priori (never target-derived); any future data-driven selection must occur inside training folds.
- Negative results are preserved and model rankings are EXPLORATORY until later validation.
- The best improvement is tiny (~0.5% participant-macro MAE) and is NOT statistically established; no significance testing was performed.
- Skewed per-participant assessment counts: participant-macro MAE is primary, pooled MAE alongside.
- xgboost available: False (optional dependency).
