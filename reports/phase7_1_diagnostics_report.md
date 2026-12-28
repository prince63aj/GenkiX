# GenkiX - Phase 7.1 Model Performance Diagnostics

Aggregate, privacy-reviewed. Development data only (318 assessments / 22 participants);
holdout never used; models not retrained.

## Summary
- Target `Q1_fatigue`: mean 4.0723, median 4.0, IQR 2.0-6.0, range 1.0-10.0, sd 2.054
- Variance split: **38% between** / 62% within-participant (ICC-like 0.3766)
- Strongest associations: pooled |rho| = 0.2898, within-participant |rho| = 0.2359 (weak)
- Extra Trees pooled MAE 1.7121 | bias -0.0631
- Paired vs dummy_median: 0.5% participant-macro MAE, 95% CI [-0.067, 0.0912], excludes 0: False
- Permutation importance: **deferred** | runtime 0.5 s | traced 6.05 MB | RSS 212.2 MB

## 1. Within/between-participant variability
- Total SS 1337.3365 = between 503.6268 + within 833.7097
- Assumptions: One-way variance decomposition with participants as the single grouping factor: between = weighted squared deviations of participant means, within = residual. Unequal participant sizes are handled exactly via weighted sums of squares. It ignores time ordering / repeated-measures dependence within a participant, and 'icc_like' is the between share, not a mixed-model ICC.

## 2. Feature-target associations (descriptive)
| Rank | Pooled feature | rho | Within-participant feature | rho |
|---:|---|---:|---|---:|
| 1 | HR_min | -0.2898 | SkinTemperature_max | 0.2359 |
| 2 | HR_median | -0.2591 | EnergyExpenditure_mean_1h | -0.1757 |
| 3 | BloodPulseWave_median | -0.2456 | SkinTemperature_mean | 0.1727 |
| 4 | RESP_mean | -0.2405 | Barometer_max | 0.1665 |
| 5 | BloodPulseWave_mean | -0.2402 | EnergyExpenditure_mean_3h | -0.1663 |
| 6 | HR_mean | -0.2333 | EnergyExpenditure_mean | -0.1621 |
| 7 | window_minutes | -0.2247 | Barometer_median | 0.1597 |
| 8 | RESP_median | -0.2247 | Barometer_mean | 0.1577 |
| 9 | RESP_mean_3h | -0.2136 | SkinTemperature_median | 0.1548 |
| 10 | assessment_hour | -0.2054 | EnergyExpenditure_median | -0.1505 |

## 3. Extra Trees residuals (by fatigue score)
| Bin | n | mean residual | MAE |
|---|---:|---:|---:|
| 1-2 | 36 | -3.1932 | 3.1932 |
| 2-3 | 45 | -2.0339 | 2.0339 |
| 3-4 | 54 | -1.1744 | 1.1744 |
| 4-5 | 56 | -0.1798 | 0.2613 |
| 5-6 | 45 | 0.8421 | 0.8421 |
| 6-7 | 44 | 1.8948 | 1.8948 |
| 7-8 | 19 | 2.8887 | 2.8887 |
| 8-9 | 12 | 3.9267 | 3.9267 |
| 9-10 | 5 | 4.9627 | 4.9627 |
| 10-11 | 2 | 5.911 | 5.911 |

Participant-level MAE (aggregate): mean 2.0537, median 1.9853, range 0.7359-5.8741.

## 4. Paired comparison vs dummy_median
- participant-macro MAE: Extra Trees 2.0537 vs dummy 2.064
- paired gap 0.0102 (~0.5%), 95% CI [-0.067, 0.0912], ET better in 58% of 2000 resamples
- post-selection bias: Extra Trees was chosen as the best of 14 (model x feature-set) candidates on these same OOF predictions, so this interval is optimistic and too narrow; the true generalisation gap is likely smaller and the comparison is exploratory.

## 5. Permutation importance
- deferred: No fitted fold models are persisted and Phase-7.1 forbids retraining, so validation-fold permutation importance cannot be computed now; defer to a phase that can refit fold models.

## 6. Recommendations for Phase 8 / Phase 9
- Fatigue variance is 38% between- and 62% within-participant: within-participant variation dominates, so Phase 8 should add temporal dynamics (rolling/lagged sensor windows) to capture state changes over time.
- Strongest single-feature associations are weak (pooled |rho|=0.2898, within-participant |rho|=0.2359); no single predictor explains fatigue, so Phase 8 should engineer richer domain/temporal features rather than rely on one channel.
- Pooled mean residual is -0.0631 (systematic bias ~0 suggests miscalibration is not the main issue); Phase 9 should prioritise variance reduction (regularised/non-linear models with grouped validation) over simple re-centring.
- Residuals vary across sensor-coverage and missingness quartiles, so Phase 8 should add data-quality features (coverage, gap length) and Phase 9 should consider quality-aware sample weighting.
- The Extra Trees vs Dummy-Median gap is only ~0.5% and not statistically established, so Phase 9 should treat all candidates as exploratory and require a separate, untouched evaluation before any model is selected.

## Caveats
- All feature-target relationships are observed associations, not causal explanations.
- No holdout evaluation; no retraining, tuning or split changes.
- Participant-level diagnostics are stored only in gitignored data/interim/.
