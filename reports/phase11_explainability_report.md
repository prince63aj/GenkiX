# Phase 11 — Q1 model explanations

Exploratory model behavior only. Neither causal effects nor personal advice. Correlated summaries can substitute for each other. Permutations and one-variable changes can create implausible combinations. Group shuffling preserves relationships within a channel but breaks relationships across groups.

318 development assessments, 22 participants, 128 original predictors. The five frozen folds reconstruct Phase 7 Ridge (alpha 100) and ExtraTrees (300 trees, depth 4, minimum leaf 5). All validation predictions matched saved values. The median dummy MAE was 2.064. Both models have negative pooled R². The small ExtraTrees MAE gain was inconclusive and subject to prior model selection.

## Reading the estimates

Importance is the increase in participant-macro MAE after shuffling validation rows five times within each fold. Positive values indicate worse predictions after shuffling. Negative values are retained. The same row order moves each channel's summaries together. Shuffling mixes people and days and can disrupt temporal structure.

Fold means are weighted by participant count. SD and mean pairwise Spearman rank correlation describe variation across five folds, not confidence intervals. Two validation folds contain only one person. Full signed rankings and group membership are in JSON. No participant-level values are published.

SHAP magnitudes average absolute Q1 contributions equally across participants. Ridge uses the training background with independent masking. ExtraTrees uses tree path frequencies. Attribution magnitude does not measure predictive benefit. Local sensitivity is predicted Q1 at training P75 minus P25 with other columns fixed. The report averages absolute changes. Partial dependence averages predictions over validation rows with equal participant weight at fold-specific training percentiles. Sensor timezone alignment remains uncertain.

## ridge

Participant-macro MAE 2.1558, pooled R² -0.4794.

Top features by signed increase in MAE. Mean fold rank correlation 0.0089.

| Name | Δ MAE | Fold SD | Positive folds | Top five folds |
|---|---:|---:|---:|---:|
| HR_range | 0.045239 | 0.042411 | 5 | 2 |
| BloodPulseWave_mean_3h | 0.033783 | 0.042753 | 2 | 1 |
| HR_max | 0.032799 | 0.049303 | 3 | 2 |
| n_valid_rows | 0.030557 | 0.028216 | 2 | 2 |
| BloodPulseWave_min | 0.026622 | 0.02605 | 4 | 2 |

Top groups by signed increase in MAE. Mean fold rank correlation 0.2989.

| Name | Δ MAE | Fold SD | Positive folds | Top five folds |
|---|---:|---:|---:|---:|
| HR | 0.179123 | 0.111926 | 5 | 5 |
| BloodPulseWave | 0.06052 | 0.045687 | 4 | 3 |
| coverage | 0.049464 | 0.064184 | 4 | 1 |
| ActivityCounts | 0.04724 | 0.0828 | 4 | 4 |
| HRV | 0.028556 | 0.064405 | 2 | 2 |

Largest mean absolute SHAP values in Q1 points

- missing_frac_continuous = 0.174199
- HR_range = 0.157076
- SkinTemperature_max = 0.139024
- HR_max = 0.135949
- RESP_mean_1h = 0.125046

| Probe | Mean absolute sensitivity | P10 | P25 | P50 | P75 | P90 |
|---|---:|---:|---:|---:|---:|---:|
| HR_mean | 0.025449 | 4.139232 | 4.127384 | 4.11616 | 4.105102 | 4.093799 |
| SkinTemperature_mean | 0.065006 | 4.161124 | 4.134599 | 4.104396 | 4.075773 | 4.054468 |

## extra_trees

Participant-macro MAE 2.0537, pooled R² -0.0312.

Top features by signed increase in MAE. Mean fold rank correlation 0.0053.

| Name | Δ MAE | Fold SD | Positive folds | Top five folds |
|---|---:|---:|---:|---:|
| HR_median | 0.004206 | 0.007968 | 4 | 3 |
| SkinTemperature_max | 0.002863 | 0.001696 | 5 | 2 |
| HR_min | 0.002693 | 0.006035 | 4 | 3 |
| GalvanicSkinResponse_mean_3h | 0.00266 | 0.003316 | 4 | 1 |
| BloodPerfusion_mean_3h | 0.00247 | 0.00279 | 4 | 1 |

Top groups by signed increase in MAE. Mean fold rank correlation -0.0567.

| Name | Δ MAE | Fold SD | Positive folds | Top five folds |
|---|---:|---:|---:|---:|
| HR | 0.007857 | 0.019457 | 3 | 3 |
| BloodPulseWave | 0.005147 | 0.014879 | 3 | 3 |
| Barometer | 0.003403 | 0.01463 | 3 | 3 |
| HRV | 0.002864 | 0.011143 | 2 | 2 |
| GalvanicSkinResponse | 0.002568 | 0.008757 | 2 | 2 |

Largest mean absolute SHAP values in Q1 points

- RESP_mean = 0.024848
- HR_median = 0.023459
- BloodPulseWave_mean = 0.022852
- BloodPulseWave_median = 0.021081
- HR_min = 0.018645

| Probe | Mean absolute sensitivity | P10 | P25 | P50 | P75 | P90 |
|---|---:|---:|---:|---:|---:|---:|
| HR_mean | 0.029097 | 4.032458 | 4.011627 | 3.991663 | 3.982697 | 3.981021 |
| SkinTemperature_mean | 0.006888 | 3.992524 | 3.992301 | 3.989734 | 3.989796 | 3.99378 |

Runtime 6.54 s. Peak process RSS 235.31640625 MB.
