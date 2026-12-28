# Phase 7.2 — Temporal features (development only)

318 assessments, 22 participants, 128 original + 33 new = 161 predictors.
New cells missing: 12.20%. Frozen fold hash `81ecfcb74dc1d95a39771ca9ccbae55e`.
Build and analysis: 2.115 s, peak process RSS 151.49609375 MB.

## History and cold start

Counts refer to assessments. Cold start means no qualifying previous-day channel. Recent signal means at least one usable rolling SD, slope or change. Recent features can work without history. Personal deviations require three consecutive prior days and current coverage. Availability does not establish predictive utility.

- previous_day_any = 295
- previous_day_all = 286
- personal_any = 254
- personal_all = 244
- no_personal_baseline = 64
- cold_start = 23
- cold_start_with_recent_signal = 21
- recent_signal = 293

## Redundancy

Absolute Spearman correlation ≥ 0.95 with at least 30 shared observations, including comparisons to Phase 4. Gap duration describes contiguous outages, unlike row counts. No supervised selection or imputation.

- longest_gap_3h_min / n_rows_3h = -0.9864

## Missingness by feature

| Predictor | Missing | Fraction |
|---|---:|---:|
| selected_missing_1h | 0 | 0.0% |
| longest_gap_3h_min | 0 | 0.0% |
| last_seen_3h_min | 13 | 4.1% |
| previous_day_coverage | 0 | 0.0% |
| history_streak_days | 0 | 0.0% |
| HR_coverage_3h | 0 | 0.0% |
| HR_std_1h | 44 | 13.8% |
| HR_delta_1h | 55 | 17.3% |
| HR_slope_3h | 33 | 10.4% |
| HR_prev_day_mean | 23 | 7.2% |
| HR_dev_3d | 65 | 20.4% |
| HRV_coverage_3h | 0 | 0.0% |
| HRV_std_1h | 85 | 26.7% |
| HRV_delta_1h | 117 | 36.8% |
| HRV_slope_3h | 80 | 25.2% |
| HRV_prev_day_mean | 32 | 10.1% |
| HRV_dev_3d | 74 | 23.3% |
| RESP_coverage_3h | 0 | 0.0% |
| RESP_std_1h | 46 | 14.5% |
| RESP_delta_1h | 60 | 18.9% |
| RESP_slope_3h | 36 | 11.3% |
| RESP_prev_day_mean | 23 | 7.2% |
| RESP_dev_3d | 66 | 20.8% |
| SkinTemperature_std_1h | 43 | 13.5% |
| SkinTemperature_delta_1h | 53 | 16.7% |
| SkinTemperature_slope_3h | 31 | 9.7% |
| SkinTemperature_prev_day_mean | 23 | 7.2% |
| SkinTemperature_dev_3d | 64 | 20.1% |
| ActivityCounts_std_1h | 43 | 13.5% |
| ActivityCounts_delta_1h | 53 | 16.7% |
| ActivityCounts_slope_3h | 31 | 9.7% |
| ActivityCounts_prev_day_mean | 23 | 7.2% |
| ActivityCounts_dev_3d | 64 | 20.1% |

Sensor UTC alignment remains unverified. See the [data dictionary](../docs/DATA_DICTIONARY.md) for coverage rules and unit limitations.
