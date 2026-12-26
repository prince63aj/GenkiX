# GenkiX - Phase 4 Feature Engineering Report

Aggregate, privacy-reviewed summary. Participant-level feature values live
only in the gitignored Parquet (`data/processed/features_assessment.parquet`).

## Summary
- Assessments (rows): **389** from 27 participants
- Predictor features: **128** | total columns: 133
- Basis: utc | coverage threshold: 0.2
- Runtime: 7.92 s | traced peak 35.4 MB | process RSS 205.3 MB
- Content hash: `d9cd8334ca22e8128be689ed02d1b4ed` | parquet md5: `2697e874e0afb53adba6df24b8ba9aa3`

## Validation
- Passed: **True** | duplicates: 0 | target in 1-10: True
- Leaked non-predictors: none

## Feature analysis
- Predictors with any missing: 62 | mean missing fraction: 0.0276 | max: 0.3342
- Constant features (flagged, kept): 3 -> ActivityCounts_min, Steps_median, Steps_min
- Redundant pairs (|Pearson r| >= 0.95, flagged, kept): 16

## Leakage controls
- pre_assessment_only: True
- timezone_assumption: sensor wall-clock == UTC (primary); local basis is a documented sensitivity only
- ids_and_answers_excluded_from_predictors: True
- ids_retained_for_grouped_validation: ['SubjectID']
- global_imputation_scaling_or_selection: False
- missing_values_preserved: True

## Validation status
- feature_calculations: PASS
- unique_assessment_rows: PASS
- target_alignment: PASS
- missingness_reported: PASS
- constant_features_flagged: PASS
- reproducibility: PASS
- raw_data_unmodified: PASS

## Limitations
- Sensor-clock alignment remains UNVERIFIED; the local-basis sensitivity is documented in Phase 3.
- EnergyExpenditure and GalvanicSkinResponse units remain UNVERIFIED.
- Missing values are preserved as NaN by design; imputation/scaling belong inside training folds (Phase 5+).
- Constant/redundant features are flagged only; no automatic removal.

## Feature dictionary

| Feature | Description | Unit | Leakage |
|---|---|---|---|
| `SubjectID` | Participant id (GROUPED validation only) | - | identifier |
| `day` | Assessment local calendar day | date | identifier |
| `Q1_fatigue` | Q1 fatigue (last valid answer of the day) | 1-10 | TARGET |
| `basis` | Sensor-clock interpretation | - | metadata |
| `tz_offset_hours` | PRO timezone offset vs UTC | h | metadata |
| `assessment_hour` | Hour of the assessment cutoff (local) | 0-23 | pre-assessment timing |
| `assessment_dow` | Day of week of the assessment (Mon=0) | 0-6 | pre-assessment timing |
| `window_minutes` | Pre-assessment window length (midnight->cutoff) | min | pre-assessment timing |
| `n_window_rows` | Eligible pre-assessment sensor rows | rows | pre-assessment |
| `n_valid_rows` | Pre-assessment rows with >=1 finite channel | rows | pre-assessment |
| `pre_assessment_coverage` | Coverage = n_valid_rows / window_minutes | ratio | pre-assessment |
| `missing_frac_continuous` | Fraction of missing continuous cells in window | ratio | pre-assessment |
| `Steps_sum` | Pre-assessment summed Steps | steps/min | pre-assessment |
| `ActivityCounts_sum` | Pre-assessment summed ActivityCounts | unitless | pre-assessment |
| `EnergyExpenditure_sum` | Pre-assessment summed EnergyExpenditure | kCal/day (nominal, UNVERIFIED) | pre-assessment |
| `n_rows_1h` | Pre-assessment rows in the last 1 h | rows | pre-assessment |
| `n_rows_3h` | Pre-assessment rows in the last 3 h | rows | pre-assessment |
| `ActivityCounts_mean` | ActivityCounts pre-window mean | unitless | pre-assessment |
| `ActivityCounts_median` | ActivityCounts pre-window median | unitless | pre-assessment |
| `ActivityCounts_std` | ActivityCounts pre-window std (ddof=1) | unitless | pre-assessment |
| `ActivityCounts_min` | ActivityCounts pre-window min | unitless | pre-assessment |
| `ActivityCounts_max` | ActivityCounts pre-window max | unitless | pre-assessment |
| `ActivityCounts_iqr` | ActivityCounts pre-window inter-quartile range | unitless | pre-assessment |
| `ActivityCounts_range` | ActivityCounts max - min | unitless | pre-assessment |
| `ActivityCounts_cv` | ActivityCounts coefficient of variation (std/mean), ratio scale only | unitless | pre-assessment |
| `ActivityCounts_mean_1h` | ActivityCounts mean over the recent 1 h (NaN if coverage < 20%) | unitless | pre-assessment |
| `ActivityCounts_mean_3h` | ActivityCounts mean over the recent 3 h (NaN if coverage < 20%) | unitless | pre-assessment |
| `Barometer_mean` | Barometer pre-window mean | hPa (mbar) | pre-assessment |
| `Barometer_median` | Barometer pre-window median | hPa (mbar) | pre-assessment |
| `Barometer_std` | Barometer pre-window std (ddof=1) | hPa (mbar) | pre-assessment |
| `Barometer_min` | Barometer pre-window min | hPa (mbar) | pre-assessment |
| `Barometer_max` | Barometer pre-window max | hPa (mbar) | pre-assessment |
| `Barometer_iqr` | Barometer pre-window inter-quartile range | hPa (mbar) | pre-assessment |
| `Barometer_range` | Barometer max - min | hPa (mbar) | pre-assessment |
| `Barometer_cv` | Barometer coefficient of variation (std/mean), ratio scale only | hPa (mbar) | pre-assessment |
| `Barometer_mean_1h` | Barometer mean over the recent 1 h (NaN if coverage < 20%) | hPa (mbar) | pre-assessment |
| `Barometer_mean_3h` | Barometer mean over the recent 3 h (NaN if coverage < 20%) | hPa (mbar) | pre-assessment |
| `BloodPerfusion_mean` | BloodPerfusion pre-window mean | unitless (% change) | pre-assessment |
| `BloodPerfusion_median` | BloodPerfusion pre-window median | unitless (% change) | pre-assessment |
| `BloodPerfusion_std` | BloodPerfusion pre-window std (ddof=1) | unitless (% change) | pre-assessment |
| `BloodPerfusion_min` | BloodPerfusion pre-window min | unitless (% change) | pre-assessment |
| `BloodPerfusion_max` | BloodPerfusion pre-window max | unitless (% change) | pre-assessment |
| `BloodPerfusion_iqr` | BloodPerfusion pre-window inter-quartile range | unitless (% change) | pre-assessment |
| `BloodPerfusion_range` | BloodPerfusion max - min | unitless (% change) | pre-assessment |
| `BloodPerfusion_cv` | BloodPerfusion coefficient of variation (std/mean), ratio scale only | unitless (% change) | pre-assessment |
| `BloodPerfusion_mean_1h` | BloodPerfusion mean over the recent 1 h (NaN if coverage < 20%) | unitless (% change) | pre-assessment |
| `BloodPerfusion_mean_3h` | BloodPerfusion mean over the recent 3 h (NaN if coverage < 20%) | unitless (% change) | pre-assessment |
| `BloodPulseWave_mean` | BloodPulseWave pre-window mean | unitless | pre-assessment |
| `BloodPulseWave_median` | BloodPulseWave pre-window median | unitless | pre-assessment |
| `BloodPulseWave_std` | BloodPulseWave pre-window std (ddof=1) | unitless | pre-assessment |
| `BloodPulseWave_min` | BloodPulseWave pre-window min | unitless | pre-assessment |
| `BloodPulseWave_max` | BloodPulseWave pre-window max | unitless | pre-assessment |
| `BloodPulseWave_iqr` | BloodPulseWave pre-window inter-quartile range | unitless | pre-assessment |
| `BloodPulseWave_range` | BloodPulseWave max - min | unitless | pre-assessment |
| `BloodPulseWave_cv` | BloodPulseWave coefficient of variation (std/mean), ratio scale only | unitless | pre-assessment |
| `BloodPulseWave_mean_1h` | BloodPulseWave mean over the recent 1 h (NaN if coverage < 20%) | unitless | pre-assessment |
| `BloodPulseWave_mean_3h` | BloodPulseWave mean over the recent 3 h (NaN if coverage < 20%) | unitless | pre-assessment |
| `EnergyExpenditure_mean` | EnergyExpenditure pre-window mean | kCal/day (nominal, UNVERIFIED) | pre-assessment |
| `EnergyExpenditure_median` | EnergyExpenditure pre-window median | kCal/day (nominal, UNVERIFIED) | pre-assessment |
| `EnergyExpenditure_std` | EnergyExpenditure pre-window std (ddof=1) | kCal/day (nominal, UNVERIFIED) | pre-assessment |
| `EnergyExpenditure_min` | EnergyExpenditure pre-window min | kCal/day (nominal, UNVERIFIED) | pre-assessment |
| `EnergyExpenditure_max` | EnergyExpenditure pre-window max | kCal/day (nominal, UNVERIFIED) | pre-assessment |
| `EnergyExpenditure_iqr` | EnergyExpenditure pre-window inter-quartile range | kCal/day (nominal, UNVERIFIED) | pre-assessment |
| `EnergyExpenditure_range` | EnergyExpenditure max - min | kCal/day (nominal, UNVERIFIED) | pre-assessment |
| `EnergyExpenditure_cv` | EnergyExpenditure coefficient of variation (std/mean), ratio scale only | kCal/day (nominal, UNVERIFIED) | pre-assessment |
| `EnergyExpenditure_mean_1h` | EnergyExpenditure mean over the recent 1 h (NaN if coverage < 20%) | kCal/day (nominal, UNVERIFIED) | pre-assessment |
| `EnergyExpenditure_mean_3h` | EnergyExpenditure mean over the recent 3 h (NaN if coverage < 20%) | kCal/day (nominal, UNVERIFIED) | pre-assessment |
| `GalvanicSkinResponse_mean` | GalvanicSkinResponse pre-window mean | uS (assumed, UNVERIFIED) | pre-assessment |
| `GalvanicSkinResponse_median` | GalvanicSkinResponse pre-window median | uS (assumed, UNVERIFIED) | pre-assessment |
| `GalvanicSkinResponse_std` | GalvanicSkinResponse pre-window std (ddof=1) | uS (assumed, UNVERIFIED) | pre-assessment |
| `GalvanicSkinResponse_min` | GalvanicSkinResponse pre-window min | uS (assumed, UNVERIFIED) | pre-assessment |
| `GalvanicSkinResponse_max` | GalvanicSkinResponse pre-window max | uS (assumed, UNVERIFIED) | pre-assessment |
| `GalvanicSkinResponse_iqr` | GalvanicSkinResponse pre-window inter-quartile range | uS (assumed, UNVERIFIED) | pre-assessment |
| `GalvanicSkinResponse_range` | GalvanicSkinResponse max - min | uS (assumed, UNVERIFIED) | pre-assessment |
| `GalvanicSkinResponse_cv` | GalvanicSkinResponse coefficient of variation (std/mean), ratio scale only | uS (assumed, UNVERIFIED) | pre-assessment |
| `GalvanicSkinResponse_mean_1h` | GalvanicSkinResponse mean over the recent 1 h (NaN if coverage < 20%) | uS (assumed, UNVERIFIED) | pre-assessment |
| `GalvanicSkinResponse_mean_3h` | GalvanicSkinResponse mean over the recent 3 h (NaN if coverage < 20%) | uS (assumed, UNVERIFIED) | pre-assessment |
| `HR_mean` | HR pre-window mean | bpm | pre-assessment |
| `HR_median` | HR pre-window median | bpm | pre-assessment |
| `HR_std` | HR pre-window std (ddof=1) | bpm | pre-assessment |
| `HR_min` | HR pre-window min | bpm | pre-assessment |
| `HR_max` | HR pre-window max | bpm | pre-assessment |
| `HR_iqr` | HR pre-window inter-quartile range | bpm | pre-assessment |
| `HR_range` | HR max - min | bpm | pre-assessment |
| `HR_cv` | HR coefficient of variation (std/mean), ratio scale only | bpm | pre-assessment |
| `HR_mean_1h` | HR mean over the recent 1 h (NaN if coverage < 20%) | bpm | pre-assessment |
| `HR_mean_3h` | HR mean over the recent 3 h (NaN if coverage < 20%) | bpm | pre-assessment |
| `HRV_mean` | HRV pre-window mean | ms (RMSSD) | pre-assessment |
| `HRV_median` | HRV pre-window median | ms (RMSSD) | pre-assessment |
| `HRV_std` | HRV pre-window std (ddof=1) | ms (RMSSD) | pre-assessment |
| `HRV_min` | HRV pre-window min | ms (RMSSD) | pre-assessment |
| `HRV_max` | HRV pre-window max | ms (RMSSD) | pre-assessment |
| `HRV_iqr` | HRV pre-window inter-quartile range | ms (RMSSD) | pre-assessment |
| `HRV_range` | HRV max - min | ms (RMSSD) | pre-assessment |
| `HRV_cv` | HRV coefficient of variation (std/mean), ratio scale only | ms (RMSSD) | pre-assessment |
| `HRV_mean_1h` | HRV mean over the recent 1 h (NaN if coverage < 20%) | ms (RMSSD) | pre-assessment |
| `HRV_mean_3h` | HRV mean over the recent 3 h (NaN if coverage < 20%) | ms (RMSSD) | pre-assessment |
| `RESP_mean` | RESP pre-window mean | breaths/min | pre-assessment |
| `RESP_median` | RESP pre-window median | breaths/min | pre-assessment |
| `RESP_std` | RESP pre-window std (ddof=1) | breaths/min | pre-assessment |
| `RESP_min` | RESP pre-window min | breaths/min | pre-assessment |
| `RESP_max` | RESP pre-window max | breaths/min | pre-assessment |
| `RESP_iqr` | RESP pre-window inter-quartile range | breaths/min | pre-assessment |
| `RESP_range` | RESP max - min | breaths/min | pre-assessment |
| `RESP_cv` | RESP coefficient of variation (std/mean), ratio scale only | breaths/min | pre-assessment |
| `RESP_mean_1h` | RESP mean over the recent 1 h (NaN if coverage < 20%) | breaths/min | pre-assessment |
| `RESP_mean_3h` | RESP mean over the recent 3 h (NaN if coverage < 20%) | breaths/min | pre-assessment |
| `Steps_mean` | Steps pre-window mean | steps/min | pre-assessment |
| `Steps_median` | Steps pre-window median | steps/min | pre-assessment |
| `Steps_std` | Steps pre-window std (ddof=1) | steps/min | pre-assessment |
| `Steps_min` | Steps pre-window min | steps/min | pre-assessment |
| `Steps_max` | Steps pre-window max | steps/min | pre-assessment |
| `Steps_iqr` | Steps pre-window inter-quartile range | steps/min | pre-assessment |
| `Steps_range` | Steps max - min | steps/min | pre-assessment |
| `Steps_cv` | Steps coefficient of variation (std/mean), ratio scale only | steps/min | pre-assessment |
| `Steps_mean_1h` | Steps mean over the recent 1 h (NaN if coverage < 20%) | steps/min | pre-assessment |
| `Steps_mean_3h` | Steps mean over the recent 3 h (NaN if coverage < 20%) | steps/min | pre-assessment |
| `SkinTemperature_mean` | SkinTemperature pre-window mean | degC | pre-assessment |
| `SkinTemperature_median` | SkinTemperature pre-window median | degC | pre-assessment |
| `SkinTemperature_std` | SkinTemperature pre-window std (ddof=1) | degC | pre-assessment |
| `SkinTemperature_min` | SkinTemperature pre-window min | degC | pre-assessment |
| `SkinTemperature_max` | SkinTemperature pre-window max | degC | pre-assessment |
| `SkinTemperature_iqr` | SkinTemperature pre-window inter-quartile range | degC | pre-assessment |
| `SkinTemperature_range` | SkinTemperature max - min | degC | pre-assessment |
| `SkinTemperature_mean_1h` | SkinTemperature mean over the recent 1 h (NaN if coverage < 20%) | degC | pre-assessment |
| `SkinTemperature_mean_3h` | SkinTemperature mean over the recent 3 h (NaN if coverage < 20%) | degC | pre-assessment |
| `ActivityClass_frac_undefined` | Fraction of window rows with ActivityClass == 0 (undefined) | ratio | pre-assessment |
| `ActivityClass_frac_resting` | Fraction of window rows with ActivityClass == 1 (resting) | ratio | pre-assessment |
| `ActivityClass_frac_other` | Fraction of window rows with ActivityClass == 9 (other) | ratio | pre-assessment |
| `ActivityClass_frac_biking` | Fraction of window rows with ActivityClass == 10 (biking) | ratio | pre-assessment |
| `ActivityClass_frac_running` | Fraction of window rows with ActivityClass == 11 (running) | ratio | pre-assessment |
| `ActivityClass_frac_walking` | Fraction of window rows with ActivityClass == 12 (walking) | ratio | pre-assessment |
| `ActivityClass_active_frac` | Fraction of window rows with ActivityClass >= 9 (active) | ratio | pre-assessment |
