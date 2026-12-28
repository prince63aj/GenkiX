# Phase 10 — Exploratory next-day Q1 forecasting

Forecast immediately before local midnight ending D. The target is the same person's last valid Q1 on D+1. Missing days are never bridged. The horizon is one calendar day ahead, not a fixed 24 hours. Local clock hours can differ from elapsed time at DST.

Origin sensors stop at the conservative UTC cutoff of D's last valid Q1. Sensor timezones remain unverified. D+1 sensor availability is irrelevant. The cohort requires observed origin Q1 and adequate sensors, so findings apply only to reporting days with follow-up. Persistence alone uses D's known score at inference.

## Development support

- 400 Q1 responses, 1 invalid, 366 valid person-days.
- 279 consecutive pairs from 22 people before sensor filtering. 35 pairs lacked eligible origin features.
- 318 eligible origins, 74 without a next-day label (including possible end of observation).
- 244 aligned pairs from 22 of 22 people.
- 115 of 8784 predictor cells missing across 31 incomplete rows. Per-feature counts are in JSON.

| Fold | Training people | Validation people | Training pairs | Validation pairs |
|---|---:|---:|---:|---:|
| 0 | 21 | 1 | withheld | withheld |
| 1 | 21 | 1 | withheld | withheld |
| 2 | 18 | 4 | 207 | 37 |
| 3 | 14 | 8 | 205 | 39 |
| 4 | 14 | 8 | 206 | 38 |

Exploratory fitting requires validation support in every frozen fold, at least two training participants per fold and variation in the pooled target. Single-person validation folds cannot establish stable fold-level performance. Their pair counts are withheld for privacy.

Local target hours after midnight (min, median, max) = [0.3, 21.0, 23.58].

## Paired out-of-fold evaluation

Mean and median use training targets only. Ridge (alpha 100) and ExtraTrees (300 trees, depth 4, minimum leaf 5) use 36 fixed domain predictors. Median imputation, constant removal and Ridge scaling fit within each training fold. All methods use identical pairs. Validation participants are unseen. This design does not simulate deployment across a single global chronological split.

| Method | Participant MAE | Participant RMSE | Pooled RMSE | Pooled R² | Gain vs median | 95% interval |
|---|---:|---:|---:|---:|---:|---|
| dummy_median | 1.9224 | 2.1161 | 2.1271 | -0.0627 | 0.0 | [0.0, 0.0] |
| dummy_mean | 1.9605 | 2.1382 | 2.0985 | -0.0343 | -0.0381 | [-0.0985, 0.0232] |
| persistence | 1.3387 | 1.6439 | 1.7485 | 0.2819 | 0.5837 | [0.0325, 1.1302] |
| ridge | 1.9987 | 2.1808 | 2.2333 | -0.1714 | -0.0763 | [-0.2609, 0.1067] |
| extra_trees | 1.9561 | 2.1178 | 2.0972 | -0.0331 | -0.0336 | [-0.1146, 0.0392] |

Positive gain means lower participant-macro MAE. Percentile intervals resample paired participant errors 5,000 times (seed 42), keeping overlapping days together. They condition on fitted forecasts and omit refitting uncertainty and prior exploration bias.

Runtime 1.7 s. Peak process RSS 183.71484375 MB.
