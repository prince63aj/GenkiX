# Final Q1 evaluation · Phase 16.3.3

**The prespecified acceptance criterion was not met.** Extra Trees had
0.0148 points higher participant-macro MAE than the development median
baseline. The paired 95% interval includes zero. Abstention remains in
force and inference is disabled. Phase 16.4 permanently closed the holdout.
No tuning, model substitution or evaluation reruns may use this cohort.

## Results on 71 assessments from five held-out participants

| Method | Macro MAE | Macro RMSE | Pooled RMSE | Pooled R² |
|---|---:|---:|---:|---:|
| Extra Trees (primary) | 2.1014 | 2.3233 | 2.2917 | −0.5335 |
| Ridge (descriptive) | 2.0097 | 2.3219 | 2.2472 | −0.4746 |
| Development median | 2.0866 | 2.3095 | 2.3256 | −0.5792 |
| Development mean | 2.1258 | 2.3378 | 2.3701 | −0.6403 |

Macro metrics average individual MAEs and RMSEs with equal participant
weight. Pooled metrics weight assessments equally. All four pooled R²
values are negative. Ridge had the lowest observed macro MAE, but its
descriptive result cannot replace the frozen primary comparison.

Gain equals median MAE minus Extra Trees MAE. The estimate was **−0.0148**
Q1 points with **95% CI [−0.1192, 0.0775]**. Both the estimate and lower
bound had to exceed zero. The decision used unrounded values. The paired
bootstrap resampled five participant-level differences with replacement
per draw using NumPy default_rng(42), 5,000 draws and linear 2.5th and
97.5th percentiles. With five clusters the interval is unstable and
conditional on the fitted models. Sensor alignment and units remain
uncertain. These results do not establish clinical validity.

## Execution record

- Applied the [protocol](../docs/MODEL_CARD.md) frozen at 657939c using
  3039cc7 with the [lossless day comparison](phase16_3_1_diagnostics.md).
  The runner changed only its run description, private directory and
  authorized revision. The [original abort](phase16_3_holdout.md) and
  both run markers were preserved.
- All 89 prior input checksums matched. The mixed-cohort suite passed
  197 tests without skips. Reconstruction, ordered schema, sensor identity,
  unique keys, frozen assignment hash and participant separation passed.
  Both models reproduced saved development predictions across five folds.
- Each final pipeline fit once on 318 assessments from 22 development
  participants using the original 128 predictors. Median imputation,
  constant removal and Ridge scaling used development rows only.
  Extra Trees used 300 trees, depth 4, leaf minimum 5, sqrt features,
  seed 42 and two jobs. Ridge used alpha 100. Both constants came from
  development Q1. No tuning, clipping, exclusions or alternate splits.
- Integrity checks inspected outcomes. The prediction step received
  no held-out responses. All four methods produced 71 finite predictions
  on identical keys. The private file was sealed with SHA-256 and verified
  before the one-to-one outcome join and again after scoring.
- Preflight took 8.321 s including 3.303 s for tests. Evaluation took
  7.460 s including checksum verification, reconstruction and fold
  reconciliation. Evaluation process peak working set was 247.2 MiB.
  These timings exclude interpreter startup and report preparation.

[Full-precision aggregate results](phase16_3_3_holdout.json) ·
[Analysis notebook](../notebooks/11_final_holdout_review.ipynb)
