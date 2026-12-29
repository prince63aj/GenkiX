# Phase 16.3 final Q1 evaluation

**Stopped before scoring.** The current Phase 4 reconstruction failed
exact DataFrame equality against the frozen feature table. No final
pipeline was fitted. No prediction file was written, no predictions
were joined to outcomes and no assessment was scored. Abstention remains
in force. Renewed approval is required before further cohort access or a rerun.

## Evidence

The [frozen protocol](../docs/MODEL_CARD.md) at 657939c specifies 318
development assessments from 22 people and 71 held-out assessments from five
other people. Authorized integrity checks read mixed-cohort data, including
outcomes. Code revision, package versions, seed 42, input hashes and
the failure trace are recorded privately.

| Check | Result |
|---|---|
| Original suite including 28 restricted tests | 186 passed, no skips, 3.647 s |
| Additional synthetic scoring and fit checks | 4 passed |
| Phase 4 file checksum and saved content hash | Matched |
| Phase 5 fold hash, unique assessment keys and row order | Matched |
| Primary UTC basis, 20% coverage configuration and sensor file identities | Passed |
| Exact reconstruction of the full Phase 4 table | Failed |
| Five-fold prediction reconciliation and final fit | Not reached |

Preflight took 11.581 s including the original suite. The aborted runner
took 8.446 s wall time. Peak RAM was not captured before the stop.

The failed comparison includes column order, data types, keys, metadata,
predictors and Q1. It did not isolate a specific difference. A separate
synthetic date-only Parquet round trip changed timestamp resolution from
seconds to milliseconds. Values remained equal while DataFrame equality
failed. This demonstrates a possible explanation only. No study comparison
was repeated and no tolerance was relaxed.

## Interpretation

Extra Trees, Ridge, development median and development mean have no holdout
metrics. Gain, paired 95% interval and the acceptance decision are undefined.
The stop gives no evidence for or against improvement. Five participant
clusters would limit interval stability even after successful evaluation.
Sensor units and UTC alignment remain uncertain.

The next diagnostic would separately check schema, timestamps and exact
values without fitting or scoring, subject to renewed approval.
See [aggregate JSON](phase16_3_holdout.json) and the
[review notebook](../notebooks/11_final_holdout_review.ipynb).
