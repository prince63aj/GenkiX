# Phase 16.3.1 · Feature reconstruction diagnostics

**Confirmed cause of strict inequality:** Parquet stored the calendar key
`day` at millisecond resolution. Phase 4 reconstructed it at second resolution.
Pandas DataFrame.equals requires matching column dtypes. This difference
alone reproduces the [Phase 16.3 stop](phase16_3_holdout.md). All compared
values matched exactly. [Aggregate measurements](phase16_3_1_diagnostics.json)

## Method and scope

1. A synthetic midnight date serialized to an in-memory Parquet buffer
   changed from datetime64[s] to datetime64[ms]. The date stayed equal,
   but strict table equality failed. Matching the resolution restored it.
2. Reconstructed development predictors first using the frozen assessment
   keys, final daily event timestamps, timezone offsets and cleaned sensor
   streams, one participant at a time. Used the Phase 4 feature function
   with the outcome excluded. Reproduced the synthetic failure.
3. To exclude additional differences across the original comparison,
   checked the remaining frozen rows with the same column projections.
   No answers were read. Compared each partition in its stored row order.
   No evaluation code ran. Cohort selection and target values were outside
   scope, so this cannot certify the excluded outcome column.

## Combined results

| Check | Result |
|---|---|
| Schema and order | All 132 non-outcome columns matched by name and position across 389 rows |
| Dtypes | One difference, the day key. All 128 predictor dtypes matched |
| Time and timezone | All dates were naive midnight. Zero date or offset differences |
| Missingness | 1,374 missing cells among 49,792 predictor cells. Zero mask differences |
| Exact values | Zero differing rows or cells. Maximum absolute numeric difference 0 |
| Affected predictor families | None, including timing, coverage, activity, whole-window and recent-window summaries |
| Assessment cutoff | Zero mismatches. Maximum difference 0 seconds |
| Strict equality | Failed before conversion, passed in both partitions after changing only the day dtype in memory. Reverse conversion was exact |

The independently derived UTC event time matched stored day plus window
minutes. The inclusive cutoff did not shift. No evidence of a computation
defect or changed sensor inclusion was found. This does not establish the
physical alignment of sensor clocks or resolve uncertain units.

## Phase 16.3.1 proposal

In the diagnostic comparison only, verify the expected timezone-naive
midnight schema, exact timestamp values, null positions and lossless
round trip to the stored resolution. Align only the day dtype on a copy,
then retain strict equality across the entire table. Reject unexpected
units, timezone changes, truncation and all other discrepancies. Add
synthetic regression tests for exact round trips and failure cases.

No correction was applied. SHA-256 checks confirmed unchanged protocol,
feature source, evaluation implementation and original private abort files.
The evaluation remains locked. No fitting, prediction or scoring occurred.

## Phase 16.3.2 correction

The approved check in [holdout.py](../src/fatigue/models/holdout.py) accepts
only timezone-naive second or millisecond day keys. It verifies a lossless
round trip, identical midnight dates and no missing keys before aligning
the reconstructed day on a comparison copy. Strict DataFrame equality
still covers every column, dtype, position and missing value. No tolerance
was added. The saved table and inputs to subsequent processing are unchanged.

All seven [synthetic regression tests](../tests/test_reconstruction.py)
passed in 0.096 s. They exercise exact and lossy conversions, invalid day
schemas, changed dates, single-step floating-point changes in predictors
and cutoff offsets, relocated missing values, column order and other dtypes.

The reconstruction-only preflight passed separately for 318 development
and 71 held-out rows. It projected only the 132 non-outcome columns and
used timing metadata and same-person sensors to rebuild 128 predictors.
All 49,792 predictor cells matched, including missing positions. Maximum
absolute numeric difference and cutoff shift were both zero. The two
checks took 1.135 s combined with a 276.9 MiB peak process working set.

Private SHA-256 verification covered the original abort evidence, frozen
model card, Phase 4 source, runner and archived pre-fix module. The
[original stop](phase16_3_holdout.md) and diagnostic JSON remain historical
records. No outcomes were read, no fitting, prediction or scoring was run,
and the one-time execution marker remains in place. Renewed authorization
is required before any further evaluation.
