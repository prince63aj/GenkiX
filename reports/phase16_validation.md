# Phase 16 system validation

29 December 2026, Windows, b05ef8c. Partial validation. No holdout access,
training, new splits or tuning. See the [register](phase16_defects.md)
and [frozen protocol](../docs/MODEL_CARD.md).

## Phase 16.1 discovery audit

On Windows, the project interpreter ran `-B -m unittest discover -s tests`
in the isolated copy described below with updated, hash-matched test files.
186 discovered, 158 passed, 28 restricted, zero failures or errors in
8.501 s. A verbose repeat in 8.373 s confirmed 28 explicit cohort skips
and no other skips. Neither run used the earlier exclusion harness.
No study models were fitted. All test fits used synthetic fixtures.

The original 32 exclusions comprised 20 optional artifact skips and 12
tests affected by nine method errors and one class setup error. None of
the errors was a failed model assertion. Absent mixed-cohort inputs exposed
test isolation defects. The following table accounts for the original tests.

| Original group | Count | Resolution |
|---|---:|---|
| Raw questionnaire and individual sensor file | 2 | Keep both restricted. Test Q1 boundaries and deterministic cleaning on synthetic input. |
| Phase 2 participant-day integrity | 6 | Keep restricted, including completeness, eligibility and private count reconciliation. |
| Phase 4 saved feature table | 8 | Keep restricted. Exercise 128-column schema, cutoff, missingness and rejection of duplicates and invalid targets synthetically. |
| Phase 5 split class | 4 | Two aggregate checks now run separately. Private assignments and participant separation remain restricted. |
| Timezone setup error | 3 | Aggregate arithmetic now runs. Row containment and source counts remain restricted. |
| Public statistics error | 1 | Compare public timezone and eligibility totals. The private comparison remains in Phase 2 integrity. |
| Domain schema error | 1 | Use feature dictionary for deterministic selection. Compare to saved schema separately under restriction. |
| Baseline and advanced exclusion errors | 2 | Keep both restricted because the loader reads mixed features and assignments. |
| Temporal, classification, optimization, forecast and explanation errors | 5 | Split saved development checks from source or manifest comparisons. Keep the five comparisons restricted. |

Ordinary discovery leaves GENKIX_APPROVED_COHORT_TESTS unset. The explicit
mixed-cohort test gate requires separate authorization. An environment
setting does not grant permission. Never use it to reproduce this run.
Development outputs can agree while sharing an upstream error. Agreement
does not certify the original split or exclusion of holdout participants.
The synthetic manifest test changes one assignment and requires rejection.

## Phase 16.1 replay and sustained load

One headless Edge client with software WebGL used the existing production
build on loopback. At 1× playback, close the active WebSocket at minute 61,
reconnect manually and verify that playback resumes from that cursor.
Measure for 600 seconds after recovery. At minute 239 require abstention
and a null prediction, rewind to zero and restart. Count at most one connected
WebGL draw per animation frame. Sample Windows working sets for Uvicorn
and the browser process tree every ten seconds using current Edge process IDs.

- The first 1440×900 run stopped at 100.2 s with 456 MiB available, below
  its 512 MiB guard. Cleanup succeeded. This viewport lacks a full soak.
- Retried at 960×640 with a lighter Windows API sampler. Abort below
  384 MiB available once or below 512 MiB three consecutive times, or at
  512 MiB server or 1536 MiB Edge working set. Minimum available RAM
  was 544.2 MiB, above even the original cutoff.
- 600.118 s, 61 samples, 601 additional replay packets, two verified end
  markers and restarts, zero page errors. Mean 29.91 FPS, lowest sampled
  interval 29.28 FPS. Timing includes sampler overhead.

| Working set (MiB) | Start | End | Change | Sampled maximum |
|---|---:|---:|---:|---:|
| Edge processes | 615.4 | 415.8 | −199.6 | 615.4 |
| Uvicorn | 65.3 | 33.8 | −31.5 | 65.3 |

No net working-set growth was observed. OS trimming and shared pages affect
these values. They cannot rule out a heap leak, transient peaks or failures
with multiple clients. The last tracked browser processes exited. Graceful
shutdown left zero server tasks and connections, stopped the server thread
and released port 8000.

A separate browser run aborted the server transport twice during playback.
Both abnormal closes (1006) disabled Play and held the cursor for 1.2 s.
Manual reconnect restored the requested minute and contiguous 60-frame
window with null predictions. Replay advanced again and abstained at 239.
No page errors or remaining server tasks or connections. The API regression
test also checks a malformed command after reconnect and exact frame parity.

## Original Phase 16 checks

- Ran .venv\Scripts\python.exe -B -m unittest discover -s tests using
  the project interpreter against isolated source, tests, backend, notebooks,
  reports and only development artifacts from phases 6 through 11 and 13.
  Full discovery failed in 6.193 s with 172 run, 20 skips and 10 errors
  including one setup failure covering three additional tests. Missing
  participant-day, assessment feature and split files contain mixed cohorts.
  A separate in-memory exclusion of nine methods and the three-test timezone
  class yielded 143 passes of 175, 32 skipped in 3.175 s. Python peak working
  set 217.6 MiB. No repository tests were edited.
- Checked temporal boundaries, future invariance, isolation, fold-local
  preprocessing, invalid inputs, replay gaps, duplicate handling, model
  abstention, aggregate failure, origin checks and recommendation rules.
  Independently checked Phase 7 for 22 people with one fold each across
  five folds. Compared available fold columns against that mapping, including
  244 forecast pairs. Both sets of 318 local predictions matched Phase 7.
  All 128 SHAP terms per row were finite and summed with expected values
  to predictions within NumPy allclose tolerance (absolute tolerance 1e-6).
  This checks internal consistency only. Raw regeneration, independent
  manifest verification and full retraining reproducibility remain untested.
- In app/frontend, npm.cmd test -- --maxWorkers=1 passed 10/10 in 11.07 s.
  npm.cmd run build passed TypeScript and Vite in 28.78 s wall time.
  Served dist with the [documented local command](../app/README.md).
  Headless Edge node smoke.mjs passed in 37.61 s including WebGL motion,
  pause, replay, layout persistence, reduced motion and mobile layout.
  Ready in 4.005 s, sampled 29.79 FPS. Node assessments.mjs passed in
  16.63 s including fictional check-ins, recommendations, origin monitoring,
  opt-in history, reload and deletion. Three submissions including UI
  actions took 3.008 s. Local storage remains unencrypted.
- Edge working-set snapshots were 604 and 750 MiB. Server peak working set
  was 182.8 MiB. These separate measurements cannot certify total peak RAM
  against 8 GB. Single-machine smoke checks omit soak and concurrent load.
  After browser closure an empty assessment returned 422 and summary
  returned 200. Both browser scripts exited and port 8000 was released.

## Existing development evidence

Five grouped folds. Compare within each row only. Regression values are
participant-macro MAE. Classification values are pooled macro-F1.

| Endpoint | Baseline | Model |
|---|---|---|
| [Q1 assessment](phase7_advanced_models_report.md) | Median 2.064 | Extra Trees 2.0537, Ridge 2.1558 |
| [Nested Q1](phase9_optimization_report.md) | Median 2.064 | Nested search 2.0454 |
| [Q2](phase8_classification_report.md) | Most frequent 0.1866 | Logistic 0.3622 |
| Q3 | Most frequent 0.1383 | Logistic 0.1885 |
| Q4 | Most frequent 0.1240 | Logistic 0.1243 |
| [Next day](phase10_forecast_report.md) | Median 1.9224, persistence 1.3387 | Ridge 1.9987 |

Both Q1 assessment gain intervals include zero. Selection reused development
evidence. Rare classes and sparse forecast folds limit interpretation.
[Global permutation and local sensitivity](phase11_explainability_report.md)
describe model behavior. Correlated signals can mask importance and isolated
changes can be unrealistic. [Replay](phase13_replay_report.md) used retrospective
markers and abstained at all 318 assessments. No continuous prediction claim.
