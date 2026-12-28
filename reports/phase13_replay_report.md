# Phase 13 — Simulated wearable replay

Development participants only. Sensor clocks are assumed UTC and remain unverified.
Replay uses retrospective assessment markers. It cannot validate continuous prediction
or establish when a person's last answer will occur in a live setting.

## Event audit

- 22 participants, 512117 sensor events and 318 assessment cutoffs.
- Virtual speed 60.0×. Elapsed simulation time 819725.0 seconds, without sleeping.
- Peak retained minutes per participant 5527. The buffer holds at most four calendar days.
- Sensor outcomes {"buffered": 512117}.
- Assessment outcomes {"unreliable_model": 318}.
- Recommendation statuses {"abstained": 318}.

## Validation

The replay rebuilt 161 predictors per cutoff, including 2157
missing cells with matching positions. Maximum absolute error was 0.0.
Comparison tolerances were 1e-7 relative and 1e-8 absolute. Reference predictors were
read after replay. No questionnaire values entered the stream.

Same-time sensor rows precede assessments. The first accepted reading wins.
Late rows, duplicates and malformed values cannot revise a closed cutoff. Gaps
remain missing. The Phase 4 coverage gate uses at least 20% pre-assessment
coverage. Dashboard coverage counts recorded slots and missingness measures
unusable step counts among those slots, following Phase 12.

No approved fitted pipeline is available. Phase 11 found weak performance.
The replay abstains from scoring and exposes only the aggregate explanation caveat.
No historical predictions are presented as live estimates. No screen-work context
or self-report is inferred. Timing and availability of assessment markers are
retrospective and the parity results apply only to previously eligible assessments.

Runtime 14.63 s. Peak process RSS 256.91796875 MB.
