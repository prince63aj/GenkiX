# Phase 12 — Adaptive wellness recommendations

All 16 synthetic scenarios matched expected statuses and rule order on two passes. They produced 10 actions across scenarios on the first pass. These checks measure behavior only. They provide no evidence of wellness benefit.

## Outcomes

| Status | Scenarios |
|---|---:|
| abstained | 7 |
| suggested | 6 |
| conflict | 1 |
| invalid | 2 |

## Default priority and attribution

| Rule in priority order | Actions across scenarios | Guidance |
|---|---:|---|
| reported_screen_break | 2 | [HSE work routine and breaks](https://www.hse.gov.uk/msd/dse/work-routine.htm) |
| observed_screen_break | 1 | [HSE work routine and breaks](https://www.hse.gov.uk/msd/dse/work-routine.htm) |
| priorities | 4 | [NIMH self-care](https://www.nimh.nih.gov/health/topics/caring-for-your-mental-health) |
| relax | 3 | [NIMH self-care](https://www.nimh.nih.gov/health/topics/caring-for-your-mental-health) |

Sources support the general suggestions. GenkiX defines eligibility, ordering and abstention. The first matching rule for each action wins, with at most two actions by default. Invalid or contradictory evidence blocks all suggestions. Insufficient evidence yields abstention.

Q1 uses its original no-fatigue anchor of 1. Other valid answers permit optional self-care without assigning severity. Screen breaks require explicit screen work and either a fatigue report or a complete observation window with zero steps. Coverage measures recorded minute slots among expected slots. Missingness measures unusable step readings among recorded slots. Zero steps cannot establish posture, inactivity or fatigue. Predictions never trigger actions.

Inputs must refer to the current check-in and a completed sensor window. No clinical assessment, confidence estimate, participant data, model fitting or external request is involved.

Synthetic validation took 0.257 ms excluding imports and file I/O. Peak process RSS including the shared profiling module was 81.1171875 MB.
