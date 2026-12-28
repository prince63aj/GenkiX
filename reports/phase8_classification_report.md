# Phase 8 — Grouped fatigue classification

Development only. Each question uses its last daily answer and own conservative UTC cutoff. Invalid final answers are excluded. At least 20% pre-assessment coverage is required. All 161 predictors are rebuilt at that cutoff. Absolute sensor clock alignment remains uncertain.

Five frozen participant folds. Training-only median imputation and constant removal, plus scaling for logistic regression (alpha=10). Most-frequent dummy. Learned models use balanced class weights. Forests use 100 trees, depth 6, minimum leaf 5, sqrt features, seed 42.

Metrics pool out-of-fold predictions except participant accuracy, which weights people equally. Ordinal MAE counts steps from Never (0) to Always (4). Matrix rows are actual and columns predicted. Missing validation classes prevent fold-specific recall. Rare-class estimates are exploratory. Raw class counts omit unanswered items. Fold counts follow frozen fold order 0–4.

Runtime 15.36 s, peak process RSS 229.82421875 MB.

## Q2 — Daily change

400 responses → 367 days → 367 valid days → 319 eligible days from 22 participants.

| Class | Raw | Valid days | Eligible | People | Train by fold | Validation by fold |
|---|---:|---:|---:|---:|---|---|
| Better | 150 | 136 | 124 | 21 | [92, 94, 101, 105, 104] | [32, 30, 23, 19, 20] |
| Same | 144 | 132 | 111 | 21 | [80, 90, 98, 87, 89] | [31, 21, 13, 24, 22] |
| Worse | 105 | 99 | 84 | 18 | [55, 64, 68, 74, 75] | [29, 20, 16, 10, 9] |

| Model | Balanced accuracy | Macro-F1 | Participant accuracy | Ordinal MAE |
|---|---:|---:|---:|---:|
| DummyClassifier | 0.3333 | 0.1866 | 0.4138 | — |
| LogisticRegression | 0.3723 | 0.3622 | 0.342 | — |
| RandomForest | 0.3562 | 0.3543 | 0.3242 | — |
| ExtraTrees | 0.3384 | 0.3323 | 0.2972 | — |

Confusion matrices in the class order above

- DummyClassifier `[[124, 0, 0], [111, 0, 0], [84, 0, 0]]`
- LogisticRegression `[[34, 44, 46], [39, 42, 30], [28, 17, 39]]`
- RandomForest `[[41, 51, 32], [50, 37, 24], [26, 24, 34]]`
- ExtraTrees `[[31, 55, 38], [48, 40, 23], [20, 30, 34]]`

## Q3 — Physical exhaustion

400 responses → 367 days → 366 valid days → 318 eligible days from 22 participants.

| Class | Raw | Valid days | Eligible | People | Train by fold | Validation by fold |
|---|---:|---:|---:|---:|---|---|
| Never | 94 | 88 | 84 | 19 | [80, 52, 78, 64, 62] | [4, 32, 6, 20, 22] |
| Sometimes | 217 | 199 | 168 | 21 | [99, 148, 137, 141, 147] | [69, 20, 31, 27, 21] |
| Regularly | 67 | 61 | 50 | 10 | [33, 39, 38, 46, 44] | [17, 11, 12, 4, 6] |
| Often | 14 | 12 | 10 | 7 | [8, 8, 8, 8, 8] | [2, 2, 2, 2, 2] |
| Always | 6 | 6 | 6 | 2 | [6, 1, 5, 6, 6] | [0, 5, 1, 0, 0] |

Always has support from 2 participants. This is insufficient for reliable participant-level generalization of that class.

Absent in at least one validation fold — Always

| Model | Balanced accuracy | Macro-F1 | Participant accuracy | Ordinal MAE |
|---|---:|---:|---:|---:|
| DummyClassifier | 0.2 | 0.1383 | 0.4659 | 0.5409 |
| LogisticRegression | 0.2014 | 0.1885 | 0.289 | 0.8962 |
| RandomForest | 0.2343 | 0.2279 | 0.4072 | 0.8333 |
| ExtraTrees | 0.2136 | 0.2042 | 0.3842 | 0.8082 |

Confusion matrices in the class order above

- DummyClassifier `[[0, 84, 0, 0, 0], [0, 168, 0, 0, 0], [0, 50, 0, 0, 0], [0, 10, 0, 0, 0], [0, 6, 0, 0, 0]]`
- LogisticRegression `[[17, 39, 22, 6, 0], [41, 68, 52, 7, 0], [10, 16, 20, 2, 2], [3, 4, 3, 0, 0], [0, 3, 3, 0, 0]]`
- RandomForest `[[35, 26, 23, 0, 0], [44, 63, 57, 4, 0], [7, 27, 14, 2, 0], [3, 4, 2, 1, 0], [4, 2, 0, 0, 0]]`
- ExtraTrees `[[28, 42, 12, 2, 0], [53, 73, 41, 1, 0], [12, 23, 15, 0, 0], [4, 4, 2, 0, 0], [2, 4, 0, 0, 0]]`

## Q4 — Mental exhaustion

400 responses → 367 days → 366 valid days → 318 eligible days from 22 participants.

| Class | Raw | Valid days | Eligible | People | Train by fold | Validation by fold |
|---|---:|---:|---:|---:|---|---|
| Never | 116 | 107 | 101 | 20 | [87, 70, 92, 76, 79] | [14, 31, 9, 25, 22] |
| Sometimes | 181 | 163 | 136 | 18 | [86, 109, 118, 119, 112] | [50, 27, 18, 17, 24] |
| Regularly | 65 | 62 | 51 | 12 | [28, 45, 39, 44, 48] | [23, 6, 12, 7, 3] |
| Often | 31 | 29 | 25 | 8 | [20, 22, 14, 21, 23] | [5, 3, 11, 4, 2] |
| Always | 5 | 5 | 5 | 2 | [5, 2, 3, 5, 5] | [0, 3, 2, 0, 0] |

Always has support from 2 participants. This is insufficient for reliable participant-level generalization of that class.

Absent in at least one validation fold — Always

| Model | Balanced accuracy | Macro-F1 | Participant accuracy | Ordinal MAE |
|---|---:|---:|---:|---:|
| DummyClassifier | 0.1542 | 0.124 | 0.3571 | 0.8836 |
| LogisticRegression | 0.1253 | 0.1243 | 0.2153 | 1.2673 |
| RandomForest | 0.1552 | 0.1572 | 0.3028 | 1.217 |
| ExtraTrees | 0.1638 | 0.1564 | 0.358 | 1.1478 |

Confusion matrices in the class order above

- DummyClassifier `[[14, 87, 0, 0, 0], [50, 86, 0, 0, 0], [23, 28, 0, 0, 0], [5, 20, 0, 0, 0], [0, 5, 0, 0, 0]]`
- LogisticRegression `[[25, 35, 23, 17, 1], [53, 30, 25, 26, 2], [20, 22, 4, 5, 0], [8, 12, 3, 2, 0], [1, 1, 3, 0, 0]]`
- RandomForest `[[33, 38, 19, 9, 2], [51, 37, 16, 28, 4], [21, 17, 7, 5, 1], [10, 13, 0, 1, 1], [3, 2, 0, 0, 0]]`
- ExtraTrees `[[45, 28, 18, 10, 0], [64, 32, 20, 19, 1], [25, 18, 5, 3, 0], [10, 14, 0, 1, 0], [3, 1, 1, 0, 0]]`
