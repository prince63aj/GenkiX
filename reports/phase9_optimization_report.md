# Phase 9 — Nested Q1 regression

318 assessments from 22 development participants. The five frozen outer folds evaluate a search repeated independently in each training partition. Three inner GroupKFold splits choose the lowest participant-macro MAE across inner predictions. Ties follow grid order. The nested row is primary. Other rows restrict the same inner search to a model, feature set or weighting strategy. They are exploratory.

The 24 configurations cross three models, original 128, combined 161 or fixed Phase 7 domain 36 predictors, and two weighting schemes. All views use Ridge alpha 100 or minimum leaf size 5. Only combined also tests alpha 1000 or leaf size 15, giving it more search opportunities. Forests use 80 trees, sqrt features, seed 42 and one worker. Median imputation, constant removal and Ridge scaling fit inside each training split. Balanced fits give each participant equal total estimator weight with mean row weight one. Preprocessing stays unweighted.

Positive gain means lower participant-macro MAE than the fold training median. Intervals resample 22 paired participant errors 5,000 times (seed 42). They condition on the fitted predictions and omit training variability, shared-fold dependence and multiple comparisons. Prior development exploration limits generalization claims.

| Search | Macro MAE | Macro RMSE | Pooled RMSE | Pooled R² | Gain | 95% interval |
|---|---:|---:|---:|---:|---:|---|
| dummy_median | 2.064 | 2.2868 | 2.1985 | -0.1493 | 0.0 | [0.0, 0.0] |
| nested | 2.0454 | 2.2449 | 2.1044 | -0.0531 | 0.0185 | [-0.0686, 0.1094] |
| Ridge | 2.086 | 2.3202 | 2.1562 | -0.1055 | -0.022 | [-0.1469, 0.1007] |
| ExtraTrees | 2.0762 | 2.2853 | 2.1282 | -0.077 | -0.0122 | [-0.0885, 0.0692] |
| RandomForest | 2.137 | 2.3327 | 2.1538 | -0.103 | -0.073 | [-0.2078, 0.0651] |
| original | 2.0685 | 2.2908 | 2.1323 | -0.0812 | -0.0046 | [-0.1076, 0.0982] |
| combined | 2.0718 | 2.2824 | 2.1128 | -0.0615 | -0.0079 | [-0.087, 0.0783] |
| compact | 2.221 | 2.4458 | 2.1872 | -0.1376 | -0.1571 | [-0.3472, 0.0285] |
| unweighted | 2.0674 | 2.263 | 2.1107 | -0.0593 | -0.0035 | [-0.092, 0.0925] |
| balanced | 2.1022 | 2.3186 | 2.1432 | -0.0923 | -0.0382 | [-0.1475, 0.0706] |

## Primary selections

- 1 fold(s) — ExtraTrees, original, balanced, minimum leaf 5
- 1 fold(s) — Ridge, combined, unweighted, alpha 1000
- 1 fold(s) — RandomForest, compact, unweighted, minimum leaf 5
- 1 fold(s) — ExtraTrees, combined, balanced, minimum leaf 15
- 1 fold(s) — ExtraTrees, combined, unweighted, minimum leaf 15

The JSON records zero-based grid indices in outer fold order. No holdout evaluation. Classification tuning remains deferred due to sparse classes.

Runtime 29.97 s. Peak process RSS 176.5546875 MB.
