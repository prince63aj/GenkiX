# GenkiX Q1 model card and frozen final protocol

Phase 16 v1, frozen against b05ef8c before access. Evaluation remains locked.
Research only. Estimate the last valid daily Q1 self-report (1–10) at its
assessment cutoff. No continuous use, diagnosis or personalized inference.
The [development comparison](../reports/phase16_validation.md) shows no
established benefit. Sensor units and UTC alignment remain uncertain.

## One authorized evaluation

1. Require separate explicit approval. Record code revision, package versions,
   seed and input checksums privately. Verify frozen Phase 5 keys, unique
   assessments, five development folds, 318 rows from 22 people and 71 rows
   from five disjoint held-out people. Resolve blocked integrity checks before
   scoring. Stop on any discrepancy. Never regenerate splits or drop cases.
2. Use the ordered Phase 4 full 128 predictors from the Phase 7 loader.
   Check schema, same-person history, primary UTC assumption, inclusive
   conservative cutoff and original 20% coverage rule. Exclude identifiers,
   questionnaire items, future observations and temporal extensions. No
   alternative clock, feature selection, clipping or tuning.
3. Reconcile saved development predictions with five grouped folds first.
   Fit each Phase 7 make_model pipeline once on all development rows with
   equal row weights, training median imputation and constant removal.
   Primary extra_trees uses 300 trees, depth 4, leaf minimum 5, sqrt features,
   seed 42 and two jobs. Descriptive ridge uses standard scaling and alpha
   100. Primary comparator predicts the development Q1 median, secondary
   comparator the mean. Never substitute the historical OOF error for a
   baseline prediction. Classification, nested search and forecasting remain
   development-only because their procedures or endpoints differ.
4. Freeze all predictions before joining outcomes. Require 71 finite results
   per method on identical keys. Primary MAE averages absolute errors within
   each person then averages the five means. Also report mean within-person
   RMSE, pooled RMSE and pooled R² (undefined for constant outcomes).
5. Primary gain equals median baseline MAE minus Extra Trees MAE. Resample
   the five paired person-level differences with replacement, five per draw,
   5,000 draws using NumPy default_rng(42). Take linear 2.5 and 97.5
   percentiles of draw means. Report positive evidence only if gain and
   lower bound both exceed zero. Otherwise retain baseline and abstention.
   Secondary results cannot override this decision. Five clusters give
   unstable intervals conditional on training. No result licenses deployment.
6. Abort on leakage, missing predictions or failed integrity checks. Log
   deviations privately and require new approval before any rerun. Keep
   keys, predictions and individual errors under data/interim. Publish
   privacy-reviewed overall metrics only. No subgroup or individual outputs.
