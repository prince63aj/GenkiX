# GenkiX Q1 model card and frozen final protocol

## Final decision · Phase 16.4

**Research only. Predictive acceptance failed. Abstention is mandatory.**
The task was to estimate the last valid daily Q1 self-report (1–10) at
its assessment cutoff. No personal scores, live forecasts, diagnosis or
clinical recommendations are authorized. Personal check-ins record answers
and provide separate rule-based wellness suggestions.

The [final evaluation](../reports/phase16_3_3_holdout.md) covered 71
assessments from five participants. Extra Trees had participant-macro MAE
2.1014 versus 2.0866 for the development median. Gain was −0.0148 Q1
points (paired 95% CI [−0.1192, 0.0775]). Both gain and its lower bound were negative.
Ridge had lower observed MAE (2.0097) and remains descriptive. All pooled
R² values were negative. The five-cluster interval is unstable and excludes
training variability. Sensor units and UTC alignment remain uncertain.

**Holdout permanently consumed.** No further tuning, model substitution or
evaluation reruns may use this cohort. The CLI is retired. Future validation
requires independent data. The [earlier abort](../reports/phase16_3_holdout.md)
occurred before scoring. The [timestamp fix](../reports/phase16_3_1_diagnostics.md)
aligned only the comparison copy's day precision.

## Historical protocol · authorization exhausted

The rules below were frozen at 657939c against the Phase 7 implementation
in b05ef8c. They document the completed evaluation at 3039cc7. The final
closure above supersedes the earlier conditional rerun provision.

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
