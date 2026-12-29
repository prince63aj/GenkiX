# GenkiX — Fatigue research and wellness check-ins

GenkiX is a research prototype for exploring wearable data and daily fatigue
self-reports. The dashboard supports personal check-ins, rule-based wellness
suggestions and synthetic replay. It provides no clinical advice or predicted
fatigue scores.

**Final evaluation complete. Predictive acceptance failed.** On 71 assessments
from five held-out participants, Extra Trees had participant-macro MAE 2.1014
versus 2.0866 for the median baseline. Gain was −0.0148 Q1 points
(paired 95% CI [−0.1192, 0.0775]). Abstention is mandatory.
The holdout is permanently consumed. No further tuning, model substitution
or evaluation reruns may use this cohort. See the [model card](docs/MODEL_CARD.md)
and [final results](reports/phase16_3_3_holdout.md).

## Key facts

- **Dataset:** Zenodo record [4266157](https://zenodo.org/records/4266157) —
  continuous multi-sensor wearable data with daily subject-reported fatigue
  (healthy adults; 28 subjects, 973 recording days; 1-minute sensor resolution;
  daily PRO labels).
- **Approach:** Q1 fatigue-score regression and classification of genuine
  Q2 daily change and Q3/Q4 exhaustion responses.
- **Validation:** participant-grouped development folds and one final independent holdout comparison.

## Project structure

See [docs/ROADMAP.md](docs/ROADMAP.md) for the full roadmap, architecture,
phases, and limitations.

```text
data/       raw -> interim -> processed
src/fatigue data, features, models, explain, recommend, monitoring, utils
app/        React and Three.js dashboard with a FastAPI backend
notebooks/  lightweight analysis and aggregate visualizations
scripts/    pipeline entrypoints
tests/      Python unittest suite
docs/       roadmap, data dictionary, model card
```

## Setup (Windows CMD / PowerShell)

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Environment

- Python 3.13
- Target laptop: Intel Core Ultra 5 125H (14C/18T), ~8 GB RAM
  → `n_jobs` capped, low-memory dtypes, day-level modeling.

## Status

**Phases 0 through 16 are complete.** The pipeline covers data validation,
preprocessing, exploratory analysis, feature engineering, grouped regression
experiments and [performance diagnostics](reports/phase7_1_diagnostics_report.md).

The reference dataset contains 389 eligible daily Q1 fatigue scores (1–10)
from 27 participants and 128 predictors. Sensor timestamps are assumed to be
UTC. Absolute alignment and some sensor units remain unverified.

Frozen five-fold GroupKFold validation uses 318 assessments from 22 participants.
Extra Trees achieved participant-macro MAE of 2.0537 versus 2.064 for the
median baseline. The exploratory gain of about 0.5% is inconclusive because
the paired bootstrap interval includes zero. These are development results.

[Phase 7.2](reports/phase7_2_temporal_report.md) adds 33 development-only
temporal predictors for 161 total. Personal baselines require three consecutive
prior days of adequate sensor coverage and no questionnaire labels. The
regression results above predate this extension.

[Phase 8](reports/phase8_classification_report.md) compared four classifiers
using each question's own cutoff and the same frozen participant folds.
The most-frequent dummy had lower ordinal error than every learned model on
both exhaustion questions. Only two participants reported “Always” for each
question, limiting conclusions about that class.

[Phase 9](reports/phase9_optimization_report.md) evaluated 24 Q1 regression
configurations with nested grouped validation. Participant-macro MAE was
2.0454 versus 2.0640 for the median baseline. The paired improvement was
inconclusive (95% interval −0.0686 to 0.1094), and pooled R² was −0.0531.
Prior exploration on these same development participants may bias results
upward. Nested selection was excluded from the final comparison.

[Phase 10](reports/phase10_forecast_report.md) evaluated 244 consecutive-day
pairs from 22 development participants. At local day close, carrying forward
the latest valid Q1 yielded participant-macro MAE of 1.3387 for the next
day’s final valid Q1, compared with 1.9224 for the training median.
Persistence requires today’s self-report. Neither Ridge nor ExtraTrees beat
the median on this metric, so these results do not support sensor-only
forecasting. The [analysis notebook](notebooks/07_forecasting_analysis.ipynb)
shows coverage and uncertainty using only the aggregate report.

[Phase 11](reports/phase11_explainability_report.md) explains the original
Phase 7 models on unseen development participants. Pooled R² was negative
for Ridge (−0.4794) and ExtraTrees (−0.0312). Feature rankings varied
across folds. Correlated summaries can mask one another during permutation,
and changing one alone can create unrealistic observations. These results
describe model behavior and cannot establish causes of fatigue.

The [explanation notebook](notebooks/08_explainable_ai.ipynb) uses saved
aggregates without training. The explanation pipeline was verified with
SHAP 0.54.1, scikit-learn 1.10.0 and NumPy 2.5.5. These versions document
the tested environment. The dependency list is unpinned.

[Phase 12](reports/phase12_recommendation_report.md) provides optional,
nonclinical wellness suggestions. Predictions alone cannot trigger actions.
The [synthetic notebook](notebooks/09_recommendation_analysis.ipynb) shows
how the engine prioritizes suggestions and withholds them when evidence
is insufficient or contradictory. The 16 designed scenarios verify rule
behavior. They cannot establish real-world benefit or clinical validity.

[Phase 13](reports/phase13_replay_report.md) replayed 512,117 sensor events
from 22 development participants. All 161 predictors matched offline values
at 318 known assessment cutoffs. The [simulation notebook](notebooks/10_realtime_simulation.ipynb)
summarizes the replay. These retrospective checks establish feature parity
only. Continuous fatigue prediction remains unsupported. The simulator
withheld all scores because model performance was weak and no fitted
pipeline was approved for inference.

[Phase 14](app/README.md) adds the local interactive dashboard. Follow the
[setup and test instructions](app/README.md) for the additional locked API
and frontend dependencies before running the full suite. The replay uses
synthetic wearable readings and aggregate development reports only. The
interactive 3D figure is a navigation aid. Fatigue inference stays withheld.
Phase 14.1 adds [motion controls](app/README.md#motion-controls) and respects
system reduced-motion preferences.
Review the [desktop](reports/figures/phase14-desktop.png),
[mobile](reports/figures/phase14-mobile.png) and
[SVG fallback](reports/figures/phase14-svg.png) captures alongside the
[performance notes](app/README.md#visual-review).

**Phase 15** adds [My check-in](app/README.md#my-check-in), a separate
Q1–Q4 self-report with personal trends and attributed Phase 12 wellness
suggestions. History clears on reload by default. Saving on this device
requires consent and uses unencrypted browser storage. Avoid shared profiles.
See the [synthetic checks](reports/phase15_assessment_report.md),
[questionnaire](reports/figures/phase15-assessment.png),
[guidance](reports/figures/phase15-guidance.png) and
[mobile view](reports/figures/phase15-personal-mobile.png).

## After v1.0

GenkiX will finish the [current roadmap](docs/ROADMAP.md) before expanding.
Optional Edge AI is deferred to Advanced GenkiX after v1.0.
Keeping data preparation, inference, recommendations and the app independent
will let future datasets and models reuse the same interfaces. Possible
extensions include deep learning and Transformers for longer sensor histories,
retrieval-augmented generation (RAG) for sourced wellness information,
agentic AI for supervised workflows and MLOps for model monitoring.
Each extension will need evidence of value, privacy safeguards and a
resource budget.
