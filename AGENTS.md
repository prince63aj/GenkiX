# GenkiX contributor instructions

GenkiX is a wellness research prototype. Never claim clinical validity or invent fatigue labels or clinical thresholds.

## Architecture

- Preserve completed milestones. Check Git status, recent history, the relevant sections of `docs/ROADMAP.md`, `docs/DATA_DICTIONARY.md` and aggregate reports before editing. Phase 7.2 covers Temporal Feature Engineering. Phase 8 covers Fatigue Classification.
- Keep CLI entry points in `scripts/`. Use `src/fatigue/data/` for loading, validation, cleaning, EDA and feature engineering, and `src/fatigue/models/` for splits, pipelines, regression, classification, forecasting and diagnostics.
- Keep core logic and tests in reusable Python modules. Use lightweight companion notebooks for exploration, explanations and aggregate visualizations. Import existing modules and read saved aggregate reports. Never duplicate pipeline logic, retrain in notebooks or retain participant-level notebook outputs. Validate cells in order and review saved outputs for privacy.
- Keep participant data, split assignments and predictions in gitignored data directories. Store private outputs under `data/interim/`. Publish only privacy-reviewed aggregates in `reports/` and `reports/figures/`.

## Extensibility

- Complete GenkiX v1.0 before advanced expansion. Keep the current milestone order and scope.
- Keep dataset processing, model inference, recommendations and application logic independent. Use small, reusable components with explicit inputs and outputs. Keep dataset-specific parsing out of inference and UI code.
- Prefer backward-compatible interfaces. Document changes to feature names, units, timing or prediction formats and test compatibility with existing callers.
- Leave room for new datasets, deep learning (DL), Transformers, retrieval-augmented generation (RAG), agentic AI and MLOps. Defer abstractions, dependencies and refactoring until an approved milestone needs them.
- Preserve grouped validation, holdout isolation, privacy and the 8 GB memory budget across extensions. Minimize token use through focused reads, concise updates and aggregate summaries.

## Scientific constraints

- Zenodo 4266157 provides genuine daily Q1 fatigue scores (1–10). The reference dataset has 389 assessments from 27 participants and 128 predictors.
- Use only observations from the same participant available by the assessment cutoff. Exclude identifiers, questionnaire answers and future information from predictors. Preserve the primary UTC sensor assumption and document unresolved clock alignment and sensor units.
- Reuse frozen Phase 5 assignments. Development uses 318 assessments from 22 participants across five GroupKFold folds. Leave the 71 assessments from five holdout participants untouched until explicitly approved final evaluation. Never adjust splits based on performance.
- Fit imputation, scaling, feature selection, data-derived category thresholds and other learned transformations inside each training fold. Verify participant separation and temporal cutoffs. Evaluate out-of-fold regression predictions using participant-macro MAE, weighting participants equally.
- Compare against median dummy MAE 2.064. Extra Trees scored 2.0537 in exploratory testing. The paired bootstrap interval includes zero and model selection used the same predictions. Do not claim an established gain.

## Workflow

- Work one approved milestone at a time. Read only relevant files, keep responses concise and avoid unrelated refactoring. Use the existing Windows virtual environment and dependencies. Stream by participant and limit parallelism for 8 GB RAM.
- For implementation changes, add targeted tests and run `.venv\Scripts\python.exe -B -m unittest discover -s tests`. Validate artifacts, privacy and reproducibility. Review Git status and diffs, including new files.
- Report changes, checks, warnings and remaining gaps before requesting approval. Provide exact file-specific Git staging commands and a proposed commit message. Never commit or push without explicit approval.
