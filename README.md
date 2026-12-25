# GenkiX — AI-Powered Fatigue Prediction and Adaptive Wellness System

An industry-oriented, end-to-end machine-learning prototype that estimates
fatigue from wearable physiological and physical-activity data, explains the
contributing factors, and recommends personalized adaptive wellness routines.

> **Disclaimer:** GenkiX is a **wellness research prototype**, not a medical
> diagnostic device. It does not provide clinical advice.

## Key facts

- **Dataset:** Zenodo record [4266157](https://zenodo.org/records/4266157) —
  continuous multi-sensor wearable data with daily subject-reported fatigue
  (healthy adults; 28 subjects, 973 recording days; 1-minute sensor resolution;
  daily PRO labels).
- **Approach:** regression-first fatigue-score prediction, plus classification
  into fatigue categories derived from the real score distribution.
- **Validation:** participant-level grouped cross-validation (no data leakage).

## Project structure

See [docs/ROADMAP.md](docs/ROADMAP.md) for the full roadmap, architecture,
phases, and limitations.

```text
data/       raw -> interim -> processed
src/fatigue data, features, models, explain, recommend, monitoring, utils
app/        Streamlit dashboard
notebooks/  EDA only
scripts/    pipeline entrypoints
tests/      pytest suite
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

Phase 0 (initialization & environment) complete. See the roadmap for progress.
