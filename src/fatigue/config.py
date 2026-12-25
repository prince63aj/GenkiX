"""Central configuration for the GenkiX project.

Holds filesystem paths and shared constants in one place so they are not
scattered as magic strings across the codebase.
"""

from __future__ import annotations

from pathlib import Path

# --- Project layout ----------------------------------------------------------
# config.py lives at <project_root>/src/fatigue/config.py
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
INTERIM_DIR: Path = DATA_DIR / "interim"
PROCESSED_DIR: Path = DATA_DIR / "processed"

DOCS_DIR: Path = PROJECT_ROOT / "docs"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

# --- Reproducibility ---------------------------------------------------------
RANDOM_STATE: int = 42

# --- Hardware-constrained compute settings -----------------------------------
# Target machine: Intel Core Ultra 5 125H (14C/18T), ~8 GB RAM.
# Parallelism is capped to keep peak memory predictable and avoid swapping.
N_JOBS: int = 4
