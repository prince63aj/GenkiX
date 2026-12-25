"""Raw dataset loaders for the GenkiX project.

Dataset: "Continuous multi-sensor wearable data and daily subject-reported
fatigue of healthy adults" (Zenodo record 4266157).

Layout in ``data/raw``:
  - ``fatiguePROs.csv``      : long-format daily patient-reported outcomes (PROs)
  - ``subjectID_<n>.csv``    : 1-minute multisensor time series per participant

These loaders are read-only and never modify the original files.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import RAW_DIR

# Timestamps in both files use ``dd.MM.yy HH:MM`` (verified: parsing succeeds
# with zero failures, and day values >12 occur in the first field).
TIMESTAMP_FORMAT: str = "%d.%m.%y %H:%M"

SUBJECT_FILE_GLOB: str = "subjectID_*.csv"
PRO_FILENAME: str = "fatiguePROs.csv"


def list_subject_files(raw_dir: Path = RAW_DIR) -> list[Path]:
    """Return participant files sorted by numeric subject id."""
    files = list(Path(raw_dir).glob(SUBJECT_FILE_GLOB))
    return sorted(files, key=lambda p: int(p.stem.split("_")[1]))


def subject_id_from_path(path: Path) -> int:
    """Extract the numeric participant id from a ``subjectID_<n>.csv`` path."""
    return int(Path(path).stem.split("_")[1])


def load_subject(path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    """Load one participant time-series file, parsing ``Timestamp``."""
    df = pd.read_csv(path, usecols=usecols)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], format=TIMESTAMP_FORMAT, errors="coerce")
    return df


def load_pro(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load the PRO questionnaire file and parse ``DateTime``."""
    df = pd.read_csv(Path(raw_dir) / PRO_FILENAME)
    df["DateTime"] = pd.to_datetime(df["DateTime"], format=TIMESTAMP_FORMAT, errors="coerce")
    return df
