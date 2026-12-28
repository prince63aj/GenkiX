"""Reconstruct only the two Phase 7 models needed for validation explanations."""
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fatigue.explain.regression import REPORT, run_explanations


if __name__ == "__main__":
    run_explanations()
    print(REPORT.with_suffix(".md"))
