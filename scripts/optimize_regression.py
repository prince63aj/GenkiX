"""Run Phase 9 serially with one native worker per library."""
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fatigue.models.optimization import REPORT, run_optimization


if __name__ == "__main__":
    run_optimization()
    print(REPORT.with_suffix(".md"))
