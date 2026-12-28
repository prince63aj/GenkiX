"""Audit and, if feasible, evaluate next-day fatigue on development participants."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fatigue.models.forecasting import REPORT, run_forecast


if __name__ == "__main__":
    run_forecast()
    print(REPORT.with_suffix(".md"))
