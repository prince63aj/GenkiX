"""Run sequential Phase 8 development classification."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fatigue.models.classification import REPORT, run_classification


if __name__ == "__main__":
    run_classification()
    print(REPORT.with_suffix(".md"))
