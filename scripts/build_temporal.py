"""Build the Phase 7.2 development-only extension from frozen inputs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fatigue.data.temporal import run_temporal


if __name__ == "__main__":
    report = run_temporal()
    print(f"{report['assessments']} assessments, {report['added']} new predictors, "
          f"{report['runtime_seconds']} s, peak RSS {report['peak_rss_mb']} MB")
