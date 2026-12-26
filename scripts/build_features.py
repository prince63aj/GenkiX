"""Phase 4 entrypoint: build the assessment-level feature table.

Usage (from the project root, with the venv active):
    python scripts/build_features.py

Outputs (raw data is never modified):
    data/processed/features_assessment.parquet   (gitignored; 389 x ~130)
    reports/phase4_feature_report.md             (aggregate, privacy-reviewed)
    reports/phase4_feature_report.json           (aggregate, privacy-reviewed)
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fatigue.config import RAW_DIR, REPORTS_DIR  # noqa: E402
from fatigue.data.features import (  # noqa: E402
    FEATURE_PARQUET,
    run_feature_engineering,
)


def _git(args: list[str]) -> str | None:
    """Return trimmed stdout of a git command, or None if unavailable."""
    try:
        out = subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False
        )
        return out.stdout.strip() or None
    except OSError:
        return None


def main() -> int:
    t0 = time.perf_counter()
    report = run_feature_engineering(RAW_DIR, save_parquet=True, write_outputs=True)

    report["git"] = {
        "head": _git(["rev-parse", "HEAD"]),
        "branch_status": _git(["status", "-sb", "--porcelain=1"]) or "clean-vs-index",
    }
    (REPORTS_DIR / "phase4_feature_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )

    s = report["summary"]
    print(f"Wrote {FEATURE_PARQUET.relative_to(PROJECT_ROOT)}")
    print(f"Wrote reports/phase4_feature_report.md / .json")
    print(
        f"Assessments: {s['n_assessments']} from {s['n_participants']} participants | "
        f"predictors: {s['n_predictors']} | total columns: {s['n_columns_total']}"
    )
    print(
        f"Runtime {s['runtime_seconds']} s | traced peak {s['traced_peak_memory_mb']} MB | "
        f"process peak RSS {s['process_peak_rss_mb']} MB"
    )
    print(f"Validation passed: {report['validation']['passed']}")
    print(f"Total script wall-clock: {time.perf_counter() - t0:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
