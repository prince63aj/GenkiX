"""Phase 5 entrypoint: leakage-safe ML preprocessing and grouped validation.

Usage (from the project root, with the venv active):
    python scripts/build_ml_splits.py

Outputs:
    data/interim/phase5_splits/assessment_splits.parquet  (gitignored)
    data/interim/phase5_splits/participant_splits.json    (gitignored)
    reports/phase5_ml_preprocessing_report.md             (aggregate)
    reports/phase5_ml_preprocessing_report.json           (aggregate)

No model is trained.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fatigue.models.preprocessing import (  # noqa: E402
    REPORT_JSON,
    SPLIT_DIR,
    run_ml_preprocessing,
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
    report = run_ml_preprocessing(save_artifacts=True, write_outputs=True)

    report["git"] = {
        "head": _git(["rev-parse", "HEAD"]),
        "branch_status": _git(["status", "-sb", "--porcelain=1"]) or "clean-vs-index",
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    s = report["summary"]
    print(f"Wrote {SPLIT_DIR.relative_to(PROJECT_ROOT)} (gitignored)")
    print("Wrote reports/phase5_ml_preprocessing_report.md / .json")
    print(
        f"Assessments: {s['n_assessments']} from {s['n_participants']} participants | "
        f"predictors: {s['n_predictors']}"
    )
    print(
        f"Development: {s['n_dev_participants']} participants / {s['n_dev_assessments']} assessments | "
        f"Holdout: {s['n_holdout_participants']} / {s['n_holdout_assessments']}"
    )
    print(
        f"Folds: {s['n_folds']} | val-size imbalance ratio: {s['fold_val_size_imbalance_ratio']} | "
        f"validation passed: {report['validation']['passed']}"
    )
    print(
        f"Runtime {s['runtime_seconds']} s | traced peak {s['traced_peak_memory_mb']} MB | "
        f"process peak RSS {s.get('process_peak_rss_mb')} MB"
    )
    print(f"Total script wall-clock: {time.perf_counter() - t0:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
