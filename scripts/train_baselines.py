"""Phase 6 entrypoint: grouped baseline fatigue regression models.

Usage (from the project root, with the venv active):
    python scripts/train_baselines.py

Outputs:
    data/interim/phase6_oof_predictions.parquet   (gitignored; OOF predictions)
    reports/phase6_baseline_models_report.md      (aggregate)
    reports/phase6_baseline_models_report.json    (aggregate)
    reports/figures/phase6_model_comparison.png   (one comparison figure)

Holdout assessments are never used. No hyperparameter tuning.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fatigue.models.baselines import (  # noqa: E402
    OOF_PARQUET,
    REPORT_JSON,
    run_baseline_models,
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
    report = run_baseline_models(save_oof=True, write_outputs=True, make_figure=True)

    report["git"] = {
        "head": _git(["rev-parse", "HEAD"]),
        "branch_status": _git(["status", "-sb", "--porcelain=1"]) or "clean-vs-index",
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    s, models = report["summary"], report["models"]
    print(f"Wrote {OOF_PARQUET.relative_to(PROJECT_ROOT)} (gitignored)")
    print("Wrote reports/phase6_baseline_models_report.md / .json + figure")
    print(f"Development: {s['n_dev_assessments']} assessments / {s['n_dev_participants']} "
          f"participants | holdout excluded: {s['n_holdout_assessments_excluded']}")
    print("model                | P-macro MAE | pooled MAE | pooled R2 | out(1-10) | overfit")
    for n in ("dummy_mean", "dummy_median", "linear", "ridge"):
        r = models[n]
        print(f"{n:20s} | {r['participant_macro_mae']:11.4f} | {r['pooled_mae']:10.4f} | "
              f"{r['pooled_r2']:9.4f} | {r['n_predictions_out_of_1_10']:9d} | "
              f"{r['possibly_overfitting']}")
    print(f"Best (primary metric): {s['best_model']} | reproducible: {s['reproducible']}")
    print(f"Runtime {s['runtime_seconds']} s | traced peak {s['traced_peak_memory_mb']} MB | "
          f"process peak RSS {s.get('process_peak_rss_mb')} MB")
    print(f"Total script wall-clock: {time.perf_counter() - t0:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
