"""Phase 7.1 entrypoint: fatigue regression performance diagnostics.

Usage (from the project root, with the venv active):
    python scripts/run_diagnostics.py

Outputs:
    data/interim/phase7_1_participant_diagnostics.parquet   (gitignored; per-participant)
    reports/phase7_1_diagnostics_report.md                  (aggregate)
    reports/phase7_1_diagnostics_report.json                (aggregate)
    reports/figures/phase7_1_target_distribution.png
    reports/figures/phase7_1_residual_diagnostics.png
    reports/figures/phase7_1_paired_comparison.png

Development data only. No holdout access, no retraining, no tuning, no split changes.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fatigue.models.diagnostics import (  # noqa: E402
    REPORT_JSON,
    run_diagnostics,
)


def _git(args: list[str]) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False
        )
        return out.stdout.strip() or None
    except OSError:
        return None


def main() -> int:
    t0 = time.perf_counter()
    report = run_diagnostics(write_outputs=True, make_figures=True,
                             save_participant_detail=True)

    report["git"] = {"head": _git(["rev-parse", "HEAD"])}
    REPORT_JSON.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    s, v = report["summary"], report["variance_decomposition"]
    print("Phase 7.1 diagnostics written to reports/ and reports/figures/")
    print(f"dev assessments {report['scope']['n_dev_assessments']} | participants "
          f"{report['scope']['n_dev_participants']} | holdout excluded "
          f"{report['scope']['n_holdout_assessments_excluded']}")
    print(f"variance between {v['between_fraction']:.3f} / within {v['within_fraction']:.3f}")
    print(f"assoc pooled |rho| {s['pooled_max_abs_rho']} | ET pooled MAE "
          f"{s['pooled_mae_extra_trees']}")
    print(f"paired vs dummy_median {s['paired_difference_pct']}% CI {s['paired_ci95']} "
          f"excludes0={s['paired_excludes_zero']}")
    print(f"permutation importance: {s['permutation_importance']}")
    print(f"runtime {report['runtime_seconds']} s | traced {report['traced_peak_memory_mb']} MB "
          f"| RSS {s['process_peak_rss_mb']} MB | wall {time.perf_counter() - t0:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
