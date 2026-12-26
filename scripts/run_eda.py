"""Phase 3 entrypoint: run the exploratory data analysis (EDA) pipeline.

Usage (from the project root, with the venv active):
    python scripts/run_eda.py

Outputs (raw data is never modified):
    reports/phase3_eda_report.md                 (aggregate, privacy-reviewed)
    reports/phase3_eda_report.json               (aggregate, privacy-reviewed)
    reports/figures/phase3_*.png                 (aggregate figures)

Participant-level artefacts are written to gitignored ``data/`` paths:
    data/interim/phase3_local_eda/participant_analysis.json
    data/interim/phase3_local_eda/sensor_per_subject.json
    data/interim/phase3_local_eda/figures/local_*.png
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
from fatigue.data.eda import render_markdown, run_eda  # noqa: E402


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
    report = run_eda(RAW_DIR, write_outputs=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Record the exact code/inputs revision without publishing participant data.
    report["git"] = {
        "head": _git(["rev-parse", "HEAD"]),
        "phase2_commit": "8305dceff7b69adf407e1e2e472b97735adf0d0b",
        "branch_status": _git(["status", "-sb", "--porcelain=1"]) or "clean-vs-index",
    }

    json_path = REPORTS_DIR / "phase3_eda_report.json"
    md_path = REPORTS_DIR / "phase3_eda_report.md"
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    s = report["summary"]
    print(f"Wrote {md_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {json_path.relative_to(PROJECT_ROOT)}")
    print(
        f"Eligible assessments: {s['n_eligible_assessments']:,} from "
        f"{s['n_eligible_subjects']} subjects | sensor-local: {s['n_eligible_sensor_local']:,}"
    )
    print(
        f"Participant-days: {s['n_participant_days']:,} | cleaned rows: "
        f"{s['n_rows_cleaned_total']:,} | channels: {s['n_channels']}"
    )
    print(
        f"Figures: {len(report['figures'])} aggregate (reports/figures) | "
        f"{len(report['local_artifacts']['local_figures'])} local (gitignored)"
    )
    print(
        f"Runtime {s['runtime_seconds']} s | traced peak {s['traced_peak_memory_mb']} MB | "
        f"process peak RSS {s['process_peak_rss_mb']} MB | "
        f"prerequisites passed: {report['prerequisites']['passed']}"
    )
    print(f"Total script wall-clock: {time.perf_counter() - t0:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
