"""Phase 2 entrypoint: run the leak-free cleaning/preprocessing pipeline.

Usage (from the project root, with the venv active):
    python scripts/preprocess_dataset.py

Outputs (raw data is never modified):
    reports/phase2_preprocessing_report.md      (aggregate, privacy-reviewed)
    reports/phase2_preprocessing_report.json    (aggregate, privacy-reviewed)

Participant-level artefacts are written to gitignored ``data/`` paths:
    data/interim/sensor_clean/subjectID_<n>.parquet
    data/interim/pro_clean.parquet
    data/interim/day_coverage.parquet
    data/processed/participant_day.parquet
    data/interim/phase2_local_audit/repeated_assessments.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fatigue.config import RAW_DIR, REPORTS_DIR  # noqa: E402
from fatigue.data.preprocess import (  # noqa: E402
    preprocess_dataset,
    render_markdown,
)


def main() -> int:
    report = preprocess_dataset(RAW_DIR, write_outputs=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    json_path = REPORTS_DIR / "phase2_preprocessing_report.json"
    md_path = REPORTS_DIR / "phase2_preprocessing_report.md"

    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    s = report["summary"]
    ba = report["before_after"]
    fn = report["alignment"]["funnel"]
    print(f"Wrote {md_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {json_path.relative_to(PROJECT_ROOT)}")
    print(
        f"Rows: {ba['sensor_rows_raw']:,} raw -> "
        f"{ba['sensor_rows_stored']:,} stored "
        f"({ba['sensor_rows_empty_presumed_nonwear']:,} presumed non-wear dropped)"
    )
    print(
        f"PRO: {ba['pro_rows_raw']:,} rows | "
        f"{report['pro']['questions']['Q1']['valid_numeric']:,} valid Q1 scores"
    )
    print(
        f"Eligibility funnel: {fn['q1_answers']:,} Q1 answers -> "
        f"{fn['unique_subject_days']:,} subject-days -> "
        f"{fn['with_valid_q1']:,} valid Q1 -> "
        f"{fn['with_valid_q1_and_sensor_day']:,} with sensor day -> "
        f"{fn['eligible_pre_assessment_ge20']:,} eligible"
    )
    print(
        f"Final: {s['n_eligible_assessments']:,} eligible assessments from "
        f"{s['n_eligible_subjects']} subjects | "
        f"runtime {s['elapsed_seconds']} s | "
        f"traced peak {s['traced_peak_memory_mb']} MB | "
        f"process peak RSS {s['process_peak_rss_mb']} MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
