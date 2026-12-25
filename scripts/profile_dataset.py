"""Phase 1 entrypoint: profile the raw GenkiX dataset and write reports.

Usage (from the project root, with the venv active):
    python scripts/profile_dataset.py

Outputs (raw data is never modified):
    reports/phase1_dataset_profile.md
    reports/phase1_dataset_profile.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fatigue.config import RAW_DIR, REPORTS_DIR  # noqa: E402
from fatigue.data.validate import profile_dataset, render_markdown  # noqa: E402


def main() -> int:
    profile = profile_dataset(RAW_DIR)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    json_path = REPORTS_DIR / "phase1_dataset_profile.json"
    md_path = REPORTS_DIR / "phase1_dataset_profile.md"

    json_path.write_text(json.dumps(profile, indent=2, default=str), encoding="utf-8")
    md_path.write_text(render_markdown(profile), encoding="utf-8")

    s = profile["summary"]
    print(f"Wrote {md_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {json_path.relative_to(PROJECT_ROOT)}")
    print(
        f"Summary: {s['n_subject_files']} files | "
        f"{s['total_sensor_rows']:,} sensor rows "
        f"({s['total_sensor_rows_with_data']:,} with data) | "
        f"{s['total_recorded_days']:,} recorded subject-days | "
        f"{s['total_data_days']:,} data subject-days"
    )
    print(
        f"PRO: {s['total_pro_rows']:,} rows | "
        f"{profile['pro']['n_subjects']} subjects | "
        f"{s['total_pro_subject_days']:,} PRO subject-days"
    )
    print(
        f"Fatigue: {s['fatigue_answers']:,} answers | "
        f"{s['total_fatigue_subject_days']:,} subject-days | "
        f"overlap lax: {s['total_fatigue_overlap_data']:,} | "
        f"overlap >=20% complete: {s['total_fatigue_overlap_strict']:,} | "
        f"schema variants: {s['n_schema_variants']}"
    )
    print(
        f"Integrity: MD5 verified = {s['checksums_all_verified']} "
        f"(mismatches: {s['n_checksum_mismatch']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
