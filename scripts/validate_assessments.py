"""Write aggregate Phase 15 API checks from synthetic requests only."""
import json
import sys
from pathlib import Path
from time import perf_counter

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from app.backend.assessment_checks import validate_assessments
from app.backend.main import app
from fatigue.config import REPORTS_DIR


def main():
    start = perf_counter()
    with TestClient(app) as client:
        report = validate_assessments(client)
        if validate_assessments(client) != report:
            raise AssertionError("Inconsistent results across passes")
    lines = [
        "# Phase 15 — Self-report and wellness integration", "",
        f"Both passes matched the expected outcomes for {report['synthetic_scenarios']} "
        "synthetic requests. Counts below cover one pass.", "",
        "| Outcome | Requests |", "|---|---:|",
        *[f"| {k} | {v} |" for k, v in report["outcomes"].items()], "",
        "| Phase 12 rule | Actions |", "|---|---:|",
        *[f"| {k} | {v} |" for k, v in report["actions_by_rule"].items()], "",
        "Checks cover required answers, invalid values, extra fields, rule order, attribution, "
        "rationale, limitations, abstention, null predictions and cache controls. "
        "Only Q1 and optional screen work enter the rules. No sensors or participant data "
        "were supplied. These counts describe software behavior and cannot establish benefit.",
    ]
    path = REPORTS_DIR / "phase15_assessment_report"
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Two synthetic passes in {perf_counter() - start:.3f} s")


if __name__ == "__main__":
    main()
