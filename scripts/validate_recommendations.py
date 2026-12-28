"""Run deterministic synthetic checks and publish only aggregate counts."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fatigue.config import REPORTS_DIR
from fatigue.data.preprocess import _process_peak_rss_mb
from fatigue.recommend.scenarios import validate_scenarios
from fatigue.recommend.wellness_rules import HSE, NIMH, RuleConfig


def main():
    start = time.perf_counter()
    report = validate_scenarios()
    report.update(runtime_ms=round((time.perf_counter() - start) * 1000, 3),
                  peak_rss_mb=_process_peak_rss_mb(), default_order=RuleConfig().order,
                  max_actions=RuleConfig().max_actions)
    lines = [
        "# Phase 12 — Adaptive wellness recommendations", "",
        f"All {report['scenarios']} synthetic scenarios matched expected statuses and rule order "
        f"on two passes. They produced {report['actions']} actions across scenarios "
        "on the first pass. These checks measure behavior only. They provide no evidence of wellness benefit.",
        "", "## Outcomes", "", "| Status | Scenarios |", "|---|---:|",
        *[f"| {k} | {v} |" for k, v in report["statuses"].items()],
        "", "## Default priority and attribution", "",
        "| Rule in priority order | Actions across scenarios | Guidance |", "|---|---:|---|",
        *[f"| {rule} | {report['rules'].get(rule, 0)} | " +
          (f"[HSE work routine and breaks]({HSE})" if rule.endswith("screen_break")
           else f"[NIMH self-care]({NIMH})") + " |" for rule in report["default_order"]],
        "", "Sources support the general suggestions. GenkiX defines eligibility, ordering and abstention. "
        "The first matching rule for each action wins, with at most two actions by default. "
        "Invalid or contradictory evidence blocks all suggestions. Insufficient evidence yields abstention.",
        "", "Q1 uses its original no-fatigue anchor of 1. Other valid answers permit optional self-care "
        "without assigning severity. Screen breaks require explicit screen work and either a fatigue "
        "report or a complete observation window with zero steps. Coverage measures recorded minute slots "
        "among expected slots. Missingness measures unusable step readings among recorded slots. "
        "Zero steps cannot establish posture, inactivity or fatigue. Predictions never trigger actions.",
        "", "Inputs must refer to the current check-in and a completed sensor window. No clinical "
        "assessment, confidence estimate, participant data, model fitting or external request is involved.",
        "", f"Synthetic validation took {report['runtime_ms']} ms excluding imports and file I/O. "
        f"Peak process RSS including the shared profiling module was {report['peak_rss_mb']} MB.",
    ]
    path = REPORTS_DIR / "phase12_recommendation_report"
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path.with_suffix(".md"))


if __name__ == "__main__":
    main()
