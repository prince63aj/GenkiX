"""Synthetic checks for the isolated Phase 12 decision engine."""
import json
import unittest
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fatigue.recommend.scenarios import CASES, demonstrate, validate_scenarios
from fatigue.recommend.wellness_rules import HSE, NIMH, RuleConfig, WellnessContext, recommend


class RecommendationTests(unittest.TestCase):
    def test_synthetic_contract(self):
        for case in CASES:
            with self.subTest(case=case.title):
                result = demonstrate(case)
                self.assertEqual(result, demonstrate(case))
                self.assertEqual(tuple(d.rule for d in result if d.rule), case.rules)
                self.assertEqual(len(result), len(case.rules) or 1)
                for d in result:
                    self.assertEqual(d.status, case.expected)
                    self.assertTrue(d.source and d.rationale and d.limitations)
                    self.assertEqual(d.recommendation is None, case.expected != "suggested")
                    if d.rule:
                        self.assertIn(d.source, (HSE, NIMH))
                    json.dumps(d.to_dict(), allow_nan=False)

    def test_prediction_never_selects_or_suppresses_actions(self):
        for q1 in (None, 1, 2, 10):
            c = WellnessContext(q1=q1)
            expected = [d.recommendation for d in recommend(c)]
            for reliability in ("unknown", "weak", "unverified"):
                for p in (1, 5.6, 10):
                    result = recommend(replace(c, prediction=p, model_reliability=reliability))
                    self.assertEqual([d.recommendation for d in result], expected)
                    self.assertIn(reliability, " ".join(result[0].limitations))

    def test_invalid_inputs_fail_closed(self):
        for field, values in dict(q1=[0, True, 3.5, "4"], steps=[False, -1, 1.5],
                                  screen_work=[1, "yes"], coverage=[float("nan"), 1.1, True],
                                  missingness=[-1, float("inf")], prediction=[0, 11, "9"],
                                  model_reliability=["certain", None]).items():
            for value in values:
                with self.subTest(field=field, value=value):
                    result = recommend(replace(WellnessContext(q1=5), **{field: value}))
                    self.assertEqual(result[0].status, "invalid")
                    self.assertIsNone(result[0].recommendation)

    def test_quality_and_conflict(self):
        c = WellnessContext(screen_work=True, steps=0, coverage=1, missingness=0)
        for changes in (dict(steps=None), dict(coverage=.99), dict(missingness=.01),
                        dict(coverage=None), dict(missingness=None), dict(steps=1)):
            self.assertEqual(recommend(replace(c, **changes))[0].status, "abstained")
        for changes in (dict(coverage=0), dict(missingness=1)):
            self.assertEqual(recommend(replace(c, q1=6, **changes))[0].status, "conflict")
        self.assertEqual(recommend(replace(c, q1=6, coverage=.5))[0].rule, "reported_screen_break")

    def test_first_rule_wins_and_limit_follows_deduplication(self):
        c = WellnessContext(q1=7, screen_work=True, steps=0, coverage=1, missingness=0)
        cfg = RuleConfig(("observed_screen_break", "reported_screen_break", "relax"))
        result = recommend(c, cfg)
        self.assertEqual([d.rule for d in result], ["observed_screen_break", "relax"])
        self.assertEqual(len(set(d.recommendation for d in result)), 2)
        self.assertEqual(recommend(c)[0].rule, "reported_screen_break")

    def test_bad_configuration(self):
        for order, limit in [(("unknown",), 2), (("relax", "relax"), 2), ((), 0), ((), True)]:
            with self.assertRaises(ValueError):
                RuleConfig(order, limit)

    def test_saved_aggregate_and_notebook(self):
        report = json.loads((ROOT / "reports/phase12_recommendation_report.json").read_text())
        for key, value in validate_scenarios().items():
            self.assertEqual(report[key], value)
        self.assertEqual(sum(report["statuses"].values()), len(CASES))
        notebook = json.loads((ROOT / "notebooks/09_recommendation_analysis.ipynb").read_text(encoding="utf-8"))
        code = "".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
        self.assertIn("demonstrate(", code)
        for term in ("read_parquet", "SubjectID", ".fit(", "data/interim", "data/raw"):
            self.assertNotIn(term, code)
