"""Synthetic examples only. No participant records or model inference."""
from collections import Counter
from dataclasses import dataclass

from .wellness_rules import RuleConfig, Status, WellnessContext, recommend


@dataclass(frozen=True)
class Scenario:
    title: str
    context: WellnessContext
    expected: Status
    rules: tuple[str, ...] = ()
    config: RuleConfig = RuleConfig()


CASES = (
    Scenario("No input", WellnessContext(), "abstained"),
    Scenario("No reported fatigue", WellnessContext(q1=1), "abstained"),
    Scenario("Weak prediction alone", WellnessContext(prediction=10, model_reliability="weak"), "abstained"),
    Scenario("Prediction disagrees with report",
             WellnessContext(q1=1, prediction=9, model_reliability="weak"), "abstained"),
    Scenario("Check-in alone", WellnessContext(q1=4), "suggested", ("priorities", "relax")),
    Scenario("Screen work and report", WellnessContext(q1=7, screen_work=True), "suggested",
             ("reported_screen_break", "priorities")),
    Scenario("Complete sensor context", WellnessContext(screen_work=True, steps=0, coverage=1, missingness=0),
             "suggested", ("observed_screen_break",)),
    Scenario("No screen context", WellnessContext(steps=0, coverage=1, missingness=0), "abstained"),
    Scenario("Incomplete window", WellnessContext(screen_work=True, steps=0, coverage=.5, missingness=0),
             "abstained"),
    Scenario("Missing steps with report", WellnessContext(q1=3, steps=0, coverage=1, missingness=.4),
             "suggested", ("priorities", "relax")),
    Scenario("Overlapping rules", WellnessContext(q1=5, screen_work=True, steps=0, coverage=1, missingness=0),
             "suggested", ("reported_screen_break", "priorities")),
    Scenario("Contradictory observations", WellnessContext(q1=3, steps=4, coverage=0), "conflict"),
    Scenario("Invalid response", WellnessContext(q1=11), "invalid"),
    Scenario("Invalid quality", WellnessContext(coverage=-1), "invalid"),
    Scenario("Configured priority", WellnessContext(q1=6), "suggested", ("relax",),
             RuleConfig(order=("relax", "priorities"), max_actions=1)),
    Scenario("Disabled rules", WellnessContext(q1=5), "abstained", config=RuleConfig(order=())),
)


def demonstrate(case: Scenario):
    return recommend(case.context, case.config)


def validate_scenarios():
    statuses, rules, sources = Counter(), Counter(), Counter()
    for case in CASES:
        decisions = demonstrate(case)
        selected = tuple(d.rule for d in decisions if d.rule)
        if (not decisions or any(d.status != case.expected for d in decisions)
                or selected != case.rules or decisions != demonstrate(case)):
            raise AssertionError(case.title)
        statuses[case.expected] += 1
        rules.update(selected)
        sources.update(d.source for d in decisions if d.rule)
    return dict(scope="synthetic only", scenarios=len(CASES), statuses=dict(statuses),
                actions=sum(rules.values()), rules=dict(rules), sources=dict(sources))
