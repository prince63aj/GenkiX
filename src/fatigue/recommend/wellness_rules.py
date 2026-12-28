"""Pure, deterministic wellness decisions. No dataset, model or UI dependency."""
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Literal

Status = Literal["suggested", "abstained", "invalid", "conflict"]
Reliability = Literal["unknown", "weak", "unverified"]
Rule = Literal["reported_screen_break", "observed_screen_break", "priorities", "relax"]
RULES: tuple[Rule, ...] = ("reported_screen_break", "observed_screen_break", "priorities", "relax")
HSE = "https://www.hse.gov.uk/msd/dse/work-routine.htm"
NIMH = "https://www.nimh.nih.gov/health/topics/caring-for-your-mental-health"
POLICY = "GenkiX Phase 12 input and abstention policy"
LIMIT = "Optional general wellness guidance. No diagnosis or estimate of fatigue severity."


@dataclass(frozen=True)
class WellnessContext:
    """Current check-in. Sensor fields must describe the same completed window.

    Coverage is the fraction of expected minute slots with a sensor row.
    Missingness is the fraction of those rows without a usable step count.
    Steps is the total over usable minutes. None means unavailable.
    """
    q1: int | None = None
    screen_work: bool | None = None
    steps: int | None = None
    coverage: float | None = None
    missingness: float | None = None
    prediction: float | None = None
    model_reliability: Reliability = "unknown"


@dataclass(frozen=True)
class RuleConfig:
    """Earlier rules have higher priority. Omit a rule to disable it."""
    order: tuple[Rule, ...] = RULES
    max_actions: int = 2

    def __post_init__(self):
        if (not isinstance(self.order, tuple) or any(r not in RULES for r in self.order)
                or len(set(self.order)) != len(self.order)
                or type(self.max_actions) is not int or self.max_actions < 1):
            raise ValueError("Use unique known rules and a positive integer action limit")


@dataclass(frozen=True)
class Recommendation:
    status: Status
    recommendation: str | None
    rationale: str
    source: str
    limitations: tuple[str, ...]
    rule: Rule | None = None

    def to_dict(self) -> dict:
        """JSON-compatible evidence for read-only presentation or retrieval."""
        return asdict(self)


def _problem(c: WellnessContext) -> tuple[Status, str] | None:
    if c.q1 is not None and (type(c.q1) is not int or not 1 <= c.q1 <= 10):
        return "invalid", "Q1 requires an integer from 1 to 10."
    if c.screen_work is not None and type(c.screen_work) is not bool:
        return "invalid", "Screen work must be explicitly true, false or unavailable."
    if c.steps is not None and (type(c.steps) is not int or c.steps < 0):
        return "invalid", "Steps must be a nonnegative integer."
    for name, value, low, high in (("Coverage", c.coverage, 0, 1),
                                    ("Missingness", c.missingness, 0, 1),
                                    ("Prediction", c.prediction, 1, 10)):
        if value is not None and (type(value) not in (int, float) or not low <= value <= high
                                  or not isfinite(value)):
            return "invalid", f"{name} must be finite and between {low} and {high}."
    if c.model_reliability not in ("unknown", "weak", "unverified"):
        return "invalid", "Unsupported model reliability designation."
    if c.steps is not None and (c.coverage == 0 or c.missingness == 1):
        return "conflict", "A step total was supplied without usable observations."
    if c.coverage == 0 and c.missingness is not None:
        return "conflict", "Missingness among recorded rows is undefined when no rows exist."
    return None


def recommend(context: WellnessContext, config: RuleConfig = RuleConfig()) -> tuple[Recommendation, ...]:
    """Return prioritized actions or one explicit no-action decision."""
    problem = _problem(context)
    if problem:
        status, reason = problem
        return (Recommendation(status, None, reason, POLICY, (LIMIT,)),)

    limits = [LIMIT]
    if context.prediction is not None:
        limits.append(f"Model reliability is {context.model_reliability}. Predictions never select actions.")
    complete = context.steps is not None and context.coverage == 1 and context.missingness == 0
    if not complete and any(v is not None for v in (context.steps, context.coverage, context.missingness)):
        limits.append("Incomplete step evidence was excluded. Missing minutes cannot establish inactivity.")
    # The questionnaire itself defines 1 as no fatigue. No severity bins are inferred.
    reported = context.q1 is not None and context.q1 != 1
    options = {}
    pause = "Consider a short break from the screen or switch to a different task."
    if reported:
        reason = "Your check-in reports some fatigue."
        if context.screen_work:
            options["reported_screen_break"] = (pause, reason + " You also reported screen work.", HSE)
        options["priorities"] = ("Choose what needs attention now and what can wait.", reason, NIMH)
        options["relax"] = ("Make time for a relaxing activity you enjoy.", reason, NIMH)
    if context.screen_work and complete and context.steps == 0:
        options["observed_screen_break"] = (
            pause, "You reported screen work. The complete window recorded no steps. "
            "This does not establish posture or fatigue.", HSE)
    chosen = {}
    for rule in config.order:
        if rule in options:
            action, reason, source = options[rule]
            chosen.setdefault(action, Recommendation("suggested", action, reason, source, tuple(limits), rule))
            if len(chosen) == config.max_actions:
                break
    if chosen:
        return tuple(chosen.values())
    return (Recommendation("abstained", None, "No enabled rule has sufficient supporting evidence.",
                           POLICY, tuple(limits)),)
