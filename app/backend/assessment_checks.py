"""Synthetic contract checks. No history, participant files or fitted models."""
from collections import Counter

from fatigue.recommend.wellness_rules import HSE, NIMH, POLICY


def validate_assessments(client):
    """Exercise the local API and return counts only."""
    base = dict(q1=4, q2="Same", q3="Sometimes", q4="Regularly")
    cases = [
        (dict(q1=1), [None]),
        (dict(q1=1, screen_work=True, q2="Worse", q3="Often", q4="Always"), [None]),
        (dict(q1=2, q2="Better", q3="Never"), ["priorities", "relax"]),
        (dict(screen_work=False), ["priorities", "relax"]),
        (dict(screen_work=True), ["reported_screen_break", "priorities"]),
        (dict(q1=10, screen_work=True), ["reported_screen_break", "priorities"]),
        (dict(q1=10, q4="Never", screen_work=None), ["priorities", "relax"]),
    ]
    invalid = [
        dict(q1=v) for v in (True, 0, 11, 4.5, "4", None)
    ] + [
        dict(q2="Often"), dict(q3="Same"), dict(q4=1), dict(screen_work=1),
        dict(prediction=5), dict(steps=0), dict(participant="private-marker"),
    ]
    outcomes, rules = Counter(), Counter()
    for overrides, expected in cases:
        response = client.post("/api/assessments", json=base | overrides)
        result = response.json()
        if (response.status_code != 200 or response.headers.get("cache-control") != "no-store"
                or set(result) != {"source", "prediction", "decisions"}
                or result["source"] != "self_report" or result["prediction"] is not None
                or [d["rule"] for d in result["decisions"]] != expected):
            raise AssertionError("Unexpected assessment response or rule order")
        status = "abstained" if expected == [None] else "suggested"
        outcomes[status] += 1
        for decision in result["decisions"]:
            rule = decision["rule"]
            source = POLICY if not rule else HSE if rule == "reported_screen_break" else NIMH
            if (decision["source"] != source or decision["status"] != status
                    or not decision["rationale"] or not decision["limitations"]
                    or bool(decision["recommendation"]) != bool(rule)):
                raise AssertionError("Unexpected wellness evidence")
            if rule:
                rules[rule] += 1
    for payload in [base | patch for patch in invalid] + [
            {k: v for k, v in base.items() if k != missing} for missing in base]:
        response = client.post("/api/assessments", json=payload)
        if (response.status_code != 422 or response.headers.get("cache-control") != "no-store"
                or set(response.json()) != {"detail"} or not isinstance(response.json()["detail"], str)
                or "private-marker" in response.text):
            raise AssertionError("Invalid request was accepted or echoed")
        outcomes["rejected"] += 1
    return {"synthetic_scenarios": sum(outcomes.values()), "outcomes": dict(outcomes),
            "actions_by_rule": dict(rules)}
