"""Score calculation. The only place where a score is produced."""
from collections.abc import Sequence

from qa.config import Scorecard
from qa.models import AutoFailResult, BonusResult, CheckedClaim, ItemResult, ScoreLine, ScoreResult


class EvaluationError(ValueError):
    """The results do not match the scorecard, so no score can be computed."""


def _index(results: Sequence, key: str, expected: set[str], required: set[str], kind: str) -> dict:
    by_id, problems = {}, []
    for result in results:
        result_id = getattr(result, key)
        if result_id not in expected:
            problems.append(f"unknown {kind} '{result_id}'")
        elif result_id in by_id:
            problems.append(f"duplicate {kind} '{result_id}'")
        by_id[result_id] = result
    problems += [f"missing {kind} '{i}'" for i in sorted(required - by_id.keys())]
    if problems:
        raise EvaluationError("; ".join(problems))
    return by_id


def calculate_score(
    scorecard: Scorecard,
    call_type: str,
    items: Sequence[ItemResult],
    auto_fail: Sequence[AutoFailResult] = (),
    bonus: Sequence[BonusResult] = (),
    claims: Sequence[CheckedClaim] = (),
    allow_missing: bool = False,
) -> ScoreResult:
    """score = base - failed items + bonuses, clamped to 0..max_score; any auto-fail gives 0.

    Items that do not apply to call_type cost nothing, whatever the verdict says.
    "not_applicable" is honoured only on optional items; elsewhere it counts as a fail.
    Missing results raise EvaluationError unless allow_missing is set (offline mode), in
    which case they are listed as not evaluated and cost nothing.
    """
    applicable = {i.id for i in scorecard.items if call_type in i.call_types}
    model_conditions = {c.id for c in scorecard.auto_fail if c.source == "model"}
    bonus_ids = {b.id for b in scorecard.bonus}

    def required(ids: set[str]) -> set[str]:
        return set() if allow_missing else ids

    item_results = _index(items, "item_id", {i.id for i in scorecard.items}, required(applicable), "item")
    fail_results = _index(auto_fail, "condition_id", model_conditions, required(model_conditions), "auto-fail condition")
    bonus_results = _index(bonus, "bonus_id", bonus_ids, required(bonus_ids), "bonus")

    score = scorecard.base_score
    lines = []
    for item in scorecard.items:
        result = item_results.get(item.id)
        evidence = result.evidence if result else ""
        if item.id not in applicable:
            status, evidence = "not_applicable", ""
        elif result is None:
            status = "not_evaluated"
        elif result.verdict == "not_applicable" and not item.optional:
            status = "fail"
        else:
            status = result.verdict
        points = -item.points if status == "fail" else 0
        score += points
        lines.append(ScoreLine(section=item.section, name=item.name, status=status, points=points, evidence=evidence))

    for entry in scorecard.bonus:
        result = bonus_results.get(entry.id)
        if result and result.achieved:
            score += entry.points
            lines.append(ScoreLine(section="مكافأة", name=entry.name, status="bonus", points=entry.points, evidence=result.evidence))

    failed = False
    contradicted = [c for c in claims if c.verdict == "contradicted"]
    for condition in scorecard.auto_fail:
        if condition.source == "claims":
            triggered = bool(contradicted)
            evidence = " | ".join(f"{c.claim.statement} ({c.explanation})" for c in contradicted)
        else:
            result = fail_results.get(condition.id)
            triggered = bool(result and result.triggered)
            evidence = result.evidence if result else ""
        if triggered:
            failed = True
            lines.append(ScoreLine(section="رسوب تلقائي", name=condition.name, status="auto_fail", points=0, evidence=evidence))

    score = 0 if failed else round(max(0, min(scorecard.max_score, score)), 2)
    return ScoreResult(
        score=score, passed=not failed and score >= scorecard.pass_mark, auto_fail=failed, lines=lines
    )
