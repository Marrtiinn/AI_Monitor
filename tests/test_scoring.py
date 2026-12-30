import pytest
from pydantic import ValidationError

from qa.config import Item, Scorecard
from qa.models import AutoFailResult, BonusResult, CallEvaluation, CheckedClaim, Claim, ItemResult
from qa.scoring import EvaluationError, calculate_score


def items(**verdicts):
    verdicts = {"greeting": "pass", "intro": "pass", "objection": "pass", **verdicts}
    return [ItemResult(item_id=k, verdict=v, evidence="e") for k, v in verdicts.items() if v]


def rude(triggered=False):
    return [AutoFailResult(condition_id="rude", triggered=triggered, evidence="insult")]


def referral(achieved=False):
    return [BonusResult(bonus_id="referral", achieved=achieved, initiated_by="client", evidence="e")]


def claim(verdict):
    return CheckedClaim(
        claim=Claim(type="price", course="", statement="1000", quote="1000"),
        verdict=verdict, facts=[], explanation="",
    )


def run(scorecard, results=None, call_type="Fresh Lead", fail=False, bonus=False, **kwargs):
    return calculate_score(
        scorecard, call_type, items() if results is None else results, rude(fail), referral(bonus), **kwargs
    )


def test_all_passed(scorecard):
    result = run(scorecard)
    assert (result.score, result.passed, result.auto_fail) == (100, True, False)


def test_failed_items_are_deducted(scorecard):
    result = run(scorecard, items(greeting="fail", objection="fail"))
    assert result.score == 92.5
    assert {x.name: x.points for x in result.lines if x.status == "fail"} == {"Greeting": -5, "Objection": -2.5}


def test_bonus_is_added(scorecard):
    assert run(scorecard, items(greeting="fail", intro="fail"), bonus=True).score == 100
    scorecard.items[1].points = 30
    assert run(scorecard, items(greeting="fail", intro="fail"), bonus=True).score == 80


def test_bonus_is_capped_at_max_score(scorecard):
    assert run(scorecard, bonus=True).score == 100
    scorecard.max_score = 115
    assert run(scorecard, bonus=True).score == 115


def test_auto_fail_gives_zero_even_with_bonus(scorecard):
    result = run(scorecard, fail=True, bonus=True)
    assert (result.score, result.passed, result.auto_fail) == (0, False, True)
    assert [x.name for x in result.lines if x.status == "auto_fail"] == ["Rude"]


def test_auto_fail_is_a_fail_even_with_zero_pass_mark(scorecard):
    scorecard.pass_mark = 0
    assert run(scorecard, fail=True).passed is False


@pytest.mark.parametrize("verdict, score", [("contradicted", 0), ("supported", 100), ("not_found", 100)])
def test_only_contradicted_claims_auto_fail(scorecard, verdict, score):
    assert run(scorecard, claims=[claim(verdict)]).score == score


def test_contradicted_claim_costs_nothing_without_a_claims_condition(scorecard):
    scorecard.auto_fail = [c for c in scorecard.auto_fail if c.source == "model"]
    assert run(scorecard, claims=[claim("contradicted")]).score == 100


def test_model_cannot_report_a_claims_condition(scorecard):
    results = rude() + [AutoFailResult(condition_id="false_info", triggered=True, evidence="")]
    with pytest.raises(EvaluationError, match="unknown auto-fail condition 'false_info'"):
        calculate_score(scorecard, "Fresh Lead", items(), results, referral())


def test_items_for_another_call_type_are_ignored(scorecard):
    assert run(scorecard, items(deadline="fail")).score == 100
    assert run(scorecard, items(intro="fail", deadline="fail"), call_type="Follow-up").score == 80


def test_not_applicable_counts_only_for_optional_items(scorecard):
    assert run(scorecard, items(objection="not_applicable")).score == 100
    assert run(scorecard, items(greeting="not_applicable")).score == 95


def test_score_never_goes_below_zero(scorecard):
    scorecard.items[0].points = 500
    assert run(scorecard, items(greeting="fail")).score == 0


def test_pass_mark_is_inclusive(scorecard):
    scorecard.items[0].points = 20
    assert run(scorecard, items(greeting="fail")).passed is True
    scorecard.items[0].points = 20.5
    assert run(scorecard, items(greeting="fail")).passed is False


def test_missing_results_are_rejected(scorecard):
    with pytest.raises(EvaluationError, match="missing item 'intro'"):
        run(scorecard, items(intro=None))
    with pytest.raises(EvaluationError, match="missing auto-fail condition 'rude'"):
        calculate_score(scorecard, "Fresh Lead", items(), [], referral())
    with pytest.raises(EvaluationError, match="missing bonus 'referral'"):
        calculate_score(scorecard, "Fresh Lead", items(), rude(), [])


def test_unknown_and_duplicate_results_are_rejected(scorecard):
    with pytest.raises(EvaluationError, match="unknown item 'x'"):
        run(scorecard, items(x="pass"))
    with pytest.raises(EvaluationError, match="duplicate item 'greeting'"):
        run(scorecard, items() + items()[:1])


def test_allow_missing_marks_items_not_evaluated(scorecard):
    result = calculate_score(scorecard, "Fresh Lead", items(intro=None, greeting="fail"), allow_missing=True)
    assert result.score == 95
    assert {x.name: x.status for x in result.lines}["Intro"] == "not_evaluated"


def test_model_output_has_no_score_field():
    schema = str(CallEvaluation.model_json_schema()).lower()
    assert "score" not in schema.replace("scorecard", "") and "points" not in schema


def test_invalid_scorecards_are_rejected():
    item = dict(id="a", section="s", name="n", criteria="c")
    with pytest.raises(ValidationError):
        Item(points=-5, **item)
    with pytest.raises(ValidationError, match="duplicate ids: a"):
        Scorecard(items=[Item(points=1, **item), Item(points=1, **item)])
