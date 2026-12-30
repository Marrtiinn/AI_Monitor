import json
from types import SimpleNamespace

import pytest

from qa.config import load_example_config
from qa.gemini import GeminiAuditor, build_evaluation_prompt
from qa.offline import analyze_offline
from qa.retrieval import Retriever, build_facts
from qa.scoring import EvaluationError


@pytest.fixture
def config():
    return load_example_config()


class FakeClient:
    """Returns queued JSON answers. Embeds a text as the words it contains."""

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []
        self.models = self

    def generate_content(self, model, contents, config):
        self.prompts.append(contents)
        return SimpleNamespace(text=json.dumps(self.answers.pop(0)))

    def embed_content(self, model, contents):
        words = ["price", "سعر", "المدرب", "البيانات", "المشاريع", "الدفع"]
        return SimpleNamespace(embeddings=[
            SimpleNamespace(values=[float(w in c.parts[0].text) for w in words] + [0.1]) for c in contents
        ])


def evaluation(config, claims=(), **changes):
    return {
        "transcription": "الموظف: أهلا", "call_type": "Fresh Lead",
        "items": [{"item_id": i.id, "verdict": "pass", "evidence": ""} for i in config.scorecard.items],
        "auto_fail": [{"condition_id": "rude", "triggered": False, "evidence": ""}],
        "bonus": [{"bonus_id": "referral", "achieved": False, "initiated_by": "none", "evidence": ""}],
        "claims": list(claims), "strengths": [], "main_errors": [], "improvement_plan": [],
        "client_type": "", "buying_signals": [], "missed_opportunities": [], "closing_probability": "",
        **changes,
    }


CLAIM = {"type": "price", "course": "تحليل البيانات", "statement": "السعر 900 ريال", "quote": "900"}


def verdict(**changes):
    return {"results": [{"claim_index": 0, "verdict": "contradicted", "fact_ids": ["course1.price"],
                         "explanation": "x", **changes}]}


@pytest.mark.parametrize("query, expected", [
    ("سعر دورة تحليل البيانات 900 ريال", "course1.price"),
    ("المدرب في دورة إدارة المشاريع هو عادل", "course2.instructor"),
    ("هل يوجد تقسيط", "company.payment"),
])
def test_lexical_search_finds_the_fact(config, query, expected):
    assert Retriever(build_facts(config)).search([query])[0][0].id == expected


def test_contradicted_claim_makes_the_score_zero(config):
    client = FakeClient(evaluation(config, [CLAIM]), verdict())
    report = GeminiAuditor(config, client=client).analyze("x")
    assert report.result.score == 0
    assert "1500" in report.claims[0].facts[0]
    assert "1500" in client.prompts[1][0]  # the retrieved fact was sent to the verifier


@pytest.mark.parametrize("answer", [verdict(fact_ids=["made.up"]), verdict(fact_ids=[]), {"results": []}])
def test_verdict_without_a_retrieved_fact_is_not_used(config, answer):
    report = GeminiAuditor(config, client=FakeClient(evaluation(config, [CLAIM]), answer)).analyze("x")
    assert report.claims[0].verdict == "not_found"
    assert report.result.score == 100


def test_incomplete_evaluation_is_retried_once(config):
    incomplete = evaluation(config, items=[])
    client = FakeClient(incomplete, evaluation(config))
    assert GeminiAuditor(config, client=client).analyze("x").result.score == 100
    assert "missing item 'greeting'" in client.prompts[1][-1]
    with pytest.raises(EvaluationError):
        GeminiAuditor(config, client=FakeClient(incomplete, incomplete)).analyze("x")


def test_prompt_hides_points_and_claims_conditions(config):
    prompt = build_evaluation_prompt(config)
    assert '"points"' not in prompt and "false_information" not in prompt
    assert "referral" in prompt and "مدينة النموذج" in prompt


CALL = "الموظف: أهلا، معك نورة. دورة تحليل البيانات سعرها {price} ريال مع المدربة {name}.\nالعميل: وجدتها بسعر 700 ريال"


@pytest.mark.parametrize("price, name, verdicts", [
    ("1,500", "الدكتورة سارة", ["supported", "supported"]),
    ("٩٠٠", "الدكتورة سارة", ["contradicted", "supported"]),
    ("2000", "الدكتورة منى", ["supported", "contradicted"]),
])
def test_offline_claims(config, price, name, verdicts):
    report = analyze_offline(config, CALL.format(price=price, name=name))
    assert [c.verdict for c in report.claims] == verdicts
    assert report.result.auto_fail is ("contradicted" in verdicts)


def test_offline_ignores_instalments_and_the_client(config):
    call = "الموظف: دورة تحليل البيانات بالتقسيط، القسط 500 ريال\nالعميل: أهلا، ما هدفك؟"
    report = analyze_offline(config, call)
    assert report.claims == []
    status = {line.name: line.status for line in report.result.lines}
    assert status["الترحيب"] == "fail"  # only the client said hello
    assert status["معالجة الاعتراض"] == "not_evaluated"
