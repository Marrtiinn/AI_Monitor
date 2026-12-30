"""Keyword-based analysis for use without an API key.

It matches the keywords in scorecard.yaml against the agent's lines. It does not
understand negation or context. Items without keywords are reported as not evaluated.
"""
import re

from qa.config import Config, Course
from qa.models import AutoFailResult, CallEvaluation, CheckedClaim, Claim, ItemResult, Report
from qa.retrieval import Retriever, build_facts
from qa.scoring import calculate_score
from qa.text import agent_lines, contains, normalize, tokens

_PRICE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:ريال|ر\.س|sar)")
_TITLES = {"دكتور", "دكتوره", "مهندس", "مهندسه", "استاذ", "استاذه", "مدرب", "مدربه", "محاضر", "د", "م", "ا"}


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[؟?!\n،؛]|\.(?!\d)", text) if s.strip()]


def _mentioned_course(transcript: str, courses: list[Course]) -> Course | None:
    found = [c for c in courses if any(contains(transcript, n) for n in [c.name, *c.aliases])]
    return found[0] if len(found) == 1 else None


def check_claims(config: Config, transcript: str) -> list[CheckedClaim]:
    """Checks prices and instructor names only, when exactly one known course is mentioned."""
    course = _mentioned_course(transcript, config.courses)
    if course is None:
        return []
    retriever = Retriever(build_facts(config))
    checked = []

    def add(kind: str, sentence: str, ok: bool, query: str) -> None:
        own = [f for f in retriever.search([f"{query} {course.name}"], top_k=20)[0]
               if f.id.endswith(f".{kind}") and course.name in f.title]
        checked.append(CheckedClaim(
            claim=Claim(type=kind, course=course.name, statement=sentence, quote=sentence),
            verdict="supported" if ok else "contradicted",
            facts=[f"{f.title}: {f.text}" for f in own],
            explanation="مطابق لملف الدورات." if ok else "لا يطابق ملف الدورات: " + " ".join(f.text for f in own),
        ))

    prices = {course.price.original, course.price.discounted}
    prices |= {float(n) for n in _PRICE.findall(normalize(course.price.notes))}
    name = set(tokens(course.instructor.name)) - _TITLES
    for sentence in _sentences(agent_lines(transcript)):
        text = normalize(sentence)
        # Instalment amounts are not the course price.
        if not re.search(r"قسط|اقساط|تقسيط|دفعه|دفعات", text):
            for amount in _PRICE.findall(text):
                add("price", sentence, float(amount) in prices, "السعر")
        # A name must follow the word "instructor" for this to be a claim about identity.
        match = re.search(r"(?:مدربنا|مدربه|المدرب|المحاضر)\s+(.*)", text)
        if match and set(tokens(match[1])) & (_TITLES | name):
            add("instructor", sentence, bool(set(tokens(match[1])) & name), "المدرب")
    return checked


def analyze_offline(config: Config, transcript: str) -> Report:
    transcript = transcript.strip()
    agent = agent_lines(transcript)
    intro = config.company.intro_facts

    items = []
    for item in config.scorecard.items:
        if item.company_intro and intro:
            missing = [f.label for f in intro if not any(contains(agent, k) for k in f.keywords)]
            evidence = f"لم يُذكر: {'، '.join(missing)}" if missing else "ذُكرت كل عناصر التعريف."
        elif item.keywords:
            missing = [group for group in item.keywords if not any(contains(agent, k) for k in group)]
            evidence = "لم ترد كلمات دالة على هذا البند." if missing else "وردت كلمات دالة على هذا البند."
        else:
            continue
        items.append(ItemResult(item_id=item.id, verdict="fail" if missing else "pass", evidence=evidence))

    auto_fail = []
    for condition in config.scorecard.auto_fail:
        if condition.source == "model" and condition.keywords:
            hits = [k for k in condition.keywords if contains(agent, k)]
            auto_fail.append(AutoFailResult(condition_id=condition.id, triggered=bool(hits), evidence="، ".join(hits)))

    follow_up = any(contains(agent, k) for k in ["لمتابعة", "أتابع معك", "عرض السعر الذي أرسلته", "تواصلنا سابقا"])
    call_type = "Follow-up" if follow_up else "Fresh Lead"
    claims = check_claims(config, transcript)
    result = calculate_score(config.scorecard, call_type, items, auto_fail, claims=claims, allow_missing=True)

    names = {i.id: i.name for i in config.scorecard.items}
    evaluation = CallEvaluation(
        transcription=transcript,
        call_type=call_type,
        items=items,
        auto_fail=auto_fail,
        bonus=[],
        claims=[c.claim for c in claims],
        strengths=[names[i.item_id] for i in items if i.verdict == "pass"],
        main_errors=[line.name for line in result.lines if line.status in ("fail", "auto_fail")],
        improvement_plan=[],
        client_type="غير متاح",
        buying_signals=[],
        missed_opportunities=[],
        closing_probability="غير متاح",
    )
    return Report(source="offline", evaluation=evaluation, claims=claims, result=result)
