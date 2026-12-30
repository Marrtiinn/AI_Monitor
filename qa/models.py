"""Data passed between the LLM, the scorer and the UI.

The LLM fills CallEvaluation and Verifications. Neither has a score or points field.
"""
from typing import Literal

from pydantic import BaseModel, Field

from qa.config import CallType


class ItemResult(BaseModel):
    item_id: str = Field(description="id copied from the scorecard")
    verdict: Literal["pass", "fail", "not_applicable"]
    evidence: str = Field(description="Arabic: the quote or reason behind the verdict")


class AutoFailResult(BaseModel):
    condition_id: str
    triggered: bool
    evidence: str


class BonusResult(BaseModel):
    bonus_id: str
    achieved: bool
    initiated_by: Literal["employee", "client", "none"]
    evidence: str


class Claim(BaseModel):
    type: Literal["price", "instructor", "content", "schedule", "payment", "other"]
    course: str = Field(description="Course the claim is about, or empty")
    statement: str = Field(description="The claim as one self-contained Arabic sentence")
    quote: str = Field(description="The agent's words")


class CallEvaluation(BaseModel):
    transcription: str
    call_type: CallType
    items: list[ItemResult]
    auto_fail: list[AutoFailResult]
    bonus: list[BonusResult]
    claims: list[Claim]
    strengths: list[str]
    main_errors: list[str]
    improvement_plan: list[str]
    client_type: str = Field(description="ساخن / متوسط / بارد")
    buying_signals: list[str]
    missed_opportunities: list[str]
    closing_probability: str = Field(description="Estimated chance of a sale, e.g. '60%'")


class Verification(BaseModel):
    claim_index: int
    verdict: Literal["supported", "contradicted", "not_found"]
    fact_ids: list[str] = Field(description="ids of the facts the verdict rests on")
    explanation: str = Field(description="One Arabic sentence")


class Verifications(BaseModel):
    results: list[Verification]


class CheckedClaim(BaseModel):
    claim: Claim
    verdict: Literal["supported", "contradicted", "not_found"]
    facts: list[str]
    explanation: str


class ScoreLine(BaseModel):
    section: str
    name: str
    status: Literal["pass", "fail", "not_applicable", "not_evaluated", "auto_fail", "bonus"]
    points: float
    evidence: str = ""


class ScoreResult(BaseModel):
    score: float
    passed: bool
    auto_fail: bool
    lines: list[ScoreLine]


class Report(BaseModel):
    source: Literal["gemini", "offline", "demo"]
    evaluation: CallEvaluation
    claims: list[CheckedClaim]
    result: ScoreResult
