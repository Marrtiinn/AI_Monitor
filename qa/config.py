"""Loads and validates the scorecard, course and company files.

Each file is read from config/<name>.yaml, or from the environment variable
<NAME>_YAML (for hosts where gitignored files are not available). If none of the
three is present, the fictional config/<name>.example.yaml files are used. A partial
set is an error: scoring real calls against fictional facts would give wrong results.
"""
import os
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
NAMES = ("scorecard", "courses", "company")

CallType = Literal["Fresh Lead", "Follow-up"]


class ConfigError(Exception):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Item(_Strict):
    id: str
    section: str
    name: str
    points: float = Field(gt=0, description="Points deducted when the item fails")
    criteria: str
    call_types: list[CallType] = ["Fresh Lead", "Follow-up"]
    # True: the model may answer not_applicable (e.g. no objection was raised).
    optional: bool = False
    # True: the agent must mention every entry of company.intro_facts.
    company_intro: bool = False
    # Offline mode: every group needs at least one match in the agent's lines.
    keywords: list[list[str]] = []


class AutoFail(_Strict):
    id: str
    name: str
    criteria: str
    # "model": the LLM reports whether it happened.
    # "claims": it happened if a claim contradicts the course or company file.
    source: Literal["model", "claims"] = "model"
    keywords: list[str] = []


class Bonus(_Strict):
    id: str
    name: str
    points: float = Field(gt=0)
    criteria: str


class Scorecard(_Strict):
    base_score: float = 100
    max_score: float = 100
    pass_mark: float = 80
    items: list[Item] = Field(min_length=1)
    auto_fail: list[AutoFail] = []
    bonus: list[Bonus] = []

    @model_validator(mode="after")
    def _unique_ids(self):
        ids = [x.id for x in [*self.items, *self.auto_fail, *self.bonus]]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate ids: {', '.join(duplicates)}")
        return self


class Price(_Strict):
    original: float
    discounted: Optional[float] = None
    currency: str = "ريال"
    notes: str = ""


class Instructor(_Strict):
    name: str
    bio: str = ""


class Course(_Strict):
    name: str
    aliases: list[str] = []
    price: Price
    instructor: Instructor
    content: list[str]
    tools: list[str] = []
    duration: str = ""
    format: str = ""
    certificate: str = ""
    notes: list[str] = []


class Courses(_Strict):
    courses: list[Course] = Field(min_length=1)


class IntroFact(_Strict):
    label: str
    keywords: list[str] = Field(min_length=1)


class Company(_Strict):
    name: str
    intro_facts: list[IntroFact] = []
    payment_methods: list[str] = []
    facts: list[str] = []


class Config(BaseModel):
    scorecard: Scorecard
    courses: list[Course]
    company: Company
    is_example: bool


def _build(raw: dict[str, str], is_example: bool) -> Config:
    parsed = {}
    for name, model in zip(NAMES, (Scorecard, Courses, Company)):
        try:
            parsed[name] = model.model_validate(yaml.safe_load(raw[name]))
        except (yaml.YAMLError, ValidationError) as error:
            raise ConfigError(f"{name}.yaml: {error}") from error
    return Config(
        scorecard=parsed["scorecard"],
        courses=parsed["courses"].courses,
        company=parsed["company"],
        is_example=is_example,
    )


def load_example_config(directory: Path = CONFIG_DIR) -> Config:
    raw = {n: (directory / f"{n}.example.yaml").read_text("utf-8") for n in NAMES}
    return _build(raw, is_example=True)


def load_config(directory: Path = CONFIG_DIR) -> Config:
    raw = {}
    for name in NAMES:
        path = directory / f"{name}.yaml"
        if path.exists():
            raw[name] = path.read_text("utf-8")
        elif os.getenv(f"{name.upper()}_YAML"):
            raw[name] = os.environ[f"{name.upper()}_YAML"]
    if not raw:
        return load_example_config(directory)
    missing = [f"{n}.yaml" for n in NAMES if n not in raw]
    if missing:
        raise ConfigError(f"Missing config: {', '.join(missing)} (all three files are required)")
    return _build(raw, is_example=False)
