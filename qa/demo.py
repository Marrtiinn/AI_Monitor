"""Fictional demo calls. Always scored with the example config."""
from pathlib import Path

import yaml

from qa.config import CONFIG_DIR, load_example_config
from qa.models import CallEvaluation, CheckedClaim, Report
from qa.scoring import calculate_score


def load_demo_reports(directory: Path = CONFIG_DIR) -> list[tuple[str, Report]]:
    scorecard = load_example_config(directory).scorecard
    reports = []
    for call in yaml.safe_load((directory / "demo_calls.example.yaml").read_text("utf-8")):
        evaluation = CallEvaluation.model_validate(call["evaluation"])
        claims = [CheckedClaim(claim=c, **v) for c, v in zip(evaluation.claims, call["verdicts"], strict=True)]
        result = calculate_score(
            scorecard, evaluation.call_type, evaluation.items, evaluation.auto_fail, evaluation.bonus, claims
        )
        reports.append((call["name"], Report(source="demo", evaluation=evaluation, claims=claims, result=result)))
    return reports
