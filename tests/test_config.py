import shutil

import pytest

from qa.config import CONFIG_DIR, NAMES, ConfigError, load_config
from qa.demo import load_demo_reports


@pytest.fixture
def folder(tmp_path, monkeypatch):
    for name in NAMES:
        monkeypatch.delenv(f"{name.upper()}_YAML", raising=False)
        shutil.copy(CONFIG_DIR / f"{name}.example.yaml", tmp_path)
    return tmp_path


def test_examples_are_used_when_nothing_is_configured(folder):
    assert load_config(folder).is_example


def test_partial_config_is_an_error(folder):
    shutil.copy(folder / "scorecard.example.yaml", folder / "scorecard.yaml")
    with pytest.raises(ConfigError, match="courses.yaml, company.yaml"):
        load_config(folder)


def test_files_and_environment_can_be_combined(folder, monkeypatch):
    shutil.copy(folder / "scorecard.example.yaml", folder / "scorecard.yaml")
    shutil.copy(folder / "courses.example.yaml", folder / "courses.yaml")
    monkeypatch.setenv("COMPANY_YAML", "name: Acme")
    config = load_config(folder)
    assert not config.is_example and config.company.name == "Acme"


def test_typo_in_a_file_is_reported(folder, monkeypatch):
    for name in NAMES:
        shutil.copy(folder / f"{name}.example.yaml", folder / f"{name}.yaml")
    (folder / "company.yaml").write_text("nmae: x")
    with pytest.raises(ConfigError, match="company.yaml"):
        load_config(folder)


def test_demo_scores():
    assert [(r.result.score, r.result.auto_fail) for _, r in load_demo_reports()] == [(95, False), (0, True)]
