"""Focused tests for environment-value validation."""

import pytest

from src.config import Settings, _positive_integer


def test_anthropic_request_defaults(monkeypatch):
    monkeypatch.setattr("src.config.load_dotenv", lambda: None)
    for name, value in {
        "GITHUB_TOKEN": "token",
        "GITHUB_ASSIGNEE": "assignee",
        "ANTHROPIC_API_KEY": "key",
        "EVAL_MODEL": "eval",
        "PLAN_MODEL": "plan",
        "EXECUTION_MODEL": "execution",
        "JUDGE_MODEL": "judge",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("ANTHROPIC_MAX_TOKENS", raising=False)
    monkeypatch.delenv("ANTHROPIC_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("PLAN_MAX_TOKENS", raising=False)
    monkeypatch.delenv("EXECUTION_MAX_TOKENS", raising=False)
    monkeypatch.delenv("JUNIOR_DEV_MODEL", raising=False)

    settings = Settings.from_environment()

    assert settings.anthropic_max_tokens == 8192
    assert settings.anthropic_timeout_seconds == 180
    assert settings.plan_max_tokens == 16384
    assert settings.execution_max_tokens == 32768
    assert settings.junior_dev_model == "execution"

    monkeypatch.setenv("EXECUTION_MAX_TOKENS", "24576")
    monkeypatch.setenv("JUNIOR_DEV_MODEL", "junior")
    overridden = Settings.from_environment()
    assert overridden.execution_max_tokens == 24576
    assert overridden.junior_dev_model == "junior"


def test_positive_integer_uses_default_when_unset(monkeypatch):
    monkeypatch.delenv("AGENT_TEST_INTEGER", raising=False)

    assert _positive_integer("AGENT_TEST_INTEGER", 12) == 12


@pytest.mark.parametrize("value", ["0", "-1", "not-a-number"])
def test_positive_integer_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("AGENT_TEST_INTEGER", value)

    with pytest.raises(ValueError, match="AGENT_TEST_INTEGER"):
        _positive_integer("AGENT_TEST_INTEGER", 12)
