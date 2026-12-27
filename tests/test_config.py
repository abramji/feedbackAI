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
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)

    settings = Settings.from_environment()

    assert settings.anthropic_max_tokens == 8192
    assert settings.anthropic_timeout_seconds == 180
    assert settings.plan_max_tokens == 16384
    assert settings.execution_max_tokens == 32768
    assert settings.junior_dev_model == "execution"
    assert settings.langsmith_tracing is False
    assert settings.langsmith_api_key is None
    assert settings.langsmith_project == "feedback-agent"
    assert settings.langsmith_endpoint is None

    monkeypatch.setenv("EXECUTION_MAX_TOKENS", "24576")
    monkeypatch.setenv("JUNIOR_DEV_MODEL", "junior")
    overridden = Settings.from_environment()
    assert overridden.execution_max_tokens == 24576
    assert overridden.junior_dev_model == "junior"


@pytest.mark.parametrize("value", ["", "false"])
def test_langsmith_tracing_is_disabled_without_a_key(monkeypatch, value):
    monkeypatch.setattr("src.config.load_dotenv", lambda: None)
    for name, env_value in {
        "GITHUB_TOKEN": "token",
        "GITHUB_ASSIGNEE": "assignee",
        "ANTHROPIC_API_KEY": "key",
        "EVAL_MODEL": "eval",
        "PLAN_MODEL": "plan",
        "EXECUTION_MODEL": "execution",
        "JUDGE_MODEL": "judge",
    }.items():
        monkeypatch.setenv(name, env_value)
    monkeypatch.setenv("LANGSMITH_TRACING", value)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)

    assert Settings.from_environment().langsmith_tracing is False


def test_langsmith_configuration_requires_key_only_when_enabled(monkeypatch):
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
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "LANGSMITH_SENTINEL")
    monkeypatch.setenv("LANGSMITH_PROJECT", "custom-project")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://smith.example.invalid")

    settings = Settings.from_environment()

    assert settings.langsmith_tracing is True
    assert settings.langsmith_api_key == "LANGSMITH_SENTINEL"
    assert settings.langsmith_project == "custom-project"
    assert settings.langsmith_endpoint == "https://smith.example.invalid"
    assert "LANGSMITH_SENTINEL" not in repr(settings)

    monkeypatch.delenv("LANGSMITH_API_KEY")
    with pytest.raises(ValueError, match="LANGSMITH_API_KEY") as error:
        Settings.from_environment()
    assert "LANGSMITH_SENTINEL" not in str(error.value)


def test_direct_settings_construction_requires_langsmith_key_when_enabled():
    with pytest.raises(ValueError, match="LANGSMITH_API_KEY"):
        Settings(
            github_token="token",
            github_assignee="assignee",
            anthropic_api_key="key",
            eval_model="eval",
            plan_model="plan",
            execution_model="execution",
            judge_model="judge",
            poll_interval_minutes=60,
            judge_max_loops=2,
            git_commit_name="Agent",
            git_commit_email="agent@example.invalid",
            langsmith_tracing=True,
        )


@pytest.mark.parametrize("value", ["yes", "1", "true-ish", "enabled", "TRUE", "False"])
def test_langsmith_tracing_rejects_unsupported_values(monkeypatch, value):
    monkeypatch.setattr("src.config.load_dotenv", lambda: None)
    for name, env_value in {
        "GITHUB_TOKEN": "token",
        "GITHUB_ASSIGNEE": "assignee",
        "ANTHROPIC_API_KEY": "key",
        "EVAL_MODEL": "eval",
        "PLAN_MODEL": "plan",
        "EXECUTION_MODEL": "execution",
        "JUDGE_MODEL": "judge",
    }.items():
        monkeypatch.setenv(name, env_value)
    monkeypatch.setenv("LANGSMITH_TRACING", value)

    with pytest.raises(ValueError, match="LANGSMITH_TRACING"):
        Settings.from_environment()


def test_positive_integer_uses_default_when_unset(monkeypatch):
    monkeypatch.delenv("AGENT_TEST_INTEGER", raising=False)

    assert _positive_integer("AGENT_TEST_INTEGER", 12) == 12


@pytest.mark.parametrize("value", ["0", "-1", "not-a-number"])
def test_positive_integer_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("AGENT_TEST_INTEGER", value)

    with pytest.raises(ValueError, match="AGENT_TEST_INTEGER"):
        _positive_integer("AGENT_TEST_INTEGER", 12)
