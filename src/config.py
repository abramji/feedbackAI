"""Environment-backed configuration for the local issue agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Validated credentials, models, and polling settings."""

    github_token: str
    github_assignee: str
    anthropic_api_key: str
    eval_model: str
    plan_model: str
    execution_model: str
    judge_model: str
    poll_interval_minutes: int
    judge_max_loops: int
    git_commit_name: str
    git_commit_email: str
    anthropic_max_tokens: int = 8192
    anthropic_timeout_seconds: int = 180
    plan_max_tokens: int = 16384
    execution_max_tokens: int = 32768
    junior_dev_model: str | None = None
    langsmith_tracing: bool = False
    langsmith_api_key: str | None = field(default=None, repr=False)
    langsmith_project: str = "feedback-agent"
    langsmith_endpoint: str | None = None

    def __post_init__(self) -> None:
        if self.langsmith_tracing and not (
            self.langsmith_api_key and self.langsmith_api_key.strip()
        ):
            raise ValueError(
                "LANGSMITH_API_KEY is required when LANGSMITH_TRACING is true."
            )

    @classmethod
    def from_environment(cls) -> Settings:
        """Load the project .env file and reject missing or invalid settings."""
        load_dotenv()
        required = (
            "GITHUB_TOKEN",
            "GITHUB_ASSIGNEE",
            "ANTHROPIC_API_KEY",
            "EVAL_MODEL",
            "PLAN_MODEL",
            "EXECUTION_MODEL",
            "JUDGE_MODEL",
        )
        missing = [name for name in required if not os.getenv(name, "").strip()]
        if missing:
            raise ValueError(
                "Missing required environment variable(s): "
                + ", ".join(missing)
                + ". Set them in .env."
            )

        poll_interval = _positive_integer("POLL_INTERVAL_MINUTES", 60)
        judge_max_loops = _positive_integer("JUDGE_MAX_LOOPS", 3)
        anthropic_max_tokens = _positive_integer("ANTHROPIC_MAX_TOKENS", 8192)
        anthropic_timeout_seconds = _positive_integer(
            "ANTHROPIC_TIMEOUT_SECONDS", 180
        )
        plan_max_tokens = _positive_integer("PLAN_MAX_TOKENS", 16384)
        execution_max_tokens = _positive_integer("EXECUTION_MAX_TOKENS", 32768)
        langsmith_tracing = _boolean("LANGSMITH_TRACING", False)
        langsmith_api_key = os.getenv("LANGSMITH_API_KEY", "").strip() or None
        return cls(
            github_token=os.environ["GITHUB_TOKEN"].strip(),
            github_assignee=os.environ["GITHUB_ASSIGNEE"].strip(),
            anthropic_api_key=os.environ["ANTHROPIC_API_KEY"].strip(),
            eval_model=os.environ["EVAL_MODEL"].strip(),
            plan_model=os.environ["PLAN_MODEL"].strip(),
            execution_model=os.environ["EXECUTION_MODEL"].strip(),
            judge_model=os.environ["JUDGE_MODEL"].strip(),
            junior_dev_model=os.getenv("JUNIOR_DEV_MODEL", "").strip()
            or os.environ["EXECUTION_MODEL"].strip(),
            poll_interval_minutes=poll_interval,
            judge_max_loops=judge_max_loops,
            git_commit_name=os.getenv("GIT_COMMIT_NAME", "").strip()
            or "Local Feedback Agent",
            git_commit_email=os.getenv("GIT_COMMIT_EMAIL", "").strip()
            or "feedback-agent@users.noreply.github.com",
            anthropic_max_tokens=anthropic_max_tokens,
            anthropic_timeout_seconds=anthropic_timeout_seconds,
            plan_max_tokens=plan_max_tokens,
            execution_max_tokens=execution_max_tokens,
            langsmith_tracing=langsmith_tracing,
            langsmith_api_key=langsmith_api_key,
            langsmith_project=os.getenv("LANGSMITH_PROJECT", "").strip()
            or "feedback-agent",
            langsmith_endpoint=os.getenv("LANGSMITH_ENDPOINT", "").strip() or None,
        )


def _positive_integer(name: str, default: int) -> int:
    """Read a positive integer environment variable or report its invalid value."""
    raw_value = os.getenv(name, str(default)).strip()
    try:
        value = int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer, got {raw_value!r}.") from error
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}.")
    return value


def _boolean(name: str, default: bool) -> bool:
    """Read a strict true/false environment value."""
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default
    normalized = raw_value.strip()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"{name} must be 'true' or 'false'.")
