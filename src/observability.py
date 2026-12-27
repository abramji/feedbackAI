"""Opt-in LangSmith tracing with credential redaction and safe failure handling."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator

from langsmith import Client, trace
from langsmith.run_helpers import tracing_context
from langsmith.utils import tracing_is_enabled

from src.config import Settings

logger = logging.getLogger(__name__)

_ACTIVE_REDACTOR: ContextVar[Any] = ContextVar("active_trace_redactor", default=None)
_ACTIVE_SUBAGENT: ContextVar[_SubagentState | None] = ContextVar(
    "active_trace_subagent", default=None
)
_SENSITIVE_FIELD_NAMES = {
    "access_token",
    "api_key",
    "authorization",
    "client_secret",
    "credential",
    "credentials",
    "password",
    "private_key",
    "proxy-authorization",
    "secret",
    "token",
    "x-api-key",
}
_AUTH_HEADER = re.compile(
    r"(?i)((?:authorization|proxy-authorization|x-api-key)\s*[:=]\s*)"
    r"(?:bearer\s+|basic\s+)?[^\s,;]+"
)
_URL_USERINFO = re.compile(r"(?i)(https?://)[^/@\s]+@")
_CREDENTIAL_QUERY = re.compile(
    r"(?i)([?&](?:access[_-]?token|api[_-]?key|client[_-]?secret|"
    r"key|password|token)=)[^&\s#]+"
)


@dataclass
class _SubagentState:
    """Mutable bookkeeping for one active subagent run."""

    name: str
    run: Any
    tools_used: list[str] = field(default_factory=list)
    model_usage: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ToolOutcome:
    """Safe status details recorded when a tool span finishes."""

    outcome: str = "success"
    details: dict[str, Any] = field(default_factory=dict)

    def set_outcome(self, outcome: str, **details: Any) -> None:
        self.outcome = outcome
        self.details.update(details)


class _SanitizedTraceError(Exception):
    """Error passed to LangSmith instead of an operation's possibly sensitive text."""


class _ToolStatusFailure(Exception):
    """Mark a returned non-success tool result as failed in LangSmith."""


def redact_payload(
    payload: Any, secrets: tuple[str, ...] | list[str] = ()
) -> Any:
    """Recursively redact configured secrets and common credential-bearing strings."""
    secret_values = tuple(sorted({value for value in secrets if value}, key=len, reverse=True))

    def redact_string(value: str) -> str:
        redacted = value
        for secret in secret_values:
            redacted = redacted.replace(secret, "[REDACTED]")
        redacted = _AUTH_HEADER.sub(r"\1[REDACTED]", redacted)
        redacted = _URL_USERINFO.sub(r"\1[REDACTED]@", redacted)
        return _CREDENTIAL_QUERY.sub(r"\1[REDACTED]", redacted)

    def visit(value: Any) -> Any:
        if isinstance(value, Mapping):
            output: dict[str, Any] = {}
            for key, item in value.items():
                safe_key = redact_string(key) if isinstance(key, str) else "[key omitted]"
                if isinstance(key, str) and key.casefold().replace("-", "_") in {
                    name.replace("-", "_") for name in _SENSITIVE_FIELD_NAMES
                }:
                    output[safe_key] = "[REDACTED]"
                else:
                    output[safe_key] = visit(item)
            return output
        if isinstance(value, (list, tuple)):
            return [visit(item) for item in value]
        if isinstance(value, str):
            return redact_string(value)
        if value is None or isinstance(value, (bool, int, float)):
            return value
        return "[unsupported value omitted]"

    try:
        return visit(payload)
    except Exception:
        return {"trace_data": "payload omitted because redaction failed"}


def _redactor_for(settings: Settings):
    secrets = (
        settings.github_token,
        settings.anthropic_api_key,
        settings.langsmith_api_key or "",
    )

    def redact(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            result = redact_payload(payload, secrets)
            return result if isinstance(result, dict) else {"payload": result}
        except Exception:
            return {"trace_data": "payload omitted because redaction failed"}

    return redact


def _safe_payload(payload: Any) -> Any:
    redactor = _ACTIVE_REDACTOR.get()
    if redactor is None:
        return redact_payload(payload)
    try:
        return redactor(payload if isinstance(payload, dict) else {"payload": payload})
    except Exception:
        return {"trace_data": "payload omitted because redaction failed"}


def _finish_context(
    context: Any,
    exc_type: type[BaseException] | None = None,
    exc_value: BaseException | None = None,
    traceback: Any = None,
) -> None:
    try:
        context.__exit__(exc_type, exc_value, traceback)
    except Exception as error:
        logger.warning(
            "LangSmith tracing context cleanup failed (%s).",
            type(error).__name__,
        )


@contextmanager
def _safe_trace(
    name: str,
    run_type: str,
    *,
    inputs: dict[str, Any],
    metadata: dict[str, Any],
) -> Iterator[Any | None]:
    """Create a trace span without allowing tracing failures to change workflow results."""
    if not tracing_is_enabled():
        yield None
        return

    context = None
    try:
        context = trace(
            name=name,
            run_type=run_type,
            inputs=_safe_payload(inputs),
            metadata=_safe_payload(metadata),
        )
        run = context.__enter__()
    except Exception as error:
        if context is not None:
            try:
                sanitized_error = _SanitizedTraceError(type(error).__name__)
                context.__exit__(type(sanitized_error), sanitized_error, None)
            except Exception as cleanup_error:
                logger.warning(
                    "LangSmith span setup cleanup failed (%s).",
                    type(cleanup_error).__name__,
                )
        logger.warning(
            "LangSmith span setup failed (%s); continuing without this span.",
            type(error).__name__,
        )
        yield None
        return

    try:
        yield run
    except BaseException as operation_error:
        sanitized_error = _SanitizedTraceError(type(operation_error).__name__)
        try:
            context.__exit__(type(sanitized_error), sanitized_error, None)
        except Exception as trace_error:
            logger.warning(
                "LangSmith span finalization failed (%s).",
                type(trace_error).__name__,
            )
        raise
    else:
        try:
            context.__exit__(None, None, None)
        except Exception as error:
            logger.warning(
                "LangSmith span finalization failed (%s).",
                type(error).__name__,
            )


@contextmanager
def issue_trace(
    settings: Settings, repository: str, issue_number: int
) -> Iterator[None]:
    """Trace one issue when enabled, while isolating the workflow from tracing failures."""
    if not settings.langsmith_tracing:
        with tracing_context(enabled=False):
            yield
        return

    redactor = _redactor_for(settings)
    try:
        client = Client(
            api_key=settings.langsmith_api_key,
            api_url=settings.langsmith_endpoint,
            anonymizer=redactor,
        )
    except Exception as error:
        logger.warning(
            "LangSmith client setup failed (%s); tracing is disabled for this issue.",
            type(error).__name__,
        )
        with tracing_context(enabled=False):
            yield
        return

    redactor_token = _ACTIVE_REDACTOR.set(redactor)
    context = None
    try:
        try:
            context = tracing_context(
                enabled=True,
                client=client,
                project_name=settings.langsmith_project,
            )
            context.__enter__()
        except Exception as error:
            logger.warning(
                "LangSmith tracing context setup failed (%s); tracing is disabled "
                "for this issue.",
                type(error).__name__,
            )
            if context is not None:
                _finish_context(
                    context,
                    _SanitizedTraceError,
                    _SanitizedTraceError(type(error).__name__),
                )
            with tracing_context(enabled=False):
                yield
            return

        try:
            with _safe_trace(
                "issue",
                "chain",
                inputs={"repository": repository, "issue_number": issue_number},
                metadata={"repository": repository, "issue_number": issue_number},
            ):
                yield
        except BaseException as workflow_error:
            if context is not None:
                _finish_context(
                    context,
                    type(workflow_error),
                    workflow_error,
                    workflow_error.__traceback__,
                )
            raise
        else:
            if context is not None:
                _finish_context(context)
    finally:
        _ACTIVE_REDACTOR.reset(redactor_token)
        try:
            client.flush()
        except Exception as error:
            logger.warning(
                "LangSmith trace flush failed (%s).",
                type(error).__name__,
            )


@contextmanager
def subagent_span(
    name: str,
    *,
    step: str,
    model: str | None,
    repository: str | None = None,
    issue_number: int | None = None,
    skills: list[str] | None = None,
    attempt: int | None = None,
    task_index: int | None = None,
    task_total: int | None = None,
    call: int | None = None,
) -> Iterator[None]:
    """Record a subagent workflow span with safe role and progress metadata."""
    metadata: dict[str, Any] = {
        "subagent": name,
        "step": step,
        "model": model,
        "skills": list(skills or []),
        "tools_used": [],
    }
    for key, value in (
        ("repository", repository),
        ("issue_number", issue_number),
        ("attempt", attempt),
        ("task_index", task_index),
        ("task_total", task_total),
        ("call", call),
    ):
        if value is not None:
            metadata[key] = value

    with _safe_trace(name, "chain", inputs={}, metadata=metadata) as run:
        active = _SubagentState(name=name, run=run)
        token = _ACTIVE_SUBAGENT.set(active)
        try:
            yield
        finally:
            try:
                if run is not None:
                    usage = _aggregate_usage(active.model_usage)
                    run.add_metadata(
                        {
                            "tools_used": list(active.tools_used),
                            "subagent_token_usage": usage,
                        }
                    )
            except Exception as error:
                logger.warning(
                    "LangSmith subagent metadata update failed (%s).",
                    type(error).__name__,
                )
            finally:
                _ACTIVE_SUBAGENT.reset(token)


@contextmanager
def trace_tool(
    name: str, inputs: dict[str, Any] | None = None
) -> Iterator[ToolOutcome]:
    """Trace a tool using explicitly supplied safe inputs and status-only outputs."""
    active = _ACTIVE_SUBAGENT.get()
    if active is not None and name not in active.tools_used:
        active.tools_used.append(name)

    outcome = ToolOutcome()
    try:
        with _safe_trace(
            name,
            "tool",
            inputs=inputs or {},
            metadata={
                "tool": name,
                "subagent": active.name if active is not None else None,
            },
        ) as run:
            try:
                yield outcome
            except BaseException as error:
                outcome.set_outcome("error", error_type=type(error).__name__)
                raise
            finally:
                if run is not None:
                    try:
                        run.add_outputs(
                            {
                                "outcome": outcome.outcome,
                                **_safe_payload(outcome.details),
                            }
                        )
                    except Exception as error:
                        logger.warning(
                            "LangSmith tool metadata update failed (%s).",
                            type(error).__name__,
                        )
            if outcome.outcome != "success":
                raise _ToolStatusFailure(outcome.outcome)
    except _ToolStatusFailure:
        return


def record_subagent_usage(
    model: str, usage: Mapping[str, Any] | None
) -> None:
    """Attach per-call token usage as custom metadata, not LangSmith token fields."""
    active = _ACTIVE_SUBAGENT.get()
    if active is None:
        return

    input_tokens = _token_count(usage, "input_tokens", "prompt_tokens")
    output_tokens = _token_count(usage, "output_tokens", "completion_tokens")
    total_tokens = _token_count(usage, "total_tokens")
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    active.model_usage.append(
        {
            "model": model,
            "available": input_tokens is not None or output_tokens is not None,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        }
    )


def _token_count(
    usage: Mapping[str, Any] | None, *names: str
) -> int | None:
    if usage is None:
        return None
    for name in names:
        value = usage.get(name)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _aggregate_usage(calls: list[dict[str, Any]]) -> dict[str, Any]:
    available = [call for call in calls if call["available"]]
    all_calls_available = bool(calls) and len(available) == len(calls)
    complete = all(
        call["input_tokens"] is not None
        and call["output_tokens"] is not None
        and call["total_tokens"] is not None
        for call in calls
    )
    return {
        "calls": len(calls),
        "calls_with_usage": len(available),
        "calls_without_usage": len(calls) - len(available),
        "input_tokens": (
            sum(call["input_tokens"] for call in calls) if complete else None
        ),
        "output_tokens": (
            sum(call["output_tokens"] for call in calls) if complete else None
        ),
        "total_tokens": (
            sum(call["total_tokens"] for call in calls) if complete else None
        ),
        "available": all_calls_available and complete,
    }
