"""Tests for safe, opt-in LangSmith tracing."""

from contextlib import contextmanager

import pytest

import src.observability as observability
from src.config import Settings


def _settings(**overrides):
    values = {
        "github_token": "GITHUB_SENTINEL",
        "github_assignee": "assignee",
        "anthropic_api_key": "ANTHROPIC_SENTINEL",
        "eval_model": "eval",
        "plan_model": "plan",
        "execution_model": "execution",
        "judge_model": "judge",
        "poll_interval_minutes": 60,
        "judge_max_loops": 2,
        "git_commit_name": "Agent",
        "git_commit_email": "agent@example.invalid",
        "langsmith_tracing": True,
        "langsmith_api_key": "LANGSMITH_SENTINEL",
    }
    values.update(overrides)
    return Settings(**values)


class _FakeRun:
    def __init__(self, record):
        self.record = record

    def add_metadata(self, metadata):
        self.record["metadata"].update(metadata)

    def add_outputs(self, outputs):
        self.record["outputs"].update(outputs)


class _FakeTrace:
    def __init__(self, record):
        self.record = record
        self.run = _FakeRun(record)

    def __enter__(self):
        return self.run

    def __exit__(self, exc_type, exc_value, _traceback):
        if exc_type is not None:
            self.record["error_type"] = exc_type.__name__
            self.record["error"] = str(exc_value)
        return False


def _install_fake_trace(monkeypatch, *, enabled=True):
    records = []

    def create_trace(**kwargs):
        record = {
            **kwargs,
            "metadata": dict(kwargs.get("metadata") or {}),
            "outputs": {},
        }
        records.append(record)
        return _FakeTrace(record)

    monkeypatch.setattr(observability, "trace", create_trace)
    monkeypatch.setattr(observability, "tracing_is_enabled", lambda: enabled)
    return records


def test_disabled_issue_trace_overrides_ambient_tracing(monkeypatch):
    context_options = []
    client_created = []

    @contextmanager
    def fake_context(**kwargs):
        context_options.append(kwargs)
        yield

    def unexpected_client(**_kwargs):
        client_created.append(True)
        raise AssertionError("disabled tracing must not create a client")

    monkeypatch.setattr(observability, "tracing_context", fake_context)
    monkeypatch.setattr(observability, "Client", unexpected_client)

    with observability.issue_trace(
        _settings(langsmith_tracing=False), "owner/repo", 13
    ):
        pass

    assert context_options == [{"enabled": False}]
    assert client_created == []


def test_issue_trace_uses_project_and_redacts_configured_credentials(monkeypatch):
    records = _install_fake_trace(monkeypatch)
    client_options = {}
    context_options = []

    class FakeClient:
        def __init__(self, **kwargs):
            client_options.update(kwargs)

        def flush(self):
            pass

    @contextmanager
    def fake_context(**kwargs):
        context_options.append(kwargs)
        yield

    monkeypatch.setattr(observability, "Client", FakeClient)
    monkeypatch.setattr(observability, "tracing_context", fake_context)

    with observability.issue_trace(_settings(), "owner/repo", 13):
        pass

    assert records[0]["name"] == "issue"
    assert records[0]["inputs"] == {
        "repository": "owner/repo",
        "issue_number": 13,
    }
    assert context_options[0]["project_name"] == "feedback-agent"
    assert client_options["api_key"] == "LANGSMITH_SENTINEL"
    redacted = client_options["anonymizer"](
        {
            "prompt": "ANTHROPIC_SENTINEL",
            "nested": {"token": "GITHUB_SENTINEL"},
            "url": "https://user:pass@host/path?api_key=LANGSMITH_SENTINEL",
        }
    )
    serialized = repr(redacted)
    for secret in ("ANTHROPIC_SENTINEL", "GITHUB_SENTINEL", "LANGSMITH_SENTINEL"):
        assert secret not in serialized
    assert "payload" not in repr(records[0]["inputs"])


def test_issue_trace_setup_and_flush_failures_do_not_change_workflow(
    monkeypatch, caplog
):
    @contextmanager
    def fake_context(**_kwargs):
        yield

    monkeypatch.setattr(observability, "tracing_context", fake_context)

    class BrokenClient:
        def __init__(self, **_kwargs):
            raise RuntimeError("LANGSMITH_SETUP_SENTINEL")

    monkeypatch.setattr(observability, "Client", BrokenClient)
    with observability.issue_trace(_settings(), "owner/repo", 13):
        pass
    assert "LANGSMITH_SETUP_SENTINEL" not in caplog.text

    class FlushFailureClient:
        def __init__(self, **_kwargs):
            pass

        def flush(self):
            raise RuntimeError("LANGSMITH_FLUSH_SENTINEL")

    monkeypatch.setattr(observability, "Client", FlushFailureClient)
    with observability.issue_trace(_settings(), "owner/repo", 13):
        pass
    assert "LANGSMITH_FLUSH_SENTINEL" not in caplog.text


def test_tracing_context_setup_failure_falls_back_to_untraced_work(
    monkeypatch, caplog
):
    class FakeClient:
        def __init__(self, **_kwargs):
            pass

        def flush(self):
            pass

    def fake_context(**kwargs):
        if kwargs.get("enabled"):
            raise RuntimeError("LANGSMITH_CONTEXT_SENTINEL")
        return __import__("contextlib").nullcontext()

    monkeypatch.setattr(observability, "Client", FakeClient)
    monkeypatch.setattr(observability, "tracing_context", fake_context)
    ran = []

    with observability.issue_trace(_settings(), "owner/repo", 13):
        ran.append(True)

    assert ran == [True]
    assert "LANGSMITH_CONTEXT_SENTINEL" not in caplog.text


def test_issue_trace_preserves_workflow_error_when_flush_fails(monkeypatch, caplog):
    records = _install_fake_trace(monkeypatch)
    original_error = ValueError("workflow failure")

    @contextmanager
    def fake_context(**_kwargs):
        yield

    class FlushFailureClient:
        def __init__(self, **_kwargs):
            pass

        def flush(self):
            raise RuntimeError("LANGSMITH_FLUSH_SENTINEL")

    monkeypatch.setattr(observability, "tracing_context", fake_context)
    monkeypatch.setattr(observability, "Client", FlushFailureClient)

    with pytest.raises(ValueError) as raised:
        with observability.issue_trace(_settings(), "owner/repo", 13):
            raise original_error

    assert raised.value is original_error
    assert records[0]["error_type"] == "_SanitizedTraceError"
    assert "workflow failure" not in records[0]["error"]
    assert "LANGSMITH_FLUSH_SENTINEL" not in caplog.text


def test_span_setup_failure_does_not_change_operation(monkeypatch, caplog):
    monkeypatch.setattr(observability, "tracing_is_enabled", lambda: True)

    def fail_trace(**_kwargs):
        raise RuntimeError("LANGSMITH_SPAN_SENTINEL")

    monkeypatch.setattr(observability, "trace", fail_trace)
    ran = []

    with observability.subagent_span("judge", step="judge-cycle-1", model="judge"):
        ran.append(True)

    assert ran == [True]
    assert "LANGSMITH_SPAN_SENTINEL" not in caplog.text


def test_subagent_records_tools_usage_and_only_error_type(monkeypatch):
    records = _install_fake_trace(monkeypatch)
    original_error = RuntimeError("GITHUB_SENTINEL should not be traced")

    with observability.subagent_span(
        "junior-dev",
        step="implementation-task-2-of-4-call-1",
        model="junior-model",
        repository="owner/repo",
        issue_number=13,
        skills=["focused-implementation"],
        attempt=1,
        task_index=2,
        task_total=4,
        call=1,
    ):
        observability.record_subagent_usage(
            "junior-model",
            {"input_tokens": 7, "output_tokens": 5, "total_tokens": 12},
        )
        with pytest.raises(RuntimeError) as raised:
            with observability.trace_tool(
                "git", {"subcommand": "push", "token": "GITHUB_SENTINEL"}
            ):
                raise original_error
        assert raised.value is original_error

    subagent, tool = records
    assert subagent["metadata"]["step"] == "implementation-task-2-of-4-call-1"
    assert subagent["metadata"]["model"] == "junior-model"
    assert subagent["metadata"]["skills"] == ["focused-implementation"]
    assert subagent["metadata"]["tools_used"] == ["git"]
    assert subagent["metadata"]["subagent_token_usage"] == {
        "calls": 1,
        "calls_with_usage": 1,
        "calls_without_usage": 0,
        "input_tokens": 7,
        "output_tokens": 5,
        "total_tokens": 12,
        "available": True,
    }
    assert tool["inputs"] == {"subcommand": "push", "token": "[REDACTED]"}
    assert tool["outputs"] == {
        "outcome": "error",
        "error_type": "RuntimeError",
    }
    assert tool["error_type"] == "_SanitizedTraceError"
    assert "GITHUB_SENTINEL" not in tool["error"]


def test_missing_model_usage_is_unavailable_not_zero(monkeypatch):
    records = _install_fake_trace(monkeypatch)

    with observability.subagent_span(
        "judge", step="judge-cycle-1", model="judge-model"
    ):
        observability.record_subagent_usage("judge-model", None)

    assert records[0]["metadata"]["subagent_token_usage"] == {
        "calls": 1,
        "calls_with_usage": 0,
        "calls_without_usage": 1,
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
        "available": False,
    }


def test_subagent_without_configured_skills_or_tools_keeps_empty_lists(monkeypatch):
    records = _install_fake_trace(monkeypatch)

    with observability.subagent_span("custom", step="step-1", model="model"):
        pass

    assert records[0]["metadata"]["skills"] == []
    assert records[0]["metadata"]["tools_used"] == []


def test_nonzero_tool_outcome_marks_trace_failed_without_raising(monkeypatch):
    records = _install_fake_trace(monkeypatch)

    with observability.trace_tool("regression_tests", {"command": "pytest"}) as tool:
        tool.set_outcome("failed", exit_code=1)

    assert records[0]["outputs"] == {"outcome": "failed", "exit_code": 1}
    assert records[0]["error_type"] == "_SanitizedTraceError"
    assert records[0]["error"] == "_ToolStatusFailure"


def test_redaction_handles_nested_credentials_and_urls():
    redacted = observability.redact_payload(
        {
            "messages": [
                {"content": "key=SECRET_VALUE"},
                {"Authorization": "Bearer HEADER_SECRET"},
                {"url": "https://user:pass@example.invalid/?token=URL_SECRET"},
            ],
            "api_key": "API_SECRET",
        },
        ["SECRET_VALUE", "HEADER_SECRET", "URL_SECRET", "API_SECRET"],
    )

    serialized = repr(redacted)
    for secret in ("SECRET_VALUE", "HEADER_SECRET", "URL_SECRET", "API_SECRET"):
        assert secret not in serialized


def test_disabled_span_helpers_preserve_exceptions(monkeypatch):
    monkeypatch.setattr(observability, "tracing_is_enabled", lambda: False)
    with pytest.raises(ValueError, match="operation failed"):
        with observability.subagent_span("judge", step="judge-cycle-1", model="m"):
            with observability.trace_tool("git"):
                raise ValueError("operation failed")
