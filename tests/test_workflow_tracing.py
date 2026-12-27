"""Integration-level coverage for subagent tracing in the LangGraph workflow."""

import subprocess
from types import SimpleNamespace

import pytest

import src.observability as observability
import src.workflow as workflow
from src.config import Settings


def _settings(**overrides):
    values = {
        "github_token": "github-token",
        "github_assignee": "assignee",
        "anthropic_api_key": "anthropic-key",
        "eval_model": "eval-model",
        "plan_model": "plan-model",
        "execution_model": "execution-model",
        "junior_dev_model": "junior-model",
        "judge_model": "judge-model",
        "poll_interval_minutes": 60,
        "judge_max_loops": 1,
        "git_commit_name": "Agent",
        "git_commit_email": "agent@example.invalid",
    }
    values.update(overrides)
    return Settings(**values)


class _Run:
    def __init__(self, record):
        self.record = record

    def add_metadata(self, metadata):
        self.record["metadata"].update(metadata)

    def add_outputs(self, outputs):
        self.record["outputs"].update(outputs)


class _Trace:
    def __init__(self, record):
        self.record = record

    def __enter__(self):
        return _Run(self.record)

    def __exit__(self, exc_type, exc_value, _traceback):
        if exc_type is not None:
            self.record["error_type"] = exc_type.__name__
        return False


def _capture_traces(monkeypatch):
    records = []

    def fake_trace(**kwargs):
        record = {
            **kwargs,
            "metadata": dict(kwargs.get("metadata") or {}),
            "outputs": {},
        }
        records.append(record)
        return _Trace(record)

    monkeypatch.setattr(observability, "trace", fake_trace)
    monkeypatch.setattr(observability, "tracing_is_enabled", lambda: True)
    return records


def test_workflow_traces_actual_subagents_and_task_progress(monkeypatch, tmp_path):
    repository = tmp_path / "repository"
    repository.mkdir()
    (repository / "app.py").write_text("value = 0\n", encoding="utf-8")
    subprocess.run(["git", "init", str(repository)], check=True, capture_output=True)
    subprocess.run(
        ["git", "add", "app.py"], cwd=repository, check=True, capture_output=True
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "initial",
        ],
        cwd=repository,
        check=True,
        capture_output=True,
    )
    traces = _capture_traces(monkeypatch)
    git_commands = []
    monkeypatch.setattr(
        workflow,
        "_run_git",
        lambda arguments, *_args, **_kwargs: git_commands.append(arguments),
    )
    plan = (
        "## Requirements\n- AC-1: Set the value to one.\n"
        "## Implementation steps\nTotal tasks: 1\n"
        "1. Update app.py to set value to one. Covers: AC-1.\n"
        "## Tests\nRun a regression test for AC-1.\n"
        "<!-- PLAN COMPLETE -->"
    )
    patch = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1 +1 @@\n"
        "-value = 0\n"
        "+value = 1\n"
    )

    def fake_invoke(model, *_args, **_kwargs):
        if model == "eval-model":
            return '{"action":"implement","reason":"A change is needed."}'
        if model == "plan-model":
            return plan
        if model == "junior-model":
            return patch
        if model == "judge-model":
            return (
                '{"approved":false,"requirement_checks":[{"id":"AC-1",'
                '"status":"unmet","evidence":"The test does not verify the value."}],'
                '"findings":[{"id":"F-1","requirement_id":"AC-1",'
                '"description":"Review again.",'
                '"required_change":"Add a regression assertion."}],'
                '"summary":"Updated the value."}'
            )
        raise AssertionError(f"Unexpected model: {model}")

    monkeypatch.setattr(workflow, "_invoke", fake_invoke)
    monkeypatch.setattr(
        workflow, "_run_regression_tests", lambda _path: "Regression tests passed"
    )

    result = workflow.build_workflow(_settings()).invoke(
        {
            "issue": {
                "repository": {"full_name": "owner/repo"},
                "number": 13,
                "title": "Update the value",
                "body": "Set app.py value to one.",
            },
            "repo_path": str(repository),
        }
    )

    assert result["execution_complete"] is True
    assert result["approved"] is False
    assert result["completeness_score"] == 0
    assert result["branch"] == "agent/issue-13"
    assert (repository / "app.py").read_text(encoding="utf-8") == "value = 1\n"
    commit = next(command for command in git_commands if "commit" in command)
    assert commit[-1].startswith("Completeness: 0%")
    assert "Updated the value." in commit[-1]
    steps = [
        (record["name"], record["metadata"].get("step"))
        for record in traces
        if record["run_type"] == "chain"
    ]
    assert ("evaluation", "evaluate") in steps
    assert ("planning", "plan") in steps
    assert ("planning", "plan-attempt-1") in steps
    assert ("execution", "execution-attempt-1") in steps
    assert ("junior-dev", "implementation-task-1-of-1-call-1") in steps
    assert ("judge", "judge-cycle-1") in steps
    assert not any(name == "execution-lead" for name, _step in steps)
    junior = next(record for record in traces if record["name"] == "junior-dev")
    assert junior["metadata"]["task_index"] == 1
    assert junior["metadata"]["task_total"] == 1
    assert junior["metadata"]["call"] == 1
    execution = next(record for record in traces if record["name"] == "execution")
    assert "git_apply" in execution["metadata"]["tools_used"]
    assert any(record["name"] == "git_apply" for record in traces)


def test_invoke_records_usage_before_truncation_without_extra_model_span(
    monkeypatch,
):
    traces = _capture_traces(monkeypatch)
    captured = {}

    class FakeChat:
        def __init__(self, **_kwargs):
            pass

        def invoke(self, messages):
            captured["messages"] = messages
            return SimpleNamespace(
                response_metadata={"stop_reason": "max_tokens"},
                usage_metadata={
                    "input_tokens": 11,
                    "output_tokens": 13,
                    "total_tokens": 24,
                },
                content="partial",
            )

    monkeypatch.setattr(workflow, "ChatAnthropic", FakeChat)
    with pytest.raises(workflow._TruncatedModelResponse):
        with observability.subagent_span(
            "planning", step="plan-attempt-2", model="plan-model"
        ):
            workflow._invoke(
                "plan-model", _settings(), "system prompt", "user prompt"
            )

    assert len(traces) == 1
    assert traces[0]["name"] == "planning"
    assert traces[0]["metadata"]["subagent_token_usage"] == {
        "calls": 1,
        "calls_with_usage": 1,
        "calls_without_usage": 0,
        "input_tokens": 11,
        "output_tokens": 13,
        "total_tokens": 24,
        "available": True,
    }
    assert captured["messages"][0].content == "system prompt"
    assert captured["messages"][1].content == "user prompt"
