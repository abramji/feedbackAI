"""Focused tests for parsing structured subagent responses."""

import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.workflow as workflow
from src.config import Settings
from src.workflow import _is_sensitive_path, _parse_json, _sensitive_patch_paths


def test_unapproved_work_is_reported_with_plan_and_change_summary(monkeypatch):
    captured = {}

    class FailedWorkflow:
        def invoke(self, state):
            return {
                "action": "implement",
                "approved": False,
                "plan": "## Requirements\nAdd tracing.",
                "change_summary": "Added tracing to request handling.",
                "feedback": "The trace omits failed requests.",
            }

    class FakeGitHub:
        def finish_issue(self, repository, number, label, comment, **kwargs):
            captured.update(
                repository=repository, number=number, label=label, comment=comment
            )

    settings = Settings(
        github_token="test-token",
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
    )
    monkeypatch.setattr(workflow, "_run_git", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        workflow, "build_workflow", lambda settings: FailedWorkflow()
    )

    workflow.process_issue(
        {"repository": {"full_name": "owner/repo"}, "number": 17},
        settings,
        FakeGitHub(),
    )

    assert captured["label"] == "agent:needs-review"
    assert "could not apply a patch within 2 attempt(s)" in captured["comment"]
    assert "## Generated plan\n\n## Requirements\nAdd tracing." in captured["comment"]
    assert "## Implementation summary\n\nAdded tracing to request handling." in captured[
        "comment"
    ]
    assert "## Last review details\n\nThe trace omits failed requests." in captured[
        "comment"
    ]


def test_process_issue_uses_temp_directory_as_clone_cwd(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    clone_call = {}

    def capture_git(arguments, cwd, token=None):
        clone_call.update(
            arguments=arguments,
            cwd=cwd,
            cwd_is_directory=Path(cwd).is_dir(),
            token=token,
        )

    class DuplicateWorkflow:
        def invoke(self, state):
            return {"action": "duplicate", "reason": "MODEL_RESPONSE_SECRET"}

    class FakeGitHub:
        def finish_issue(self, *args, **kwargs):
            pass

    settings = Settings(
        github_token="test-token",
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
    )
    monkeypatch.setattr(workflow, "_run_git", capture_git)
    monkeypatch.setattr(workflow, "build_workflow", lambda settings: DuplicateWorkflow())

    workflow.process_issue(
        {
            "repository": {"full_name": "owner/repo"},
            "number": 7,
            "title": "Already implemented",
            "body": "ISSUE_BODY_SECRET",
        },
        settings,
        FakeGitHub(),
    )

    assert clone_call["arguments"] == [
        "clone",
        "https://github.com/owner/repo.git",
        str(Path(clone_call["cwd"]) / "repository"),
    ]
    assert clone_call["cwd_is_directory"]
    assert clone_call["token"] == settings.github_token
    assert "[owner/repo#7] Cloning repository." in caplog.text
    assert "[owner/repo#7] GitHub outcome: marked duplicate." in caplog.text
    assert "ISSUE_BODY_SECRET" not in caplog.text
    assert "MODEL_RESPONSE_SECRET" not in caplog.text


def test_graph_routes_duplicate_issues_without_running_later_subagents(
    monkeypatch, tmp_path
):
    repository = tmp_path / "repository"
    repository.mkdir()
    (repository / "app.py").write_text("answer = 42\n", encoding="utf-8")
    subprocess.run(["git", "init", str(repository)], check=True, capture_output=True)
    subprocess.run(
        ["git", "add", "app.py"], cwd=repository, check=True, capture_output=True
    )
    monkeypatch.setattr(
        workflow,
        "_invoke",
        lambda *args: '{"action":"duplicate","reason":"Already implemented."}',
    )
    settings = Settings(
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
    )

    result = workflow.build_workflow(settings).invoke(
        {
            "issue": {
                "repository": {"full_name": "owner/repo"},
                "number": 7,
                "title": "Already supported",
                "body": "Please do this.",
            },
            "repo_path": str(repository),
        }
    )

    assert result["action"] == "duplicate"
    assert result["reason"] == "Already implemented."


def test_graph_retries_execution_until_the_judge_approves(
    monkeypatch, tmp_path, caplog
):
    repository = tmp_path / "repository"
    repository.mkdir()
    source = repository / "app.py"
    source.write_text("answer = 42\n", encoding="utf-8")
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
    execution_patches = iter(
        [
            "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"
            "@@ -1 +1 @@\n-answer = 42\n+answer = 43  # →\n",
            "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"
            "@@ -1 +1 @@\n-answer = 43  # →\n+answer = 44\n",
        ]
    )
    judge_decisions = iter(
        [
            '{"approved":false,"feedback":"JUDGE_FEEDBACK_SECRET"}',
            '{"approved":true,"feedback":"Requirements met.",'
            '"summary":"Updated the answer value to 44."}',
        ]
    )
    execution_prompts = []
    execution_token_limits = []

    def invoke(model, *args, **kwargs):
        if model == "eval":
            return '{"action":"implement","reason":"A change is needed."}'
        if model == "plan":
            return (
                "## Requirements\nPLAN_RESPONSE_SECRET\n"
                "## Implementation steps\nUpdate the answer.\n"
                "## Tests\nRun the regression suite.\n"
                "<!-- PLAN COMPLETE -->"
            )
        if model == "execution":
            execution_prompts.append(args[2])
            execution_token_limits.append(kwargs["max_tokens"])
            return next(execution_patches)
        if model == "judge":
            return next(judge_decisions)
        raise AssertionError(f"Unexpected model: {model}")

    git_commands = []
    monkeypatch.setattr(workflow, "_invoke", invoke)
    monkeypatch.setattr(workflow, "_run_regression_tests", lambda path: "passed")
    monkeypatch.setattr(
        workflow, "_run_git", lambda arguments, *args: git_commands.append(arguments)
    )
    settings = Settings(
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
    )
    caplog.set_level(logging.INFO)

    result = workflow.build_workflow(settings).invoke(
        {
            "issue": {
                "repository": {"full_name": "owner/repo"},
                "number": 7,
                "title": "Update answer",
                "body": "ISSUE_BODY_SECRET",
            },
            "repo_path": str(repository),
        }
    )

    assert result["attempt"] == 2
    assert result["approved"] is True
    assert result["branch"] == "agent/issue-7"
    assert result["change_summary"] == "Updated the answer value to 44."
    assert len(execution_prompts) == 2
    assert execution_token_limits == [32768, 32768]
    assert "Judge feedback from the previous attempt" in execution_prompts[1]
    assert "JUDGE_FEEDBACK_SECRET" in execution_prompts[1]
    assert "correct every actionable judge finding" in execution_prompts[1]
    assert source.read_text(encoding="utf-8") == "answer = 44\n"
    assert git_commands[-1] == ["push", "--set-upstream", "origin", "agent/issue-7"]
    assert "[owner/repo#7] Evaluation started." in caplog.text
    assert "[owner/repo#7] Plan saved." in caplog.text
    assert "[owner/repo#7] Execution attempt 1 started." in caplog.text
    assert "[owner/repo#7] Judge rejected attempt 1; retrying execution." in caplog.text
    assert "[owner/repo#7] Judge approved attempt 2." in caplog.text
    assert "[owner/repo#7] Branch agent/issue-7 pushed successfully." in caplog.text
    assert any(
        record.levelno == logging.WARNING
        and "Judge rejected attempt 1" in record.message
        for record in caplog.records
    )
    assert "ISSUE_BODY_SECRET" not in caplog.text
    assert "PLAN_RESPONSE_SECRET" not in caplog.text
    assert "JUDGE_FEEDBACK_SECRET" not in caplog.text


def test_incomplete_plan_and_missing_patch_are_recovered_before_approval(
    monkeypatch, tmp_path
):
    repository = tmp_path / "repository"
    repository.mkdir()
    source = repository / "app.py"
    source.write_text("answer = 42\n", encoding="utf-8")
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

    complete_plan = (
        "## Requirements\nImplement the requested behavior.\n"
        "## Implementation steps\nUpdate app.py.\n"
        "## Tests\nRun the regression suite.\n"
        "<!-- PLAN COMPLETE -->"
    )
    valid_patch = (
        "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"
        "@@ -1 +1 @@\n-answer = 42\n+answer = 43\n"
    )
    plan_prompts = []
    execution_prompts = []
    judge_calls = []
    plan_token_limits = []
    plan_responses = iter(
        ["## Requirements\nThe response ended mid-sentence", complete_plan]
    )

    def invoke(model, settings, system, prompt, **kwargs):
        if model == "eval":
            return '{"action":"implement","reason":"A change is needed."}'
        if model == "plan":
            plan_prompts.append(prompt)
            plan_token_limits.append(kwargs["max_tokens"])
            return next(plan_responses)
        if model == "execution":
            execution_prompts.append(prompt)
            return (
                "The requested changes are implemented."
                if len(execution_prompts) == 1
                else valid_patch
            )
        if model == "judge":
            judge_calls.append(prompt)
            return '{"approved":true,"feedback":"Looks good."}'
        raise AssertionError(f"Unexpected model: {model}")

    monkeypatch.setattr(workflow, "_invoke", invoke)
    monkeypatch.setattr(workflow, "_run_regression_tests", lambda path: "passed")
    monkeypatch.setattr(workflow, "_run_git", lambda *args, **kwargs: None)
    settings = Settings(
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
    )

    result = workflow.build_workflow(settings).invoke(
        {
            "issue": {
                "repository": {"full_name": "owner/repo"},
                "number": 13,
                "title": "Add tracing",
                "body": "Implement the requested behavior.",
            },
            "repo_path": str(repository),
        }
    )

    saved_plan = (repository / "plans" / "issue-13.md").read_text(encoding="utf-8")
    assert len(plan_prompts) == 2
    assert plan_token_limits == [16384, 16384]
    assert "previous plan was rejected" in plan_prompts[1]
    assert "<!-- PLAN COMPLETE -->" not in saved_plan
    assert result["attempt"] == 2
    assert result["approved"] is True
    assert len(execution_prompts) == 2
    assert len(judge_calls) == 1
    assert (
        "Patch rejected: response contained no diff --git header."
        in execution_prompts[1]
    )
    assert source.read_text(encoding="utf-8") == "answer = 43\n"


def test_incomplete_plan_is_blocked_without_saving_or_executing(
    monkeypatch, tmp_path
):
    repository = tmp_path / "repository"
    repository.mkdir()
    (repository / "app.py").write_text("answer = 42\n", encoding="utf-8")
    subprocess.run(["git", "init", str(repository)], check=True, capture_output=True)
    subprocess.run(
        ["git", "add", "app.py"], cwd=repository, check=True, capture_output=True
    )

    def invoke(model, *args, **kwargs):
        if model == "eval":
            return '{"action":"implement","reason":"A change is needed."}'
        if model == "plan":
            return "## Requirements\nStill incomplete."
        raise AssertionError(f"Unexpected model call: {model}")

    monkeypatch.setattr(workflow, "_invoke", invoke)
    settings = Settings(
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
    )

    result = workflow.build_workflow(settings).invoke(
        {
            "issue": {
                "repository": {"full_name": "owner/repo"},
                "number": 14,
                "title": "Add tracing",
                "body": "Implement the requested behavior.",
            },
            "repo_path": str(repository),
        }
    )

    assert result["action"] == "block"
    assert "could not produce a complete plan" in result["reason"]
    assert not (repository / "plans" / "issue-14.md").exists()


def test_invoke_rejects_response_truncated_at_token_limit(monkeypatch):
    init_kwargs = {}

    class TruncatedChat:
        def __init__(self, **kwargs):
            init_kwargs.update(kwargs)

        def invoke(self, messages):
            return SimpleNamespace(
                response_metadata={"stop_reason": "max_tokens"},
                content="Incomplete response",
            )

    monkeypatch.setattr(workflow, "ChatAnthropic", TruncatedChat)

    with pytest.raises(workflow._TruncatedModelResponse, match="truncated"):
        workflow._invoke(
            "model",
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
                anthropic_max_tokens=2048,
                anthropic_timeout_seconds=75,
            ),
            "system",
            "prompt",
        )

    assert init_kwargs["max_tokens_to_sample"] == 2048
    assert init_kwargs["timeout"] == 75
    assert init_kwargs["max_retries"] == 1


def test_invoke_accepts_a_role_specific_token_limit(monkeypatch):
    init_kwargs = {}

    class TruncatedChat:
        def __init__(self, **kwargs):
            init_kwargs.update(kwargs)

        def invoke(self, messages):
            return SimpleNamespace(
                response_metadata={"stop_reason": "max_tokens"},
                content="Incomplete response",
            )

    monkeypatch.setattr(workflow, "ChatAnthropic", TruncatedChat)
    settings = Settings(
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
    )

    with pytest.raises(workflow._TruncatedModelResponse):
        workflow._invoke("plan", settings, "system", "prompt", max_tokens=16384)

    assert init_kwargs["max_tokens_to_sample"] == 16384


def test_plan_retries_truncated_model_response(monkeypatch, tmp_path):
    repository = tmp_path / "repository"
    repository.mkdir()
    (repository / "app.py").write_text("answer = 42\n", encoding="utf-8")
    subprocess.run(["git", "init", str(repository)], check=True, capture_output=True)
    subprocess.run(
        ["git", "add", "app.py"], cwd=repository, check=True, capture_output=True
    )

    def invoke(model, *args, **kwargs):
        if model == "eval":
            return '{"action":"implement","reason":"A change is needed."}'
        if model == "plan":
            raise workflow._TruncatedModelResponse(
                "model response was truncated at the output token limit"
            )
        raise AssertionError(f"Unexpected model call: {model}")

    monkeypatch.setattr(workflow, "_invoke", invoke)
    settings = Settings(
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
    )

    result = workflow.build_workflow(settings).invoke(
        {
            "issue": {
                "repository": {"full_name": "owner/repo"},
                "number": 15,
                "title": "Update answer",
                "body": "Change the answer.",
            },
            "repo_path": str(repository),
        }
    )

    assert result["action"] == "block"
    assert "model response was truncated" in result["reason"]


def test_parse_json_accepts_an_object_in_a_json_fence():
    assert _parse_json('```json\n{"approved": true}\n```') == {"approved": True}


def test_summarize_diff_reports_changed_paths_and_line_counts():
    diff = (
        "diff --git a/src/app.py b/src/app.py\n"
        "--- a/src/app.py\n"
        "+++ b/src/app.py\n"
        "@@ -1 +1,2 @@\n"
        "-old_value = 1\n"
        "+new_value = 2\n"
        "+enabled = True\n"
    )

    assert workflow._summarize_diff(diff) == (
        "Changed 1 file(s): `src/app.py`. "
        "2 line(s) added and 1 line(s) removed."
    )


def test_generated_patches_cannot_modify_environment_or_key_files():
    patch = (
        "diff --git a/.env.production b/.env.production\n"
        "--- a/.env.production\n"
        "+++ b/.env.production\n"
    )

    assert _sensitive_patch_paths(patch) == [".env.production"]
    safe_template_patch = (
        "diff --git a/.env.example b/.env.example\n"
        "--- a/.env.example\n"
        "+++ b/.env.example\n"
        "@@ -1 +1,2 @@\n"
        " GITHUB_TOKEN=\n"
        "+LANGSMITH_API_KEY=your-langsmith-api-key\n"
    )
    unsafe_template_patch = safe_template_patch.replace(
        "your-langsmith-api-key", "test-only-secret-value"
    )

    assert _sensitive_patch_paths(safe_template_patch) == []
    assert _sensitive_patch_paths(unsafe_template_patch) == [".env.example"]
    assert not _is_sensitive_path(".env.example")
    assert _is_sensitive_path(".env")
    assert _is_sensitive_path("certificates/service.pem")
    assert not _is_sensitive_path("src/config.py")


def test_repository_context_includes_redacted_env_template(tmp_path):
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    env_example = tmp_path / ".env.example"
    env_example.write_text(
        "ANTHROPIC_API_KEY=test-only-secret-value\n"
        "LANGSMITH_API_KEY=your-langsmith-api-key\n"
        "LANGSMITH_TRACING=false\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text(
        "ANTHROPIC_API_KEY=private-local-value\n", encoding="utf-8"
    )
    subprocess.run(
        ["git", "add", ".env.example", ".env"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )

    context = workflow._repository_context(tmp_path)

    assert "--- .env.example ---" in context
    assert "LANGSMITH_TRACING=false" in context
    assert "your-langsmith-api-key" in context
    assert "[REDACTED]" in context
    assert "test-only-secret-value" not in context
    assert "private-local-value" not in context
    assert "--- .env ---" not in context


@pytest.mark.parametrize("response", ["not json", "[]", "null"])
def test_parse_json_rejects_invalid_or_non_object_responses(response):
    with pytest.raises(ValueError):
        _parse_json(response)
