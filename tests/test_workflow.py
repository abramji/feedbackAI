"""Focused tests for parsing structured subagent responses."""

import subprocess
from pathlib import Path

import pytest

import src.workflow as workflow
from src.config import Settings
from src.workflow import _is_sensitive_path, _parse_json, _sensitive_patch_paths


def test_process_issue_uses_temp_directory_as_clone_cwd(monkeypatch):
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
            return {"action": "duplicate", "reason": "Already implemented."}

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


def test_graph_retries_execution_until_the_judge_approves(monkeypatch, tmp_path):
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
            "@@ -1 +1 @@\n-answer = 42\n+answer = 43\n",
            "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"
            "@@ -1 +1 @@\n-answer = 43\n+answer = 44\n",
        ]
    )
    judge_decisions = iter(
        [
            '{"approved":false,"feedback":"Correct the result."}',
            '{"approved":true,"feedback":"Requirements met."}',
        ]
    )

    def invoke(model, *args):
        if model == "eval":
            return '{"action":"implement","reason":"A change is needed."}'
        if model == "plan":
            return "## Plan\n\n1. Update the answer.\n"
        if model == "execution":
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

    result = workflow.build_workflow(settings).invoke(
        {
            "issue": {
                "repository": {"full_name": "owner/repo"},
                "number": 7,
                "title": "Update answer",
                "body": "Change the answer to 44.",
            },
            "repo_path": str(repository),
        }
    )

    assert result["attempt"] == 2
    assert result["approved"] is True
    assert result["branch"] == "agent/issue-7"
    assert source.read_text(encoding="utf-8") == "answer = 44\n"
    assert git_commands[-1] == ["push", "--set-upstream", "origin", "agent/issue-7"]


def test_parse_json_accepts_an_object_in_a_json_fence():
    assert _parse_json('```json\n{"approved": true}\n```') == {"approved": True}


def test_generated_patches_cannot_modify_environment_or_key_files():
    patch = (
        "diff --git a/.env.production b/.env.production\n"
        "--- a/.env.production\n"
        "+++ b/.env.production\n"
    )

    assert _sensitive_patch_paths(patch) == [".env.production"]
    assert _is_sensitive_path("certificates/service.pem")
    assert not _is_sensitive_path("src/config.py")


@pytest.mark.parametrize("response", ["not json", "[]", "null"])
def test_parse_json_rejects_invalid_or_non_object_responses(response):
    with pytest.raises(ValueError):
        _parse_json(response)
