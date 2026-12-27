"""Focused tests for parsing structured subagent responses."""

import json
import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.workflow as workflow
from src.config import Settings
from src.workflow import _is_sensitive_path, _parse_json, _sensitive_patch_paths


def _judge_response(
    approved,
    requirement_ids=("AC-1",),
    unmet_ids=(),
    finding_description="A requirement is incomplete.",
    required_change="Complete the requirement and verify it with a regression test.",
    summary="Requirements reviewed.",
):
    checks = [
        {
            "id": requirement_id,
            "status": "unmet" if requirement_id in unmet_ids else "met",
            "evidence": f"Evidence reviewed for {requirement_id}.",
        }
        for requirement_id in requirement_ids
    ]
    findings = [
        {
            "id": f"F-{index}",
            "requirement_id": requirement_id,
            "description": (
                finding_description.get(requirement_id, "A requirement is incomplete.")
                if isinstance(finding_description, dict)
                else finding_description
            ),
            "required_change": (
                required_change.get(
                    requirement_id,
                    "Complete the requirement and verify it with a regression test.",
                )
                if isinstance(required_change, dict)
                else required_change
            ),
        }
        for index, requirement_id in enumerate(unmet_ids, start=1)
    ]
    return json.dumps(
        {
            "approved": approved,
            "requirement_checks": checks,
            "findings": findings,
            "summary": summary,
        }
    )


def test_unapproved_work_is_reported_with_plan_and_change_summary(monkeypatch):
    captured = {}

    class FailedWorkflow:
        def invoke(self, state):
            return {
                "action": "implement",
                "approved": False,
                "execution_complete": False,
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
    assert "could not complete all planned tasks" in captured["comment"]
    assert "## Generated plan\n\n## Requirements\nAdd tracing." in captured["comment"]
    assert "## Implementation summary\n\nAdded tracing to request handling." in captured[
        "comment"
    ]
    assert "## Last review details\n\nThe trace omits failed requests." in captured[
        "comment"
    ]


def test_judge_rejection_publishes_changes_and_leaves_issue_open(monkeypatch):
    captured = {}

    class RejectedWorkflow:
        def invoke(self, state):
            return {
                "action": "implement",
                "approved": False,
                "execution_complete": True,
                "plan": "## Requirements\n- AC-1: Add the feature.",
                "change_summary": "Added the feature, but validation remains.",
                "feedback": "One criterion remains unmet.",
                "completeness_score": 67,
                "branch": "agent/issue-19",
            }

    class FakeGitHub:
        def finish_issue(self, repository, number, label, comment, **kwargs):
            captured.update(
                repository=repository,
                number=number,
                label=label,
                comment=comment,
                kwargs=kwargs,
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
        judge_max_loops=3,
        git_commit_name="Agent",
        git_commit_email="agent@example.invalid",
    )
    monkeypatch.setattr(workflow, "_run_git", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        workflow, "build_workflow", lambda settings: RejectedWorkflow()
    )

    workflow.process_issue(
        {"repository": {"full_name": "owner/repo"}, "number": 19},
        settings,
        FakeGitHub(),
    )

    assert captured["label"] == "agent:needs-review"
    assert captured["number"] == 19
    assert "Completeness: 67%" in captured["comment"]
    assert "agent/issue-19" in captured["comment"]
    assert "pending user revision" in captured["comment"]
    assert "Added the feature, but validation remains." in captured["comment"]
    assert "close_reason" not in captured["kwargs"]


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
    source.write_bytes(b'answer = 42\nmode = "old"\nkeep = True\n')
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
            "@@ -1,3 +1,3 @@\n-answer = 42\n+answer = 43  # →\n mode = \"old\"\n keep = True\n",
            "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"
            "@@ -1,3 +1,3 @@\n-answer = 43  # →\n+answer = 44\n-mode = \"old\"\n+mode = \"new\"\n keep = True\n",
        ]
    )
    judge_decisions = iter(
        [
            _judge_response(
                False,
                requirement_ids=("AC-1", "AC-2"),
                unmet_ids=("AC-1", "AC-2"),
                finding_description={
                    "AC-1": "JUDGE_FEEDBACK_SECRET: answer is not 44.",
                    "AC-2": "Mode is still old.",
                },
                required_change={
                    "AC-1": "Set answer to 44.",
                    "AC-2": "Set mode to new.",
                },
            ),
            _judge_response(
                True,
                requirement_ids=("AC-1", "AC-2"),
                summary="Updated the answer value to 44.",
            ),
        ]
    )
    execution_prompts = []
    execution_token_limits = []
    judge_system_prompts = []

    def invoke(model, *args, **kwargs):
        if model == "eval":
            return '{"action":"implement","reason":"A change is needed."}'
        if model == "plan":
            return (
                "## Requirements\n"
                "- AC-1: The answer is set to 44 (PLAN_RESPONSE_SECRET).\n"
                "- AC-2: The mode is set to new.\n"
                "## Implementation steps\nTotal tasks: 1\n"
                "1. Update the answer and mode. Covers: AC-1, AC-2.\n"
                "## Tests\nRun regression checks for AC-1 and AC-2.\n"
                "<!-- PLAN COMPLETE -->"
            )
        if model == "junior":
            execution_prompts.append(args[2])
            execution_token_limits.append(kwargs["max_tokens"])
            return next(execution_patches)
        if model == "execution":
            return '{"complete":true,"feedback":"All tasks are implemented."}'
        if model == "judge":
            judge_system_prompts.append(args[1])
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
        junior_dev_model="junior",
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
    assert result["completeness_score"] == 100
    assert result["branch"] == "agent/issue-7"
    assert result["change_summary"] == "Updated the answer value to 44."
    assert len(execution_prompts) == 2
    assert execution_token_limits == [32768, 32768]
    assert len(judge_system_prompts) == 2
    assert "Do not require a one-to-one match" in judge_system_prompts[0]
    assert "Do not reject or ask the executor to perform those actions before approval" in (
        judge_system_prompts[0]
    )
    assert "An absent new test" in judge_system_prompts[0]
    assert "Do not treat absent tests or pending publish-stage Git actions as unmet criteria" in (
        judge_system_prompts[0]
    )
    assert "Judge feedback from the previous attempt" in execution_prompts[1]
    assert "JUDGE_FEEDBACK_SECRET" in execution_prompts[1]
    assert "F-1 / AC-1" in execution_prompts[1]
    assert "F-2 / AC-2" in execution_prompts[1]
    assert "address every listed finding" in execution_prompts[1]
    assert source.read_text(encoding="utf-8") == (
        'answer = 44\nmode = "new"\nkeep = True\n'
    )
    assert git_commands[-1] == ["push", "--set-upstream", "origin", "agent/issue-7"]
    assert git_commands[-2][-1].startswith("Completeness: 100%")
    assert "Updated the answer value to 44." in git_commands[-2][-1]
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


def test_junior_executes_numbered_steps_sequentially_before_judge_review(
    monkeypatch, tmp_path
):
    repository = tmp_path / "repository"
    repository.mkdir()
    first_source = repository / "first.py"
    second_source = repository / "second.py"
    first_source.write_text("first_value = 0\n", encoding="utf-8")
    second_source.write_text("second_value = 0\n", encoding="utf-8")
    subprocess.run(["git", "init", str(repository)], check=True, capture_output=True)
    subprocess.run(
        ["git", "add", "first.py", "second.py"],
        cwd=repository,
        check=True,
        capture_output=True,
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
    junior_patches = iter(
        [
            "diff --git a/first.py b/first.py\n--- a/first.py\n+++ b/first.py\n"
            "@@ -1 +1 @@\n-first_value = 0\n+first_value = 1\n",
            "diff --git a/second.py b/second.py\n--- a/second.py\n+++ b/second.py\n"
            "@@ -1 +1 @@\n-second_value = 0\n+second_value = 2\n",
        ]
    )
    junior_prompts = []
    call_order = []
    judge_prompts = []

    def invoke(model, settings, system, prompt, **kwargs):
        if model == "eval":
            return '{"action":"implement","reason":"A change is needed."}'
        if model == "plan":
            return (
                "## Requirements\n- AC-1: Update the first value.\n"
                "- AC-2: Update the second value.\n"
                "## Implementation steps\n"
                "Total tasks: 2\n"
                "1. Update first.py. Covers: AC-1.\n   Set first_value to 1.\n"
                "2. Update second.py. Covers: AC-2.\n   Set second_value to 2.\n"
                "## Tests\nRun regression checks for AC-1 and AC-2.\n"
                "<!-- PLAN COMPLETE -->"
            )
        if model == "junior":
            call_order.append("junior")
            junior_prompts.append(prompt)
            return next(junior_patches)
        if model == "judge":
            call_order.append("judge")
            judge_prompts.append(prompt)
            return _judge_response(
                True,
                requirement_ids=("AC-1", "AC-2"),
                summary="Updated both files.",
            )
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
        junior_dev_model="junior",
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
                "number": 18,
                "title": "Update values",
                "body": "Update both module values.",
            },
            "repo_path": str(repository),
        }
    )

    assert result["execution_complete"] is True
    assert result["approved"] is True
    assert len(junior_prompts) == 2
    assert "Implementation task 1 of 2" in junior_prompts[0]
    assert "Implementation task 2 of 2" in junior_prompts[1]
    assert "first_value = 1" in junior_prompts[1]
    assert call_order == ["junior", "junior", "judge"]
    assert "first_value = 1" in judge_prompts[0]
    assert "second_value = 2" in judge_prompts[0]
    assert first_source.read_text(encoding="utf-8") == "first_value = 1\n"
    assert second_source.read_text(encoding="utf-8") == "second_value = 2\n"


def test_failed_junior_task_is_reported_to_judge_and_can_be_retried(
    monkeypatch, tmp_path
):
    repository = tmp_path / "repository"
    repository.mkdir()
    source = repository / "app.py"
    source.write_text("value = 0\n", encoding="utf-8")
    later_source = repository / "later.py"
    later_source.write_text("later_value = 0\n", encoding="utf-8")
    subprocess.run(["git", "init", str(repository)], check=True, capture_output=True)
    subprocess.run(
        ["git", "add", "app.py", "later.py"],
        cwd=repository,
        check=True,
        capture_output=True,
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
    junior_prompts = []
    judge_prompts = []
    judge_responses = iter(
        [
            _judge_response(
                False,
                requirement_ids=("AC-1", "AC-2"),
                unmet_ids=("AC-1",),
                finding_description="Update app.py to set value to one.",
                required_change="Set app.py value to one.",
                summary="The value update is missing.",
            ),
            _judge_response(
                True,
                requirement_ids=("AC-1", "AC-2"),
                summary="Updated both values.",
            ),
        ]
    )

    def invoke(model, settings, system, prompt, **kwargs):
        if model == "eval":
            return '{"action":"implement","reason":"A change is needed."}'
        if model == "plan":
            return (
                "## Requirements\n- AC-1: Update the app value.\n"
                "- AC-2: Update the later module value.\n"
                "## Implementation steps\n"
                "Total tasks: 2\n"
                "1. Update app.py. Covers: AC-1.\n"
                "2. Update later.py. Covers: AC-2.\n"
                "## Tests\nRun regression checks for AC-1 and AC-2.\n"
                "<!-- PLAN COMPLETE -->"
            )
        if model == "junior":
            junior_prompts.append(prompt)
            if len(junior_prompts) <= 3:
                return "I could not produce a valid patch."
            if len(junior_prompts) == 4:
                return (
                    "diff --git a/later.py b/later.py\n"
                    "--- a/later.py\n"
                    "+++ b/later.py\n"
                    "@@ -1 +1 @@\n"
                    "-later_value = 0\n"
                    "+later_value = 1\n"
                )
            if len(junior_prompts) == 5:
                return (
                    "diff --git a/app.py b/app.py\n"
                    "--- a/app.py\n"
                    "+++ b/app.py\n"
                    "@@ -1 +1 @@\n"
                    "-value = 0\n"
                    "+value = 1\n"
                )
        if model == "judge":
            judge_prompts.append(prompt)
            return next(judge_responses)
        raise AssertionError(f"Unexpected model call: {model}")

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
        junior_dev_model="junior",
        judge_model="judge",
        poll_interval_minutes=60,
        judge_max_loops=3,
        git_commit_name="Agent",
        git_commit_email="agent@example.invalid",
    )

    result = workflow.build_workflow(settings).invoke(
        {
            "issue": {
                "repository": {"full_name": "owner/repo"},
                "number": 19,
                "title": "Change value",
                "body": "Change the value.",
            },
            "repo_path": str(repository),
        }
    )

    assert len(junior_prompts) == 5
    assert result["execution_complete"] is True
    assert result["approved"] is True
    assert "Implementation task 2 of 2" in junior_prompts[3]
    assert "Judge feedback" in junior_prompts[4]
    assert len(judge_prompts) == 2
    assert "Implementation task 1 of 2 exhausted 3 junior calls" in judge_prompts[0]
    assert "Patch rejected" in judge_prompts[0]
    assert "execution-lead" not in "\n".join(judge_prompts).lower()
    assert source.read_text(encoding="utf-8") == "value = 1\n"
    assert later_source.read_text(encoding="utf-8") == "later_value = 1\n"


def test_no_change_responses_are_checked_by_judge_before_approval(
    monkeypatch, tmp_path
):
    repository = tmp_path / "repository"
    repository.mkdir()
    source = repository / "app.py"
    source.write_text("value = 0\n", encoding="utf-8")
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

    patch = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1 +1 @@\n"
        "-value = 0\n"
        "+value = 1\n"
    )
    junior_responses = iter(
        [
            "NO_CHANGES_NEEDED: This task is already complete.",
            "NO_CHANGES_NEEDED: The second task is already satisfied.",
            patch,
        ]
    )
    junior_prompts = []
    judge_prompts = []
    judge_responses = iter(
        [
            _judge_response(
                False,
                unmet_ids=("AC-1",),
                finding_description="Set value to one.",
                required_change="Set the value to one in app.py.",
                summary="No changes were present.",
            ),
            _judge_response(
                True,
                summary="Set the value to one.",
            ),
        ]
    )

    def invoke(model, settings, system, prompt, **kwargs):
        if model == "eval":
            return '{"action":"implement","reason":"A change is needed."}'
        if model == "plan":
            return (
                "## Requirements\n- AC-1: Set the value to one.\n"
                "## Implementation steps\n"
                "Total tasks: 2\n"
                "1. Update app.py to set value to one. Covers: AC-1.\n"
                "2. Verify app.py has value set to one. Covers: AC-1.\n"
                "## Tests\nRun a regression test for AC-1.\n"
                "<!-- PLAN COMPLETE -->"
            )
        if model == "junior":
            junior_prompts.append(prompt)
            return next(junior_responses)
        if model == "judge":
            judge_prompts.append(prompt)
            return next(judge_responses)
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
        junior_dev_model="junior",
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
                "number": 27,
                "title": "Set value",
                "body": "Set value to one.",
            },
            "repo_path": str(repository),
        }
    )

    assert result["execution_complete"] is True
    assert result["approved"] is True
    assert len(junior_prompts) == 3
    assert "Implementation task 1 of 2" in junior_prompts[0]
    assert "Implementation task 2 of 2" in junior_prompts[1]
    assert "Judge feedback" in junior_prompts[2]
    assert len(judge_prompts) == 2
    assert "diff --git a/app.py" not in judge_prompts[0]
    assert "--- app.py ---\nvalue = 0" in judge_prompts[0]
    assert "Set value to one." in judge_prompts[1]
    assert source.read_text(encoding="utf-8") == "value = 1\n"


def test_execution_patch_recounts_incorrect_hunk_lengths(tmp_path):
    repository = tmp_path / "repository"
    repository.mkdir()
    source = repository / "app.py"
    source.write_text("value = 1\n", encoding="utf-8")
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
    patch = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,1 +1,1 @@\n"
        "-value = 1\n"
        "+value = 2\n"
        "+enabled = True\n"
        "```\n"
        "The patch is complete.\n"
    )

    error = workflow._apply_execution_patch(
        patch,
        repository,
        logging.LoggerAdapter(logging.getLogger(__name__), {}),
        execution_attempt=1,
        task_label="Implementation step 1",
        junior_attempt=1,
    )

    assert error is None
    assert source.read_text(encoding="utf-8") == "value = 2\nenabled = True\n"


def test_stale_patch_feedback_includes_current_target_file_contents(tmp_path):
    repository = tmp_path / "repository"
    source = repository / "src" / "tracing.py"
    source.parent.mkdir(parents=True)
    source.write_text("first = 1\nsecond = 2\ncurrent = 3\n", encoding="utf-8")
    subprocess.run(["git", "init", str(repository)], check=True, capture_output=True)
    subprocess.run(
        ["git", "add", "src/tracing.py"],
        cwd=repository,
        check=True,
        capture_output=True,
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
    stale_patch = (
        "diff --git a/src/tracing.py b/src/tracing.py\n"
        "--- a/src/tracing.py\n"
        "+++ b/src/tracing.py\n"
        "@@ -3 +3 @@\n"
        "-stale = 3\n"
        "+updated = 3\n"
    )

    feedback = workflow._apply_execution_patch(
        stale_patch,
        repository,
        logging.LoggerAdapter(logging.getLogger(__name__), {}),
        execution_attempt=1,
        task_label="Implementation step 7",
        junior_attempt=1,
    )

    assert feedback is not None
    assert "patch failed: src/tracing.py:3" in feedback
    assert "current = 3" not in feedback
    retry_context = workflow._patch_failure_context(repository, feedback)
    assert "current working-tree file: src/tracing.py" in retry_context
    assert "current = 3" in retry_context
    assert "Patch structure near line" not in feedback
    assert "do not reuse stale context" in feedback
    assert source.read_text(encoding="utf-8") == (
        "first = 1\nsecond = 2\ncurrent = 3\n"
    )


def test_patch_structure_diagnostic_omits_diff_content():
    patch = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ malformed hunk @@\n"
        "-private source line\n"
        "+replacement line\n"
        "UNEXPECTED_TRAILER\n"
    )

    diagnostic = workflow._patch_structure_diagnostic(
        patch, "error: corrupt patch at <stdin>:7"
    )

    assert "4: @@ malformed hunk @@" in diagnostic
    assert "7: unrecognized line format (content omitted)" in diagnostic
    assert "added line (content omitted)" in diagnostic
    assert "private source line" not in diagnostic
    assert "replacement line" not in diagnostic


def test_incomplete_plan_and_stale_patch_are_recovered_before_approval(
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
        "## Requirements\n- AC-1: Implement the requested behavior.\n"
        "## Implementation steps\nTotal tasks: 1\n"
        "1. Update app.py. Covers: AC-1.\n"
        "## Tests\nRun a regression test for AC-1.\n"
        "<!-- PLAN COMPLETE -->"
    )
    valid_patch = (
        "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"
        "@@ -1 +1 @@\n-answer = 42\n+answer = 43\n"
    )
    stale_patch = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1 +1 @@\n"
        "-answer = 41\n"
        "+answer = 43\n"
    )
    plan_prompts = []
    plan_systems = []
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
            plan_systems.append(system)
            plan_token_limits.append(kwargs["max_tokens"])
            return next(plan_responses)
        if model == "execution":
            return '{"complete":true,"feedback":"All tasks are implemented."}'
        if model == "junior":
            execution_prompts.append(prompt)
            return (
                stale_patch
                if len(execution_prompts) == 1
                else valid_patch
            )
        if model == "judge":
            judge_calls.append(prompt)
            return _judge_response(True)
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
        junior_dev_model="junior",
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
    assert "`Total tasks: N`" in plan_systems[0]
    assert "small, independently verifiable" in plan_systems[0]
    assert "do not plan a separate execution-lead review" in plan_systems[0]
    assert "previous plan was rejected" in plan_prompts[1]
    assert "<!-- PLAN COMPLETE -->" not in saved_plan
    assert result["attempt"] == 1
    assert result["approved"] is True
    assert len(execution_prompts) == 2
    assert len(judge_calls) == 1
    assert "Patch rejected by git apply --check" in execution_prompts[1]
    assert "current working-tree file: app.py" in execution_prompts[1]
    assert "answer = 42" in execution_prompts[1]
    assert "Patch structure near line" not in execution_prompts[1]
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


def test_truncation_retries_use_focused_context_and_configured_output_limit(
    monkeypatch, tmp_path
):
    repository = tmp_path / "repository"
    repository.mkdir()
    (repository / "app.py").write_text("value = 0\n", encoding="utf-8")
    (repository / "unrelated.py").write_text(
        "UNRELATED_REPOSITORY_SENTINEL = True\n", encoding="utf-8"
    )
    subprocess.run(["git", "init", str(repository)], check=True, capture_output=True)
    subprocess.run(
        ["git", "add", "app.py", "unrelated.py"],
        cwd=repository,
        check=True,
        capture_output=True,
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

    junior_attempts = []

    def invoke(model, settings, system, prompt, **kwargs):
        if model == "eval":
            return '{"action":"implement","reason":"A change is needed."}'
        if model == "plan":
            return (
                "## Requirements\n- AC-1: Set the value to one.\n"
                "## Implementation steps\n"
                "Total tasks: 1\n"
                "1. Update app.py to set value to one. Covers: AC-1.\n"
                "## Tests\nRun a regression test for AC-1.\n"
                "<!-- PLAN COMPLETE -->"
            )
        if model == "junior":
            junior_attempts.append((prompt, kwargs["max_tokens"]))
            if len(junior_attempts) == 1:
                raise workflow._TruncatedModelResponse(
                    "model response was truncated at the output token limit"
                )
            return (
                "diff --git a/app.py b/app.py\n"
                "--- a/app.py\n"
                "+++ b/app.py\n"
                "@@ -1 +1 @@\n"
                "-value = 0\n"
                "+value = 1\n"
            )
        if model == "judge":
            return _judge_response(True, summary="Updated the value.")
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
        junior_dev_model="junior",
        judge_model="judge",
        poll_interval_minutes=60,
        judge_max_loops=2,
        git_commit_name="Agent",
        git_commit_email="agent@example.invalid",
        execution_max_tokens=65536,
    )

    result = workflow.build_workflow(settings).invoke(
        {
            "issue": {
                "repository": {"full_name": "owner/repo"},
                "number": 20,
                "title": "Update the value",
                "body": "Set app.py value to one.",
            },
            "repo_path": str(repository),
        }
    )

    assert result["execution_complete"] is True
    assert result["approved"] is True
    assert [limit for _, limit in junior_attempts] == [65536, 65536]
    retry_prompt = junior_attempts[1][0]
    assert "Approved plan task:" in retry_prompt
    assert "Approved plan:\n" not in retry_prompt
    assert "--- app.py ---\nvalue = 0" in retry_prompt
    assert "UNRELATED_REPOSITORY_SENTINEL" not in retry_prompt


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


def test_implementation_tasks_split_peer_bullets_into_focused_subtasks():
    plan = (
        "## Implementation steps\n"
        "5. Instrument model calls in `src/workflow.py`.\n"
        "   - Extend `_invoke` with role metadata.\n"
        "      - Keep existing positional arguments compatible.\n"
        "   - Wrap calls in traceable spans.\n"
        "   - Record token usage.\n"
        "6. Add focused tracing tests.\n"
        "## Tests\nRun the workflow tests.\n"
    )

    tasks = workflow._implementation_tasks(plan)

    assert len(tasks) == 4
    assert all(task.startswith("5. Instrument model calls") for task in tasks[:3])
    assert "Keep existing positional arguments compatible." in tasks[0]
    assert "Wrap calls in traceable spans." in tasks[1]
    assert "Record token usage." in tasks[2]
    assert tasks[3] == "6. Add focused tracing tests."


def test_plan_task_total_is_normalized_to_executor_task_count():
    plan = (
        "## Requirements\n- AC-1: Implement the first change.\n"
        "- AC-2: Implement the second change.\n"
        "## Implementation steps\n"
        "Total tasks: 3\n"
        "1. Update the implementation. Covers: AC-1.\n"
        "  - Change the model call.\n"
        "  - Add the trace metadata for AC-2.\n"
        "2. Add regression tests for AC-1 and AC-2.\n"
        "## Tests\nRun workflow tests for AC-1 and AC-2.\n"
        "<!-- PLAN COMPLETE -->"
    )

    assert len(workflow._implementation_tasks(plan)) == 3
    assert workflow._validate_plan(plan)
    normalized = workflow._validate_plan(plan.replace("Total tasks: 3", "Total tasks: 4"))
    assert "Total tasks: 3" in normalized


def test_plan_task_total_is_normalized_when_peer_bullets_expand_to_eleven_tasks():
    plan = (
        "## Requirements\n- AC-1: Implement the requested change.\n"
        "## Implementation steps\n"
        "Total tasks: 3\n"
        "1. Update the first component. Covers: AC-1.\n"
        "  - First focused change.\n"
        "  - Second focused change.\n"
        "  - Third focused change.\n"
        "  - Fourth focused change.\n"
        "  - Fifth focused change.\n"
        "2. Update the second component. Covers: AC-1.\n"
        "  - Sixth focused change.\n"
        "  - Seventh focused change.\n"
        "  - Eighth focused change.\n"
        "3. Add tests. Covers: AC-1.\n"
        "  - Ninth focused change.\n"
        "  - Tenth focused change.\n"
        "  - Eleventh focused change.\n"
        "## Tests\nRun the regression test for AC-1.\n"
        "<!-- PLAN COMPLETE -->"
    )

    normalized = workflow._validate_plan(plan)

    assert len(workflow._implementation_tasks(normalized)) == 11
    assert "Total tasks: 11" in normalized


def test_plan_requires_each_criterion_in_a_task_and_regression_test():
    plan = (
        "## Requirements\n- AC-1: Update the configuration.\n"
        "- AC-2: Document the configuration.\n"
        "## Implementation steps\nTotal tasks: 1\n"
        "1. Update config and docs. Covers: AC-1, AC-2.\n"
        "## Tests\nRun focused checks for AC-1 and AC-2.\n"
        "<!-- PLAN COMPLETE -->"
    )

    assert workflow._validate_plan(plan)
    with pytest.raises(ValueError, match="AC-2 is not covered by an implementation task"):
        workflow._validate_plan(plan.replace("Covers: AC-1, AC-2", "Covers: AC-1"))
    with pytest.raises(ValueError, match="AC-2 is not covered by a regression test"):
        workflow._validate_plan(plan.replace("for AC-1 and AC-2", "for AC-1"))


def test_judge_cannot_approve_unmet_criteria_or_leave_unmet_criteria_uncovered():
    approved_with_gap = json.loads(
        _judge_response(
            True,
            requirement_ids=("AC-1", "AC-2"),
            unmet_ids=("AC-2",),
        )
    )
    with pytest.raises(ValueError, match="cannot approve"):
        workflow._validate_judge_decision(approved_with_gap, ["AC-1", "AC-2"])

    rejected_with_missing_finding = json.loads(
        _judge_response(
            False,
            requirement_ids=("AC-1", "AC-2"),
            unmet_ids=("AC-1", "AC-2"),
        )
    )
    rejected_with_missing_finding["findings"].pop()
    with pytest.raises(ValueError, match="Every unmet requirement"):
        workflow._validate_judge_decision(
            rejected_with_missing_finding, ["AC-1", "AC-2"]
        )


def test_judge_completeness_score_is_percentage_of_met_criteria():
    decision = {
        "requirement_checks": [
            {"id": "AC-1", "status": "met"},
            {"id": "AC-2", "status": "met"},
            {"id": "AC-3", "status": "unmet"},
        ]
    }

    assert workflow._judge_completeness_score(decision) == 67


def test_missing_patch_feedback_tells_junior_to_return_a_diff(tmp_path):
    feedback = workflow._apply_execution_patch(
        "I updated the requested files.",
        tmp_path,
        logging.LoggerAdapter(logging.getLogger(__name__), {}),
        1,
        "Implementation step 1",
        1,
    )

    assert feedback is not None
    assert "no diff --git header" in feedback
    assert "complete unified diff" in feedback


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


def test_repository_context_includes_env_template_unchanged_but_excludes_env(tmp_path):
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    env_example = tmp_path / ".env.example"
    env_example_content = (
        "ANTHROPIC_API_KEY=your-anthropic-api-key\n"
        "LANGSMITH_API_KEY=your-langsmith-api-key\n"
        "LANGSMITH_TRACING=false\n"
    )
    env_example.write_text(env_example_content, encoding="utf-8")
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
    assert env_example_content in context
    assert "private-local-value" not in context
    assert "--- .env ---" not in context


def test_execution_review_context_reads_referenced_files_and_excludes_secrets(
    tmp_path,
):
    source_directory = tmp_path / "src"
    source_directory.mkdir()
    referenced_file = source_directory / "config.py"
    referenced_file.write_text("setting = True\n", encoding="utf-8")
    changed_file = tmp_path / "changed.py"
    changed_file.write_text("result = 1\n", encoding="utf-8")
    unrelated_file = tmp_path / "unrelated.py"
    unrelated_file.write_text("unrelated = True\n", encoding="utf-8")
    (tmp_path / ".env").write_text(
        "API_KEY=private-local-value\n", encoding="utf-8"
    )
    diff = "diff --git a/changed.py b/changed.py\n"

    context = workflow._execution_review_context(
        tmp_path,
        "Inspect `src/config.py` and `.env`.",
        diff,
        logging.LoggerAdapter(logging.getLogger(__name__), {}),
    )

    assert "--- src/config.py ---\nsetting = True" in context
    assert "--- changed.py ---\nresult = 1" in context
    assert "unrelated.py" not in context
    assert "private-local-value" not in context


@pytest.mark.parametrize("response", ["not json", "[]", "null"])
def test_parse_json_rejects_invalid_or_non_object_responses(response):
    with pytest.raises(ValueError):
        _parse_json(response)
