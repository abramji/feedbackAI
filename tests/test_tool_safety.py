"""Tests for tool trace inputs and isolation of cloned-repository test runs."""

import subprocess

import pytest

import src.workflow as workflow


def test_regression_environment_removes_credentials_and_tracing_variables():
    environment = {
        "PATH": "safe-path",
        "GIT_AUTHOR_NAME": "Agent",
        "LANGSMITH_API_KEY": "LANGSMITH_SENTINEL",
        "LANGCHAIN_TRACING_V2": "true",
        "GITHUB_TOKEN": "GITHUB_SENTINEL",
        "ANTHROPIC_API_KEY": "ANTHROPIC_SENTINEL",
        "AWS_SECRET_ACCESS_KEY": "AWS_SENTINEL",
        "SSH_AUTH_SOCK": "ssh-agent-socket",
        "GIT_CONFIG_VALUE_0": "AUTHORIZATION: basic GIT_CREDENTIAL_SENTINEL",
        "GIT_ASKPASS": "askpass-command",
        "DATABASE_URL": "postgres://user:DB_SENTINEL@db.example.invalid/app",
        "HTTPS_PROXY": "https://user:PROXY_SENTINEL@proxy.example.invalid",
    }

    filtered = workflow._regression_test_environment(environment)

    assert filtered == {"PATH": "safe-path", "GIT_AUTHOR_NAME": "Agent"}


def test_regression_subprocess_receives_filtered_environment(
    monkeypatch, tmp_path
):
    repository = tmp_path / "repository"
    (repository / "tests").mkdir(parents=True)
    monkeypatch.setenv("LANGSMITH_API_KEY", "LANGSMITH_SENTINEL")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("GITHUB_TOKEN", "GITHUB_SENTINEL")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ANTHROPIC_SENTINEL")
    captured = {}

    def fake_run(command, **kwargs):
        captured.update(command=command, environment=kwargs["env"])
        return subprocess.CompletedProcess(command, 0, stdout="tests passed", stderr="")

    monkeypatch.setattr(workflow.subprocess, "run", fake_run)

    result = workflow._run_regression_tests(repository)

    assert "passed" in result
    environment = captured["environment"]
    assert "LANGSMITH_API_KEY" not in environment
    assert "LANGCHAIN_TRACING_V2" not in environment
    assert "GITHUB_TOKEN" not in environment
    assert "ANTHROPIC_API_KEY" not in environment
    assert environment["PATH"]


def test_git_errors_do_not_include_configured_token(monkeypatch, tmp_path):
    token = "GITHUB_SENTINEL"

    def fake_run(command, **kwargs):
        assert kwargs["env"]["GIT_CONFIG_VALUE_0"].endswith(
            __import__("base64").b64encode(
                f"x-access-token:{token}".encode()
            ).decode()
        )
        return subprocess.CompletedProcess(
            command,
            1,
            stdout="",
            stderr=f"Authorization: basic {token}",
        )

    monkeypatch.setattr(workflow.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as error:
        workflow._run_git(["push", "origin", "branch"], tmp_path, token=token)

    assert token not in str(error.value)
