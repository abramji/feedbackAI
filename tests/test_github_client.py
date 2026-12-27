"""Focused tests for normalizing GitHub issue search results."""

import pytest

from src.github_client import GitHubClient


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


def test_find_assigned_issues_adds_repository_name_from_search_result(monkeypatch):
    client = GitHubClient("token")
    issue = {
        "number": 7,
        "repository_url": "https://api.github.com/repos/owner/repo",
    }
    monkeypatch.setattr(
        client,
        "_request",
        lambda *args, **kwargs: FakeResponse({"items": [issue]}),
    )

    results = client.find_assigned_issues("assignee")

    assert results[0]["repository"]["full_name"] == "owner/repo"


def test_find_assigned_issues_rejects_invalid_repository_urls(monkeypatch):
    client = GitHubClient("token")
    monkeypatch.setattr(
        client,
        "_request",
        lambda *args, **kwargs: FakeResponse(
            {"items": [{"number": 7, "repository_url": "https://example.com/"}]}
        ),
    )

    with pytest.raises(ValueError, match="invalid repository URL"):
        client.find_assigned_issues("assignee")
