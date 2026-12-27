"""Small GitHub REST client for polling and updating assigned issues."""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import quote

import requests

from src.logging_utils import get_issue_logger

logger = logging.getLogger(__name__)


class GitHubClient:
    """Authenticated client for the GitHub issue and label APIs."""

    api_url = "https://api.github.com"
    claim_label = "agent:in-progress"
    managed_labels = (
        claim_label,
        "agent:completed",
        "agent:duplicate",
        "agent:blocked",
        "agent:needs-review",
    )

    def __init__(self, token: str) -> None:
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": "2022-11-28",
            }
        )

    def _request(
        self, method: str, endpoint: str, **kwargs: Any
    ) -> requests.Response:
        response = self._session.request(
            method,
            f"{self.api_url}{endpoint}",
            timeout=30,
            **kwargs,
        )
        response.raise_for_status()
        return response

    def find_assigned_issues(self, assignee: str) -> list[dict[str, Any]]:
        """Return open issues assigned to a login, excluding PRs and agent-owned work."""
        exclusions = " ".join(f"-label:{label}" for label in self.managed_labels)
        query = f"is:issue is:open assignee:{assignee} {exclusions}"
        issues: list[dict[str, Any]] = []

        logger.info("Searching open issues assigned to %s.", assignee)
        for page in range(1, 11):
            response = self._request(
                "GET",
                "/search/issues",
                params={"q": query, "per_page": 100, "page": page},
            )
            page_items = response.json().get("items", [])
            issue_numbers = [
                str(item["number"])
                for item in page_items
                if isinstance(item, dict)
                and isinstance(item.get("number"), int)
                and not isinstance(item["number"], bool)
            ]
            logger.info(
                "GitHub search page %d returned %d issue(s): %s",
                page,
                len(page_items),
                ", ".join(issue_numbers) or "(none)",
            )
            for issue in page_items:
                repository_url = issue.get("repository_url", "")
                prefix = f"{self.api_url}/repos/"
                if not repository_url.startswith(prefix):
                    raise ValueError(
                        f"GitHub returned an invalid repository URL: {repository_url!r}."
                    )
                full_name = repository_url[len(prefix) :]
                if len(full_name.split("/")) != 2:
                    raise ValueError(
                        f"GitHub returned an invalid repository URL: {repository_url!r}."
                    )
                issue["repository"] = {"full_name": full_name}
                issues.append(issue)
            if len(page_items) < 100:
                break
        return issues

    def claim_issue(self, repository: str, number: int) -> None:
        """Apply a repository label so other poller runs skip the claimed issue."""
        issue_logger = get_issue_logger(__name__, repository, number)
        issue_logger.info("Applying the in-progress label.")
        self._ensure_label(repository, self.claim_label, "0075ca")
        self._request(
            "POST",
            f"/repos/{repository}/issues/{number}/labels",
            json={"labels": [self.claim_label]},
        )
        issue_logger.info("In-progress label applied.")

    def release_issue(self, repository: str, number: int) -> None:
        """Remove the in-progress label after an unexpected processing failure."""
        issue_logger = get_issue_logger(__name__, repository, number)
        issue_logger.info("Removing the in-progress label.")
        self._request(
            "DELETE",
            f"/repos/{repository}/issues/{number}/labels/"
            f"{quote(self.claim_label, safe='')}",
        )
        issue_logger.info("In-progress label removed.")

    def finish_issue(
        self,
        repository: str,
        number: int,
        label: str,
        comment: str,
        close_reason: str | None = None,
    ) -> None:
        """Comment on an issue, replace the claim label, and optionally close it."""
        issue_logger = get_issue_logger(__name__, repository, number)
        issue_logger.info("Recording GitHub outcome with label %s.", label)
        self._ensure_label(repository, label, "6f42c1")
        self._request(
            "POST",
            f"/repos/{repository}/issues/{number}/comments",
            json={"body": comment},
        )
        self._request(
            "POST",
            f"/repos/{repository}/issues/{number}/labels",
            json={"labels": [label]},
        )
        self.release_issue(repository, number)
        if close_reason:
            issue_logger.info("Closing issue with reason %s.", close_reason)
            self._request(
                "PATCH",
                f"/repos/{repository}/issues/{number}",
                json={"state": "closed", "state_reason": close_reason},
            )
        issue_logger.info("GitHub issue update completed.")

    def _ensure_label(self, repository: str, name: str, color: str) -> None:
        """Create an agent label when the repository does not already have it."""
        response = self._request(
            "GET", f"/repos/{repository}/labels", params={"per_page": 100}
        )
        if any(label.get("name") == name for label in response.json()):
            return
        self._request(
            "POST",
            f"/repos/{repository}/labels",
            json={"name": name, "color": color, "description": "Managed by the local issue agent"},
        )
