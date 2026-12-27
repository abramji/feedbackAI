"""Poll assigned GitHub issues and route them through the LangGraph workflow."""

from __future__ import annotations

import logging
import time

from src.config import Settings
from src.github_client import GitHubClient
from src.logging_utils import get_issue_logger
from src.workflow import process_issue

logger = logging.getLogger(__name__)


def main() -> None:
    """Poll GitHub continuously, processing each eligible issue once."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    settings = Settings.from_environment()
    github = GitHubClient(settings.github_token)
    logger.info(
        "Polling issues assigned to %s every %s minute(s).",
        settings.github_assignee,
        settings.poll_interval_minutes,
    )

    while True:
        try:
            logger.info("Polling GitHub for assigned issues.")
            issues = github.find_assigned_issues(settings.github_assignee)
            issue_refs = ", ".join(
                f"{issue['repository']['full_name']}#{issue['number']}"
                for issue in issues
            )
            logger.info(
                "Polling returned %d eligible issue(s): %s",
                len(issues),
                issue_refs or "(none)",
            )
            for issue in issues:
                repository = issue["repository"]["full_name"]
                number = issue["number"]
                issue_logger = get_issue_logger(__name__, repository, number)
                try:
                    issue_logger.info("Claiming issue.")
                    github.claim_issue(repository, number)
                    issue_logger.info("Claim acquired; starting issue workflow.")
                    process_issue(issue, settings, github)
                    issue_logger.info("Issue processing completed.")
                except Exception:
                    issue_logger.error("Issue processing failed.", exc_info=True)
                    try:
                        issue_logger.info("Releasing issue claim after failure.")
                        github.release_issue(repository, number)
                    except Exception:
                        issue_logger.error(
                            "Could not release the issue claim.", exc_info=True
                        )
        except Exception:
            logger.error("GitHub polling failed.", exc_info=True)

        time.sleep(settings.poll_interval_minutes * 60)


if __name__ == "__main__":
    main()
