"""Poll assigned GitHub issues and route them through the LangGraph workflow."""

from __future__ import annotations

import logging
import time

from src.config import Settings
from src.github_client import GitHubClient
from src.workflow import process_issue


def main() -> None:
    """Poll GitHub continuously, processing each eligible issue once."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    settings = Settings.from_environment()
    github = GitHubClient(settings.github_token)
    logging.info(
        "Polling issues assigned to %s every %s minute(s).",
        settings.github_assignee,
        settings.poll_interval_minutes,
    )

    while True:
        try:
            issues = github.find_assigned_issues(settings.github_assignee)
            logging.info(
                "Issues Pulled %s",
                issues
            )
            for issue in issues:
                repository = issue["repository"]["full_name"]
                number = issue["number"]
                try:
                    github.claim_issue(repository, number)
                    process_issue(issue, settings, github)
                    logging.info(
                        "Processing %s#%s completed successfully.", repository, number
                    )
                except Exception:
                    logging.exception(
                        "Could not process %s#%s.", repository, number
                    )
                    try:
                        github.release_issue(repository, number)
                    except Exception:
                        logging.exception(
                            "Could not release the claim for %s#%s.",
                            repository,
                            number,
                        )
        except Exception:
            logging.exception("GitHub polling failed.")

        time.sleep(settings.poll_interval_minutes * 60)


if __name__ == "__main__":
    main()
