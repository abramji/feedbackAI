"""Logging helpers for issue-scoped agent activity."""

from __future__ import annotations

import logging


class _IssueLoggerAdapter(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        return f"{self.extra['issue_prefix']} {msg}", kwargs


def get_issue_logger(
    name: str, repository: str, number: int
) -> logging.LoggerAdapter:
    """Create a logger that prefixes messages with the issue identity."""
    return _IssueLoggerAdapter(
        logging.getLogger(name),
        {"issue_prefix": f"[{repository}#{number}]"},
    )
