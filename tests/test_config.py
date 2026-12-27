"""Focused tests for environment-value validation."""

import pytest

from src.config import _positive_integer


def test_positive_integer_uses_default_when_unset(monkeypatch):
    monkeypatch.delenv("AGENT_TEST_INTEGER", raising=False)

    assert _positive_integer("AGENT_TEST_INTEGER", 12) == 12


@pytest.mark.parametrize("value", ["0", "-1", "not-a-number"])
def test_positive_integer_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("AGENT_TEST_INTEGER", value)

    with pytest.raises(ValueError, match="AGENT_TEST_INTEGER"):
        _positive_integer("AGENT_TEST_INTEGER", 12)
