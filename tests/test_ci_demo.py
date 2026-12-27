"""Deliberately failing test: shows that CI reports a failure and blocks the merge."""

from __future__ import annotations

from src.constants import ACTIVITY_NAMES


def test_ci_demo_fails_on_purpose() -> None:
    assert ACTIVITY_NAMES[1] == "running", "deliberate failure to demonstrate a red CI run"
