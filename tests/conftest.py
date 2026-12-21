"""Shared test isolation.

The suite is often run from inside an agent harness (Claude Code, Codex, ...). Those export a live
session id (EXOMIND_SESSION_ID via the session-start hook) that would otherwise bind every CLI closeout in
the tests to the developer's real session, so tests behaved differently in an agent shell than in CI.
"""

from __future__ import annotations

import pytest

_HARNESS_ENV = (
    "EXOMIND_SESSION_ID",
    "EXOMIND_UPDATE_DETACH",
    "EXOMIND_DIR",
    "EXOMIND_BRIDGE_SKIP",
    "EXOMIND_JEV_ENABLED",
)


@pytest.fixture(autouse=True)
def _isolate_harness_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _HARNESS_ENV:
        monkeypatch.delenv(name, raising=False)
