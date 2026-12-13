"""Tests for passive Memory hygiene and cached Update available notices in `hook session-start`."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from exomind.cli import main as cli_main
from exomind.continuity import upsert_last_session_card, upsert_thread
from exomind.hooks import run_session_start
from exomind.onboarding import ExoMindProfile, init_exomind_workspace
from exomind.updater import dismiss_update_version, read_version_state, write_version_state


def _init_ws(tmp_path: Path):
    profile = ExoMindProfile(
        language="en",
        user_name="Alex",
        project_name="SignalApp",
        rules=["Always use PostgreSQL in production.", "Never commit .env secrets."],
    )
    return init_exomind_workspace(tmp_path, profile)


def test_session_start_silent_when_within_limits_and_no_network_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EXOMIND_NO_UPDATE_CHECK", raising=False)
    ws = _init_ws(tmp_path)

    with patch("urllib.request.urlopen", side_effect=AssertionError("Network must NEVER be called in session-start!")):
        res = run_session_start(ws, budget=1000)

    assert res["hygiene_notice"] is None
    assert res["update_notice"] is None
    assert res["hygiene"]["over_limit"] == []
    assert "Memory hygiene:" not in res["context_block"]
    assert "Update available:" not in res["context_block"]
    assert "### Invariant Rules" in res["context_block"]
    assert "PostgreSQL" in res["context_block"]


def test_session_start_emits_hygiene_notice_when_last_session_or_threads_bloat(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)

    # Add 6 session cards (exceeds HYGIENE_LAST_SESSION_MAX_CARDS = 5)
    for i in range(6):
        upsert_last_session_card(ws, f"Completed sprint task number {i} with full tests.", session_id=f"sess-{i}")

    res1 = run_session_start(ws, budget=1000)
    assert res1["hygiene_notice"] is not None
    assert "Memory hygiene:" in res1["hygiene_notice"]
    assert "exomind compact" in res1["hygiene_notice"]
    assert "Last-Session.md" in res1["hygiene"]["over_limit"]
    assert "Memory hygiene:" in res1["context_block"]
    # Rules & Core must still be intact
    assert "PostgreSQL" in res1["context_block"]
    assert "Core Identity" in res1["context_block"]

    # Also exceed open threads threshold (> 10)
    for j in range(11):
        upsert_thread(ws, f"Topic {j}", f"Working on topic {j}")

    res2 = run_session_start(ws, budget=1000)
    assert "Last-Session.md" in res2["hygiene"]["over_limit"]
    assert "Threads.md" in res2["hygiene"]["over_limit"]
    assert "exomind thread close" in (res2["hygiene_notice"] or "")


def test_session_start_cached_update_notice_dismiss_and_env_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EXOMIND_NO_UPDATE_CHECK", raising=False)
    ws = _init_ws(tmp_path)

    state = read_version_state(tmp_path)
    state["update_check"]["latest_version"] = "0.9.5"
    write_version_state(tmp_path, state)

    # Strictly zero network calls!
    with patch("urllib.request.urlopen", side_effect=AssertionError("No network allowed!")):
        res = run_session_start(ws, budget=1000)
    assert res["update_notice"] is not None
    assert "Update available:" in res["update_notice"]
    assert "0.9.5" in res["update_notice"]
    assert res["update_notice"] in res["context_block"]

    # Budget == 0 omits notices cleanly
    res_zero = run_session_start(ws, budget=0)
    assert res_zero["update_notice"] is None
    assert res_zero["hygiene_notice"] is None

    # Dismiss suppresses notice
    dismiss_update_version(tmp_path, "0.9.5")
    res_dis = run_session_start(ws, budget=1000)
    assert res_dis["update_notice"] is None

    # Env opt-out suppresses notice even for undismissed version
    state = read_version_state(tmp_path)
    state["update_check"]["latest_version"] = "1.2.0"
    write_version_state(tmp_path, state)
    monkeypatch.setenv("EXOMIND_NO_UPDATE_CHECK", "1")
    res_env = run_session_start(ws, budget=1000)
    assert res_env["update_notice"] is None


def test_cli_session_start_json_exposes_hygiene_and_update_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EXOMIND_NO_UPDATE_CHECK", raising=False)
    _init_ws(tmp_path)
    out: list[str] = []
    rc = cli_main(["hook", "session-start", "--dir", str(tmp_path), "--json"], output_fn=out.append)
    assert rc == 0
    data = json.loads("\n".join(out))
    assert "hygiene_notice" in data
    assert "hygiene" in data
    assert "update_notice" in data
