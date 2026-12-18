"""Tests for passive Memory hygiene and cached Update available notices in `hook session-start`."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from exomind.cli import main as cli_main
from exomind.continuity import (
    HYGIENE_LAST_SESSION_MAX_CARDS,
    HYGIENE_LAST_SESSION_MAX_CHARS,
    close_thread,
    compact_workspace,
    measure_continuity_hygiene,
    upsert_last_session_card,
    upsert_thread,
)
from exomind.hooks import run_session_end, run_session_start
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


def test_compact_workspace_enforces_char_budget_and_clears_hygiene_notice(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)

    # Insert 5 verbose cards (~800 chars each, total > 3,500 chars)
    long_detail = "Detailed architectural verification and benchmark telemetry notes. " * 11
    for i in range(5):
        upsert_last_session_card(
            ws,
            f"Verbose session {i}: {long_detail}",
            session_id=f"verbose-{i}",
            decisions=[f"Decision {i}: maintain strict char budget across continuity files."],
        )

    ls_before = ws.last_session_path.read_text(encoding="utf-8")
    assert len(ls_before) > 3500

    res_before = run_session_start(ws, budget=1000)
    assert res_before["hygiene_notice"] is not None
    assert "Last-Session.md" in res_before["hygiene"]["over_limit"]

    # Compact with keep=5 must still trim oldest cards to stay <= HYGIENE_LAST_SESSION_MAX_CHARS
    comp = compact_workspace(ws, keep=HYGIENE_LAST_SESSION_MAX_CARDS)
    assert comp["archived_count"] >= 1
    assert comp["kept_count"] >= 1
    assert comp["archive_path"] is not None
    assert Path(comp["archive_path"]).exists()

    ls_after = ws.last_session_path.read_text(encoding="utf-8")
    assert len(ls_after) <= HYGIENE_LAST_SESSION_MAX_CHARS
    assert "_Archived " in ls_after

    res_after = run_session_start(ws, budget=1000)
    assert res_after["hygiene_notice"] is None
    assert res_after["hygiene"]["over_limit"] == []

    # Even if a single newest card exceeds HYGIENE_LAST_SESSION_MAX_CHARS, compacting cannot shrink it further
    ws_single = _init_ws(tmp_path / "single")
    upsert_last_session_card(ws_single, "Huge single card: " + ("x" * 3400), session_id="huge-1")
    hyg_single = measure_continuity_hygiene(ws_single)
    assert hyg_single["last_session_cards"] == 1
    assert hyg_single["notice"] is None


def test_session_end_auto_compacts_last_session_and_prevents_hygiene_bloat(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)

    for i in range(7):
        res = run_session_end(
            ws,
            summary=f"Completed milestone {i} with full integration coverage and verified runtime metrics.",
            session_id=f"auto-sess-{i}",
            decisions=[f"Keep automated continuity check {i} enabled."],
            files=[f"src/module_{i}.py"],
        )
        assert "auto_compact" in res

    ls_text = ws.last_session_path.read_text(encoding="utf-8")
    assert len(ls_text) <= HYGIENE_LAST_SESSION_MAX_CHARS

    hyg = measure_continuity_hygiene(ws)
    assert hyg["last_session_cards"] <= HYGIENE_LAST_SESSION_MAX_CARDS
    assert hyg["last_session_chars"] <= HYGIENE_LAST_SESSION_MAX_CHARS

    archive_files = list(ws.archive_dir.glob("Last-Session-*.md"))
    assert len(archive_files) == 1
    arch_text = archive_files[0].read_text(encoding="utf-8")
    assert "Completed milestone 0" in arch_text
    assert "Completed milestone 1" in arch_text
    assert "_Archived " not in arch_text

    start_res = run_session_start(ws, budget=1000)
    assert start_res["hygiene_notice"] is None
    assert "Memory hygiene:" not in start_res["context_block"]


def test_closed_threads_hygiene_measurement_and_idempotent_archival(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)

    for i in range(4):
        upsert_thread(
            ws,
            f"Thread {i}",
            "Detailed implementation state for subsystem migration and validation. " * 4,
            owner="dev",
            next_step="Finalize rollout",
        )

    before_close = measure_continuity_hygiene(ws)
    close_thread(ws, "Thread 0", note="Shipped to production")
    close_thread(ws, "Thread 1", note="Verified telemetry")
    after_close = measure_continuity_hygiene(ws)

    # Closing threads immediately reduces active/open threads_chars
    assert after_close["open_threads_count"] == 2
    assert after_close["threads_chars"] < before_close["threads_chars"]

    # Also add a plain closed bullet and archival pointer lines under ## Closed Threads
    current_threads = ws.threads_path.read_text(encoding="utf-8")
    ws.threads_path.write_text(
        current_threads.rstrip()
        + "\n\n- Plain legacy closed item\n- Legacy pointer: `archive/Threads-2025-12.md`\n",
        encoding="utf-8",
    )

    comp1 = compact_workspace(ws, keep=HYGIENE_LAST_SESSION_MAX_CARDS)
    assert comp1["archived_closed_threads"] == 3
    assert comp1["threads_archive_path"] is not None
    threads_arch = Path(comp1["threads_archive_path"])
    assert threads_arch.exists()

    arch_text = threads_arch.read_text(encoding="utf-8")
    assert "### Thread 0" in arch_text
    assert "### Thread 1" in arch_text
    assert "- Plain legacy closed item" in arch_text
    assert "Legacy pointer:" not in arch_text

    updated_threads = ws.threads_path.read_text(encoding="utf-8")
    assert "### Thread 2" in updated_threads
    assert "### Thread 3" in updated_threads
    assert "### Thread 0" not in updated_threads
    assert "- Plain legacy closed item" not in updated_threads
    assert "- Legacy pointer: `archive/Threads-2025-12.md`" in updated_threads
    assert "_Archived closed threads to `archive/" in updated_threads

    # Repeated compaction must be strictly idempotent (must not re-archive pointer or footer)
    comp2 = compact_workspace(ws, keep=HYGIENE_LAST_SESSION_MAX_CARDS)
    assert comp2["archived_closed_threads"] == 0
    assert comp2["threads_archive_path"] is None
    assert threads_arch.read_text(encoding="utf-8") == arch_text
    assert ws.threads_path.read_text(encoding="utf-8") == updated_threads

    # CLI compact output surfaces closed thread archival when items are archived
    close_thread(ws, "Thread 2", note="Closed for CLI check")
    cli_out: list[str] = []
    rc = cli_main(["compact", "--dir", str(tmp_path)], output_fn=cli_out.append)
    assert rc == 0
    assert "archived_closed_threads=1" in "\n".join(cli_out)
