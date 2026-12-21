"""Tests for ExoMind v0.4.0 self-update, schema migration, SHA-256 backup snapshots, and safe rollback."""

from __future__ import annotations

import hashlib
import io
import json
import os
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from exomind import __version__
from exomind.cli import main as cli_main
from exomind.hooks import install_agent_hooks
from exomind.onboarding import ExoMindProfile, init_exomind_workspace
from exomind.updater import (
    CURRENT_SCHEMA_VERSION,
    check_pypi_update,
    compare_versions,
    create_backup_snapshot,
    dismiss_update_version,
    get_cached_update_status,
    is_editable_install,
    list_backups,
    migrate_workspace,
    read_version_state,
    run_rollback,
    run_update,
    version_file_path,
    write_version_state,
)


def _make_workspace(tmp_path: Path, *, project: str = "SafeApp") -> Any:
    profile = ExoMindProfile(
        language="en",
        user_name="Dev",
        project_name=project,
        goals=["Ship v0.4.0"],
        rules=["Always use PostgreSQL in production."],
    )
    return init_exomind_workspace(tmp_path, profile)


def _snapshot_sanctuary_hashes(ws_dir: Path) -> dict[str, str]:
    sanctuary_files: dict[str, str] = {}
    for p in sorted(ws_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ws_dir).as_posix()
        if rel in ("profile.yaml", "memory.sqlite", "memory.sqlite-wal", "memory.sqlite-shm"):
            continue
        sanctuary_files[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return sanctuary_files


class _FakeHTTPResponse(io.BytesIO):
    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def test_semver_comparison() -> None:
    assert compare_versions("0.4.0", "0.3.1") == 1
    assert compare_versions("0.4.0", "0.4.0") == 0
    assert compare_versions("0.4.0rc1", "0.4.0") == -1
    assert compare_versions("0.4.0a1", "0.4.0rc1") == -1
    assert compare_versions("0.4.1", "0.4.0") == 1
    assert compare_versions("1.0.0", "0.9.9") == 1


def test_init_creates_version_json_and_legacy_inference(tmp_path: Path) -> None:
    _make_workspace(tmp_path)
    vpath = version_file_path(tmp_path)
    assert vpath.exists()
    state = read_version_state(tmp_path)
    assert state["schema_version"] == CURRENT_SCHEMA_VERSION
    assert state["package_version"] == __version__
    assert state["migration_in_progress"] is False

    # Legacy v0.3.x inference when version.json is missing
    vpath.unlink()
    legacy = read_version_state(tmp_path)
    assert legacy["schema_version"] == 1
    assert legacy["package_version"] == "0.3.x"
    assert legacy.get("legacy_inferred") is True


def test_pypi_check_24h_ttl_cache_and_offline_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXOMIND_NO_UPDATE_CHECK", raising=False)
    _make_workspace(tmp_path)

    fake_body = json.dumps({"info": {"version": "0.9.0"}}).encode("utf-8")
    calls = 0

    def _fake_urlopen(req: Any, timeout: float = 2.0) -> _FakeHTTPResponse:
        nonlocal calls
        calls += 1
        return _FakeHTTPResponse(fake_body)

    t0 = datetime(2026, 4, 15, 12, 0, tzinfo=timezone.utc)
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        res1 = check_pypi_update(tmp_path, force=False, now_dt=t0)
        assert res1["status"] == "available"
        assert res1["latest_version"] == "0.9.0"
        assert res1["cached"] is False
        assert calls == 1

        # Within 24h TTL -> cache hit, ZERO network call
        res2 = check_pypi_update(tmp_path, force=False, now_dt=t0 + timedelta(hours=12))
        assert res2["status"] == "available"
        assert res2["cached"] is True
        assert calls == 1

        # After 24h TTL -> cache miss
        res3 = check_pypi_update(tmp_path, force=False, now_dt=t0 + timedelta(hours=25))
        assert res3["cached"] is False
        assert calls == 2

    # Offline / network failure must return "unavailable" and NEVER crash or claim up_to_date
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
        res_off = check_pypi_update(tmp_path, force=True)
        # v0.7.5: offline falls back to a cached "available" (never to "up to date")
        assert res_off["status"] in ("unavailable", "available") and res_off["status"] != "up_to_date"
        if res_off["status"] == "available":
            assert res_off["cached"] is True
        assert res_off["error"] is not None
        assert res_off["status"] != "up_to_date"


def test_update_check_opt_out_and_dismiss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _make_workspace(tmp_path)
    state = read_version_state(tmp_path)
    state["update_check"]["latest_version"] = "0.9.0"
    write_version_state(tmp_path, state)

    monkeypatch.delenv("EXOMIND_NO_UPDATE_CHECK", raising=False)
    st1 = get_cached_update_status(tmp_path)
    assert st1["status"] == "available"
    assert "0.9.0" in (st1["notice"] or "")

    # Dismiss suppresses notice
    dismiss_update_version(tmp_path, "0.9.0")
    st2 = get_cached_update_status(tmp_path)
    assert st2["status"] == "dismissed"
    assert st2["notice"] is None

    # Env opt-out disables both cached and network checks
    monkeypatch.setenv("EXOMIND_NO_UPDATE_CHECK", "1")
    st3 = get_cached_update_status(tmp_path)
    assert st3["status"] == "disabled"
    st4 = check_pypi_update(tmp_path, force=True)
    assert st4["status"] == "disabled"


def test_migration_backup_rollback_preserves_user_sanctuary_and_user_blocks(tmp_path: Path) -> None:
    """User-authored memory files MUST remain byte-identical across update/migration AND rollback."""
    ws = _make_workspace(tmp_path)
    # Seed rich user data across all sanctuary paths
    ws.remember("Stripe webhook uses 72h idempotency keys.")
    (ws.workspace_dir / "Core.md").write_text("# Custom User Core\nNever touch this!\n", encoding="utf-8")
    (ws.workspace_dir / "Last-Session.md").write_text(
        "# Last Sessions\n\n## 2026-04-10 10:00 · Auth · auth\n\n- **Summary:** Hand-edited summary.\n",
        encoding="utf-8",
    )
    (ws.workspace_dir / "Threads.md").write_text(
        "# Threads\n\n## Open Threads\n\n### Auth\n- **Meta:** status=open, updated=2026-04-10\n- **State:** In progress\n\n## Closed Threads\n",
        encoding="utf-8",
    )
    (ws.workspace_dir / "Journal.md").write_text("# Journal\n- **2026-04-10:** Milestone!\n", encoding="utf-8")
    (ws.daily_dir / "2026-04-10.md").write_text("# Daily\n- Entry\n", encoding="utf-8")
    (ws.knowledge_concepts_dir / "auth.md").write_text("# Auth Concept\nDetails.\n", encoding="utf-8")
    (ws.receipts_dir / "2026-04-10_1000_auth.md").write_text("# Receipt\n", encoding="utf-8")

    # Install hooks with custom user text outside managed markers
    (tmp_path / "CLAUDE.md").write_text("# My Repo Rules\nKeep this header!\n", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("# My Agent Instructions\nCustom footer below.\n", encoding="utf-8")
    install_agent_hooks(tmp_path, agent="claude", mcp=True)
    install_agent_hooks(tmp_path, agent="codex", mcp=True)

    # Simulate legacy v0.3.1 schema v1 workspace
    version_file_path(tmp_path).unlink()
    before_sanctuary = _snapshot_sanctuary_hashes(ws.workspace_dir)

    mig = migrate_workspace(tmp_path)
    assert mig["status"] == "migrated"
    assert mig["from_schema_version"] == 1
    assert mig["to_schema_version"] == CURRENT_SCHEMA_VERSION
    assert "claude" in mig["installed_agents"]
    assert "codex" in mig["installed_agents"]
    assert ".mcp.json" in mig["mcp_targets"]

    # User sanctuary files are byte-identical after migration
    after_mig_sanctuary = _snapshot_sanctuary_hashes(ws.workspace_dir)
    assert after_mig_sanctuary == before_sanctuary

    # User text outside managed blocks is preserved
    claude_txt = (tmp_path / "CLAUDE.md").read_text(encoding="utf-8")
    assert "Keep this header!" in claude_txt
    assert "<!-- exomind:hooks:start -->" in claude_txt
    assert "exomind thread close" in claude_txt

    # Modify a managed config and then roll back
    (tmp_path / "CLAUDE.md").write_text("CORRUPTED MANAGED CONFIG\n", encoding="utf-8")
    backups = list_backups(tmp_path)
    assert len(backups) == 1
    assert backups[0]["backup_id"] == mig["backup_id"]

    rb = run_rollback(tmp_path, backup_id=mig["backup_id"])
    assert rb["restored_count"] >= 2
    assert "Keep this header!" in (tmp_path / "CLAUDE.md").read_text(encoding="utf-8")

    # User sanctuary files are STILL byte-identical after rollback
    after_rb_sanctuary = _snapshot_sanctuary_hashes(ws.workspace_dir)
    assert after_rb_sanctuary == before_sanctuary


def test_rollback_detects_checksum_tampering(tmp_path: Path) -> None:
    _make_workspace(tmp_path)
    install_agent_hooks(tmp_path, agent="codex", mcp=False)
    snap = create_backup_snapshot(
        tmp_path,
        from_package_version="0.3.1",
        from_schema_version=1,
    )
    # Tamper with backed-up AGENTS.md
    bak_agents = Path(snap["path"]) / "agent_configs" / "AGENTS.md"
    bak_agents.write_text("TAMPERED", encoding="utf-8")

    with pytest.raises(ValueError, match="Checksum mismatch"):
        run_rollback(tmp_path, backup_id=snap["backup_id"])


def test_cli_update_and_rollback_editable_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXOMIND_NO_UPDATE_CHECK", raising=False)
    _make_workspace(tmp_path)
    version_file_path(tmp_path).unlink()

    fake_body = json.dumps({"info": {"version": "0.9.0"}}).encode("utf-8")
    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(fake_body)):
        out_check: list[str] = []
        rc = cli_main(["update", "--check", "--dir", str(tmp_path), "--json"], output_fn=out_check.append)
        assert rc == 0
        payload = json.loads("\n".join(out_check))
        assert payload["status"] == "available"
        assert payload["schema_drift"] is True

        # Editable install skips pip install and still runs schema migration
        assert is_editable_install() is True
        out_upd: list[str] = []
        rc2 = cli_main(["update", "--yes", "--dir", str(tmp_path), "--json"], output_fn=out_upd.append)
        assert rc2 == 0
        upd_payload = json.loads("\n".join(out_upd))
        assert upd_payload["package_upgraded"] is False
        assert upd_payload["status"] == "updated"
        assert upd_payload["schema_drift"] is False
        assert any("Editable install" in n for n in upd_payload["notes"])

    # Dismiss via CLI
    out_dis: list[str] = []
    assert cli_main(["update", "--dismiss", "0.9.0", "--dir", str(tmp_path), "--json"], output_fn=out_dis.append) == 0
    assert json.loads("\n".join(out_dis))["dismissed_version"] == "0.9.0"

    # Rollback --list via CLI
    out_rb: list[str] = []
    assert cli_main(["rollback", "--list", "--dir", str(tmp_path), "--json"], output_fn=out_rb.append) == 0
    rb_list = json.loads("\n".join(out_rb))
    assert rb_list["count"] >= 1


def test_updater_edge_cases_non_editable_upgrade_rollback_and_prune(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EXOMIND_NO_UPDATE_CHECK", raising=False)
    _make_workspace(tmp_path)
    install_agent_hooks(tmp_path, agent="claude", mcp=True)
    install_agent_hooks(tmp_path, agent="cursor", mcp=True)
    install_agent_hooks(tmp_path, agent="codex", mcp=True)

    # Human output for check, rollback --list, rollback restore, dismiss
    out: list[str] = []
    fake_same = json.dumps({"info": {"version": __version__}}).encode("utf-8")
    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(fake_same)):
        assert cli_main(["update", "--check", "--dir", str(tmp_path)], output_fn=out.append) == 0
    assert "up_to_date" in "\n".join(out)

    # Ahead version check (local dev build > PyPI)
    fake_old = json.dumps({"info": {"version": "0.1.0"}}).encode("utf-8")
    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(fake_old)):
        res_ahead = check_pypi_update(tmp_path, force=True)
        assert res_ahead["status"] == "ahead"
        cached_ahead = get_cached_update_status(tmp_path)
        assert cached_ahead["status"] == "ahead"

    # Expire cache so next run_update fetches 0.9.9
    st_exp = read_version_state(tmp_path)
    st_exp["update_check"]["checked_at_utc"] = None
    write_version_state(tmp_path, st_exp)

    # Non-editable install: non-TTY without --yes returns confirmation_required
    fake_new = json.dumps({"info": {"version": "0.9.9"}}).encode("utf-8")
    with (
        patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(fake_new)),
        patch("exomind.updater.is_editable_install", return_value=False),
    ):
        res_confirm = run_update(tmp_path, check_only=False, yes=False, is_tty=False)
        assert res_confirm["status"] == "confirmation_required"

        # Interactive TTY cancel
        res_cancel = run_update(tmp_path, check_only=False, yes=False, is_tty=True, input_fn=lambda _: "n")
        assert res_cancel["status"] == "cancelled"

        # --yes runs pip upgrade + migrate-only subprocess
        class _OKProc:
            returncode = 0
            stdout = "ok"
            stderr = ""

        def _ok_run(cmd, **kw):
            proc = _OKProc()
            if "importlib.metadata" in " ".join(cmd):  # v0.7.4 fresh-process version verification
                proc.stdout = "0.9.9\n"
            return proc

        with patch("subprocess.run", side_effect=_ok_run) as mock_run:
            res_yes = run_update(tmp_path, check_only=False, yes=True)
            assert res_yes["status"] == "updated"
            assert res_yes["package_upgraded"] is True
            assert mock_run.call_count == 3  # pinned pip install + version verify + migrate-only

        # pip failure returns status=failed
        class _FailProc:
            returncode = 1
            stdout = ""
            stderr = "pip error"

        with patch("subprocess.run", return_value=_FailProc()):
            res_fail = run_update(tmp_path, check_only=False, yes=True)
            assert res_fail["status"] == "failed"

    # --migrate-only CLI path
    out_mo: list[str] = []
    assert cli_main(["update", "--migrate-only", "--dir", str(tmp_path)], output_fn=out_mo.append) == 0
    assert "Migrated workspace schema" in "\n".join(out_mo)

    # Active migration lock held by current PID refuses concurrent migration
    from exomind.updater import _is_sanctuary_relpath, migration_lock_path

    assert _is_sanctuary_relpath(".exomind/safeapp/Rules.md") is True
    assert _is_sanctuary_relpath(".exomind/safeapp/cards/c1.md") is True
    assert _is_sanctuary_relpath(".claude/settings.json") is False

    lpath = migration_lock_path(tmp_path)
    lpath.write_text(json.dumps({"pid": os.getpid(), "started_at_utc": "2026-04-15T10:00:00Z"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Active migration lock"):
        migrate_workspace(tmp_path)
    lpath.unlink()

    # Migration error rolls back managed configs cleanly and clears lock
    with patch("exomind.doctor.sync_workspace", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            migrate_workspace(tmp_path)
    assert not lpath.exists()
    assert read_version_state(tmp_path)["migration_in_progress"] is False

    # Human rollback --list and rollback restore
    out_rbl: list[str] = []
    assert cli_main(["rollback", "--list", "--dir", str(tmp_path)], output_fn=out_rbl.append) == 0
    assert "ExoMind Backups" in "\n".join(out_rbl)

    out_rb_do: list[str] = []
    assert cli_main(["rollback", "--dir", str(tmp_path)], output_fn=out_rb_do.append) == 0
    assert "Restored" in "\n".join(out_rb_do)

    # Invalid backup_id returns exit code 1
    out_rb_err: list[str] = []
    assert cli_main(["rollback", "--to", "does-not-exist", "--dir", str(tmp_path)], output_fn=out_rb_err.append) == 1

    # Retention cap prunes backups beyond 10
    for i in range(12):
        create_backup_snapshot(
            tmp_path,
            from_package_version="0.3.1",
            from_schema_version=1,
            now_dt=datetime(2026, 4, 1, 10, 0, i, tzinfo=timezone.utc),
        )
    assert len(list_backups(tmp_path)) == 10

    # Unmatched markers in CLAUDE.md aborts migration cleanly
    (tmp_path / "CLAUDE.md").write_text("<!-- exomind:hooks:start -->\nunclosed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unmatched"):
        migrate_workspace(tmp_path)

