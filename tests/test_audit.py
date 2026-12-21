"""Tests for strictly read-only truth audit (`exomind audit`)."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from exomind.audit import run_audit
from exomind.cli import main as cli_main
from exomind.continuity import record_receipt, upsert_last_session_card, upsert_thread
from exomind.onboarding import ExoMindProfile, init_exomind_workspace
from exomind.updater import version_file_path


def _init_ws(tmp_path: Path):
    profile = ExoMindProfile(
        language="en",
        user_name="Alex",
        project_name="AuditApp",
        rules=["Always use PostgreSQL in production."],
    )
    return init_exomind_workspace(tmp_path, profile)


def test_audit_is_strictly_read_only_and_clean(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    # Create an actual referenced file so refs are valid
    src_file = tmp_path / "src" / "app.py"
    src_file.parent.mkdir(parents=True, exist_ok=True)
    src_file.write_text("print('ok')\n", encoding="utf-8")

    now = datetime.now(timezone.utc)
    upsert_last_session_card(ws, "Built app entrypoint", refs=["src/app.py"], now_dt=now)
    record_receipt(ws, "Built app entrypoint", files=["src/app.py"], now_dt=now)
    upsert_thread(ws, "API", "Ready for launch", now_dt=now)

    # Snapshot all file mtimes & verify no WAL/SHM created
    before_mtimes = {p.relative_to(tmp_path).as_posix(): p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}

    rep = run_audit(ws, stale_days=14, no_git=True, now_dt=now)
    assert rep["status"] == "clean"
    assert rep["read_only"] is True
    assert rep["summary"]["errors"] == 0
    assert rep["summary"]["warnings"] == 0

    after_mtimes = {p.relative_to(tmp_path).as_posix(): p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    assert after_mtimes == before_mtimes

    # CLI exit code 0 when clean
    out: list[str] = []
    rc = cli_main(["audit", "--dir", str(tmp_path), "--no-git"], output_fn=out.append)
    assert rc == 0
    assert "CLEAN" in "\n".join(out)


def test_audit_detects_missing_refs_stale_threads_rule_drift_schema_and_stale_hooks(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    now = datetime(2026, 4, 15, 12, 0, tzinfo=timezone.utc)

    # 1. Missing file refs in Last-Session.md and receipt
    upsert_last_session_card(ws, "Refactored legacy parser", refs=["src/deleted_parser.py"], now_dt=now)
    record_receipt(ws, "Receipt with dead ref", files=["src/ghost_module.py"], now_dt=now)

    # 2. Stale open thread (>14d) + undated open thread
    upsert_thread(ws, "Legacy Migration", "Old state", now_dt=now - timedelta(days=25))
    ws.threads_path.write_text(
        ws.threads_path.read_text(encoding="utf-8")
        + "\n### Undated Topic\n- **Meta:** status=open\n- **State:** Missing date\n",
        encoding="utf-8",
    )
    # Put Undated Topic under Open Threads properly
    txt = ws.threads_path.read_text(encoding="utf-8")
    txt = txt.replace(
        "## Closed Threads",
        "### Undated Topic\n- **Meta:** status=open\n- **State:** Missing date\n\n## Closed Threads",
    )
    ws.threads_path.write_text(txt, encoding="utf-8")

    # 3. Rule <-> DB drift (edit Rules.md directly without sync)
    ws.rules_path.write_text(
        ws.rules_path.read_text(encoding="utf-8") + "- Unsynced manual rule in Markdown.\n",
        encoding="utf-8",
    )

    # 4. Schema drift (remove version.json)
    version_file_path(tmp_path).unlink()

    # 5. Stale hook command pointing to nonexistent venv python
    (tmp_path / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"exomind": {"command": "/nonexistent/venv/bin/python", "args": ["-m", "exomind", "mcp"]}}}),
        encoding="utf-8",
    )

    rep = run_audit(ws, stale_days=14, no_git=True, now_dt=now)
    codes = {f["code"] for f in rep["findings"]}
    assert rep["status"] == "findings"
    assert "missing_file_ref" in codes
    assert "stale_thread" in codes
    assert "undated_thread" in codes
    assert "rule_db_drift" in codes
    assert "schema_version_drift" in codes
    assert "stale_hook_command" in codes

    # CLI exit code 1 when findings exist + valid JSON contract
    out: list[str] = []
    rc = cli_main(["audit", "--dir", str(tmp_path), "--no-git", "--json"], output_fn=out.append)
    assert rc == 1
    data = json.loads("\n".join(out))
    assert data["read_only"] is True
    assert data["summary"]["errors"] >= 2
    assert data["summary"]["warnings"] >= 3


def test_audit_git_awareness_and_no_git_flag(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    # Initialize a temporary git repo
    proc = subprocess.run(["git", "init"], cwd=str(tmp_path), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return  # Skip gracefully if git is unavailable

    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(tmp_path), check=False)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(tmp_path), check=False)

    f_mod = tmp_path / "app.py"
    f_del = tmp_path / "old.py"
    f_mod.write_text("v1\n", encoding="utf-8")
    f_del.write_text("old\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py", "old.py"], cwd=str(tmp_path), check=False)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), capture_output=True, check=False)

    # Reference both in Last-Session, then modify app.py and delete old.py
    upsert_last_session_card(ws, "Touched app and old", refs=["app.py", "old.py"])
    f_mod.write_text("v2\n", encoding="utf-8")
    f_del.unlink()

    rep_git = run_audit(ws, no_git=False)
    assert rep_git["scanned"]["git_available"] is True
    codes_git = {f["code"] for f in rep_git["findings"]}
    assert "git_uncommitted_ref" in codes_git
    assert "git_deleted_ref" in codes_git

    rep_nogit = run_audit(ws, no_git=True)
    assert rep_nogit["scanned"]["git_available"] is False
    codes_nogit = {f["code"] for f in rep_nogit["findings"]}
    assert "git_uncommitted_ref" not in codes_nogit
    assert "git_deleted_ref" not in codes_nogit


def test_audit_edge_cases_sqlite_unreadable_migration_incomplete_and_cli_errors(tmp_path: Path) -> None:
    # No workspace -> CLI exit 2
    out_no: list[str] = []
    assert cli_main(["audit", "--dir", str(tmp_path)], output_fn=out_no.append) == 2

    ws = _init_ws(tmp_path)
    # Negative stale-days -> CLI exit 2
    out_neg: list[str] = []
    assert cli_main(["audit", "--stale-days", "-1", "--dir", str(tmp_path)], output_fn=out_neg.append) == 2

    # migration_in_progress=true -> error finding
    vpath = version_file_path(tmp_path)
    vdata = json.loads(vpath.read_text(encoding="utf-8"))
    vdata["migration_in_progress"] = True
    vpath.write_text(json.dumps(vdata), encoding="utf-8")

    # Missing memory.sqlite -> sqlite_unreadable
    ws.sqlite_path.unlink()

    out_human: list[str] = []
    rc = cli_main(["audit", "--dir", str(tmp_path), "--no-git"], output_fn=out_human.append)
    assert rc == 1
    text = "\n".join(out_human)
    assert "sqlite_unreadable" in text
    assert "migration_incomplete" in text



def test_audit_foreign_machine_paths_are_remapped_or_skipped_and_grouped(tmp_path: Path, monkeypatch) -> None:
    """v0.7.4: a vault synced between a Linux VPS and Windows must not flood doctor with foreign-OS paths."""
    import os

    ws = _init_ws(tmp_path)
    home = tmp_path / "home"
    (home / "Projects" / "repo").mkdir(parents=True)
    (home / "Projects" / "repo" / "real.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    now = datetime.now(timezone.utc)
    if os.name == "nt":
        foreign = ["/home/someone/Projects/repo/real.py", "/home/someone/Projects/elsewhere/gone.py"]
    else:
        foreign = ["C:\\Users\\Someone\\Projects\\repo\\real.py", "C:\\Users\\Someone\\Projects\\elsewhere\\gone.py"]
    record_receipt(ws, "Foreign paths only", files=foreign, now_dt=now)
    rep = run_audit(ws, stale_days=14, no_git=True, now_dt=now)
    assert not [f for f in rep["findings"] if f["code"] == "missing_file_ref"]

    record_receipt(ws, "Many dead native refs", files=[f"src/dead_{i}.py" for i in range(6)], now_dt=now)
    rep = run_audit(ws, stale_days=14, no_git=True, now_dt=now)
    dead = [f for f in rep["findings"] if f["code"] == "missing_file_ref"]
    assert len(dead) == 1 and "6 referenced files" in dead[0]["message"]
