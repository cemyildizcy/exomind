"""Workspace health diagnostics (`exomind doctor`) and two-way Markdown <-> SQLite sync (`exomind sync`)."""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cogmem.contracts import MemoryTier
from cogmem.storage.sqlite_fts import SQLiteFTSStore
from exomind.continuity import _split_session_cards
from exomind.hooks import detect_installed_hooks
from exomind.onboarding import (
    ExoMindWorkspace,
    _card_raw_rule_text,
    _is_card_active,
    _render_core_md,
    _render_goals_md,
    _render_journal_md,
    _render_knowledge_index_md,
    _render_last_session_md,
    _render_rules_md,
    _render_threads_md,
    _scaffold_obsidian_vault,
)


def _parse_rules_md_lines(rules_path: Path) -> list[str]:
    """Parse active `- ` bullet rules from Rules.md (stopping before `## Superseded Rules`)."""
    if not rules_path.exists():
        return []
    rules: list[str] = []
    for line in rules_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("## ") and ("superseded" in s.lower() or "geçersiz" in s.lower()):
            break
        if s.startswith("- "):
            item = s[2:].strip()
            if item:
                rules.append(item)
    return rules


def _check_sqlite_integrity(sqlite_path: Path) -> tuple[bool, str]:
    """Inspect SQLite integrity safely before opening WAL mode."""
    if not sqlite_path.exists():
        return False, "missing"
    try:
        with closing(sqlite3.connect(str(sqlite_path))) as conn:
            row = conn.execute("PRAGMA integrity_check;").fetchone()
            msg = str(row[0]) if row else "unknown"
            return msg.lower() == "ok", msg
    except Exception as exc:
        return False, f"error: {exc}"


def sync_workspace(ws: ExoMindWorkspace) -> dict[str, Any]:
    """Two-way Markdown <-> SQLite repair & synchronization (`exomind sync` / `exomind doctor --fix`).

    1. If ``memory.sqlite`` is missing or corrupt, backs up any corrupt file and rebuilds
       SQLite from ``cards/<project>/*.md``.
    2. Restores missing companion Markdown files and optional Obsidian config without
       overwriting user-edited files.
    3. Reconciles ``Rules.md`` <-> SQLite active ``RULE`` cards (honoring Markdown as Source
       of Truth when ``Rules.md`` exists, or restoring ``Rules.md`` from SQLite if missing).
    4. Rebuilds SQLite FTS5 index rows.
    """
    actions: list[str] = []
    sqlite_ok, sqlite_msg = _check_sqlite_integrity(ws.sqlite_path)
    rebuilt_from_cards = 0

    if not sqlite_ok:
        if ws.sqlite_path.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            backup = ws.workspace_dir / f"memory.sqlite.corrupt.{stamp}.bak"
            shutil.move(str(ws.sqlite_path), str(backup))
            for suffix in ("-wal", "-shm"):
                sidecar = Path(str(ws.sqlite_path) + suffix)
                if sidecar.exists():
                    sidecar.unlink()
            actions.append(f"Backed up corrupt SQLite ({sqlite_msg}) to {backup.name}")
        ws._sqlite_store = SQLiteFTSStore(ws.sqlite_path)
        md_cards = ws.markdown_store.load_dialogue_cards(ws.dialogue_id)
        for card in md_cards:
            ws.sqlite_store.upsert_card(card)
            rebuilt_from_cards += 1
        actions.append(f"Rebuilt SQLite store from {rebuilt_from_cards} Markdown card(s)")

    # Ensure required subdirectories exist
    for sub in ("cards", "daily", "knowledge/concepts", "receipts", "archive"):
        (ws.workspace_dir / sub).mkdir(parents=True, exist_ok=True)

    # Restore missing companion files without clobbering existing user files
    rules_was_missing = not ws.rules_path.exists()
    scaffold_map = [
        (ws.core_path, _render_core_md),
        (ws.goals_path, _render_goals_md),
        (ws.last_session_path, _render_last_session_md),
        (ws.threads_path, _render_threads_md),
        (ws.journal_path, _render_journal_md),
        (ws.knowledge_index_path, _render_knowledge_index_md),
    ]
    for path, renderer in scaffold_map:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(renderer(ws.profile), encoding="utf-8")
            actions.append(f"Restored missing {path.relative_to(ws.workspace_dir)}")

    if ws.profile.obsidian:
        obs_required = [
            ws.workspace_dir / ".obsidian" / "app.json",
            ws.workspace_dir / ".obsidian" / "graph.json",
            ws.dashboard_path,
        ]
        if any(not p.exists() for p in obs_required):
            _scaffold_obsidian_vault(ws.workspace_dir, ws.profile)
            actions.append("Restored missing Obsidian vault files")

    # Two-way Rules.md <-> SQLite reconciliation
    rules_added_to_db = 0
    rules_deactivated_in_db = 0
    if rules_was_missing:
        ws.sync_rules_files()
        actions.append("Restored missing Rules.md from active SQLite rules")
    else:
        md_rules = _parse_rules_md_lines(ws.rules_path)
        md_set = set(md_rules)
        all_db_rules = ws.sqlite_store.get_causal_cards(
            ws.dialogue_id, 1e12, 10**9, tiers=[MemoryTier.RULE]
        )
        active_db_rules = [c for c in all_db_rules if _is_card_active(c)]
        active_db_texts = {_card_raw_rule_text(c) for c in active_db_rules}

        # 1. Manual bullets added to Rules.md -> ingest into SQLite
        for text in md_rules:
            if text not in active_db_texts:
                ws.remember(text, speaker="user", force_rule=True, auto_supersede=False)
                rules_added_to_db += 1

        # 2. Bullets manually removed from Rules.md -> deactivate in SQLite cleanly
        for card in active_db_rules:
            raw_txt = _card_raw_rule_text(card)
            if raw_txt not in md_set:
                if card.rule_prop is not None:
                    card.rule_prop.active = False
                    card.rule_prop.superseded_by = "removed_in_rules_md"
                else:
                    card.metadata["archived"] = True
                    card.metadata["archived_reason"] = "removed_in_rules_md"
                ws.sqlite_store.upsert_card(card)
                ws.markdown_store.save_card(card)
                rules_deactivated_in_db += 1

        if rules_added_to_db or rules_deactivated_in_db:
            actions.append(
                f"Synced Rules.md -> SQLite (added={rules_added_to_db}, deactivated={rules_deactivated_in_db})"
            )
        ws.sync_rules_files()

    fts_rebuilt = ws.sqlite_store.rebuild_fts(ws.dialogue_id)
    return {
        "project": ws.dialogue_id,
        "rebuilt_from_cards": rebuilt_from_cards,
        "rules_added_to_db": rules_added_to_db,
        "rules_deactivated_in_db": rules_deactivated_in_db,
        "fts_rows_rebuilt": fts_rebuilt,
        "actions": actions,
    }


def run_doctor(
    ws: ExoMindWorkspace,
    base_dir: Path | str | None = None,
    *,
    fix: bool = False,
) -> dict[str, Any]:
    """Audit workspace files, SQLite integrity (safely before WAL), Rules parity, hooks, Obsidian, and hygiene."""
    root_dir = Path(base_dir) if base_dir is not None else ws.project_root
    fix_report: dict[str, Any] | None = None
    if fix:
        fix_report = sync_workspace(ws)

    errors: list[str] = []
    warnings: list[str] = []
    recommendations: list[str] = []

    # 1. Companion files & directories
    required_files = [
        ws.profile_path,
        ws.core_path,
        ws.rules_path,
        ws.goals_path,
        ws.last_session_path,
        ws.threads_path,
        ws.journal_path,
        ws.knowledge_index_path,
        ws.sqlite_path,
    ]
    missing_files = [str(p.relative_to(ws.workspace_dir)) for p in required_files if not p.exists()]
    if missing_files:
        errors.append(f"Missing workspace files: {', '.join(missing_files)}")
        recommendations.append("Run `exomind doctor --fix` to restore missing workspace files.")

    # 2. SQLite integrity (checked safely BEFORE touching ws.sqlite_store WAL pragma!)
    sqlite_ok, sqlite_msg = _check_sqlite_integrity(ws.sqlite_path)
    if not sqlite_ok:
        errors.append(f"SQLite integrity check failed: {sqlite_msg}")
        recommendations.append("Run `exomind doctor --fix` to back up corrupt SQLite and rebuild from Markdown cards.")

    # 3. Rules.md <-> SQLite M_rule parity (only query SQLite if integrity passed)
    md_rules = _parse_rules_md_lines(ws.rules_path)
    total_cards = 0
    db_rule_texts: list[str] = []
    rules_parity_ok = False
    if sqlite_ok:
        try:
            all_cards = ws.sqlite_store.get_causal_cards(ws.dialogue_id, 1e12, 10**9)
            active_cards = [c for c in all_cards if _is_card_active(c)]
            total_cards = len(active_cards)
            db_rule_texts = [
                _card_raw_rule_text(c)
                for c in active_cards
                if c.tier == MemoryTier.RULE
            ]
            md_set = set(md_rules)
            db_set = set(db_rule_texts)
            missing_in_db = sorted(md_set - db_set)
            missing_in_md = sorted(db_set - md_set)
            rules_parity_ok = not missing_in_db and not missing_in_md
            if not rules_parity_ok:
                errors.append(
                    f"Rules.md <-> SQLite parity drift (in_md_only={len(missing_in_db)}, in_db_only={len(missing_in_md)})"
                )
                recommendations.append("Run `exomind sync` (or `exomind doctor --fix`) to reconcile Rules.md and SQLite.")
        except Exception as exc:
            sqlite_ok = False
            sqlite_msg = f"error: {exc}"
            errors.append(f"SQLite read failed: {exc}")
            recommendations.append("Run `exomind doctor --fix` to rebuild memory.sqlite.")
    else:
        rules_parity_ok = False

    # 4. Installed agent hooks
    hooks_status = detect_installed_hooks(root_dir)
    if not any(hooks_status.values()):
        recommendations.append("No agent hooks installed yet; run `exomind hooks install --auto --mcp` for auto-memory.")

    # 5. Obsidian vault check (if enabled)
    obsidian_check: dict[str, Any] = {"enabled": bool(ws.profile.obsidian), "ok": True, "missing": []}
    if ws.profile.obsidian:
        obs_required = [
            ws.workspace_dir / ".obsidian" / "app.json",
            ws.workspace_dir / ".obsidian" / "graph.json",
            ws.dashboard_path,
        ]
        obs_missing = [str(p.relative_to(ws.workspace_dir)) for p in obs_required if not p.exists()]
        obsidian_check["missing"] = obs_missing
        obsidian_check["ok"] = len(obs_missing) == 0
        if obs_missing:
            errors.append(f"Obsidian mode enabled but missing: {', '.join(obs_missing)}")
            recommendations.append("Run `exomind doctor --fix` to regenerate Obsidian vault files.")

    # 6. Memory hygiene (Last-Session.md size & card count)
    ls_chars = len(ws.last_session_path.read_text(encoding="utf-8")) if ws.last_session_path.exists() else 0
    _, ls_cards = (
        _split_session_cards(ws.last_session_path.read_text(encoding="utf-8"))
        if ws.last_session_path.exists()
        else ("", [])
    )
    compact_recommended = len(ls_cards) > 5 or ls_chars > 3000
    if compact_recommended:
        warnings.append(f"Last-Session.md has {len(ls_cards)} cards ({ls_chars} chars); compaction recommended.")
        recommendations.append("Run `exomind compact --keep 5` to safely archive older session cards.")

    if errors:
        status = "fail"
    elif warnings:
        status = "warnings"
    else:
        status = "healthy"

    report: dict[str, Any] = {
        "status": status,
        "project": ws.dialogue_id,
        "workspace_dir": str(ws.workspace_dir),
        "checks": {
            "files_ok": len(missing_files) == 0,
            "missing_files": missing_files,
            "sqlite_ok": sqlite_ok,
            "sqlite_integrity": sqlite_msg,
            "total_cards": total_cards,
            "rules_parity_ok": rules_parity_ok,
            "rules_md_count": len(md_rules),
            "rules_db_count": len(db_rule_texts),
            "hooks": hooks_status,
            "obsidian": obsidian_check,
            "hygiene": {
                "last_session_cards": len(ls_cards),
                "last_session_chars": ls_chars,
                "compact_recommended": compact_recommended,
            },
        },
        "errors": errors,
        "warnings": warnings,
        "recommendations": list(dict.fromkeys(recommendations)),
    }
    if fix_report is not None:
        report["fix"] = fix_report
    return report
