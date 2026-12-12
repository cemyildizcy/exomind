"""Workspace health diagnostics (`exomind doctor`)."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from cogmem.contracts import MemoryTier
from exomind.continuity import _split_session_cards
from exomind.hooks import detect_installed_hooks
from exomind.onboarding import ExoMindWorkspace


def _parse_rules_md_lines(rules_path: Path) -> list[str]:
    if not rules_path.exists():
        return []
    rules: list[str] = []
    for line in rules_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("- "):
            item = s[2:].strip()
            if item:
                rules.append(item)
    return rules


def run_doctor(ws: ExoMindWorkspace, base_dir: Path | str) -> dict[str, Any]:
    """Audit workspace files, SQLite integrity, Rules.md <-> DB parity, hooks, Obsidian config, and hygiene."""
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
        warnings.append(f"Missing workspace files: {', '.join(missing_files)}")

    # 2. SQLite integrity
    sqlite_ok = False
    sqlite_msg = "missing"
    if ws.sqlite_path.exists():
        try:
            with closing(sqlite3.connect(str(ws.sqlite_path))) as conn:
                row = conn.execute("PRAGMA integrity_check;").fetchone()
                sqlite_msg = str(row[0]) if row else "unknown"
                sqlite_ok = sqlite_msg.lower() == "ok"
        except Exception as exc:
            sqlite_msg = f"error: {exc}"
    if not sqlite_ok:
        warnings.append(f"SQLite integrity check failed: {sqlite_msg}")

    # 3. Rules.md <-> SQLite M_rule parity
    md_rules = _parse_rules_md_lines(ws.rules_path)
    db_cards = ws.sqlite_store.get_causal_cards(ws.dialogue_id, 1e12, 10**9)
    db_rule_texts = [
        (c.rule_prop.raw_text.strip() if c.rule_prop else c.text.split(":", 1)[-1].strip())
        for c in db_cards
        if c.tier == MemoryTier.RULE
    ]
    md_set = set(md_rules)
    db_set = set(db_rule_texts)
    missing_in_db = sorted(md_set - db_set)
    missing_in_md = sorted(db_set - md_set)
    rules_parity_ok = not missing_in_db and not missing_in_md
    if not rules_parity_ok:
        warnings.append(
            f"Rules.md <-> SQLite parity drift (in_md_only={len(missing_in_db)}, in_db_only={len(missing_in_md)})"
        )
        recommendations.append("Re-sync rules via `exomind remember --rule \"...\"` or update Rules.md.")

    # 4. Installed agent hooks
    hooks_status = detect_installed_hooks(base_dir)
    if not any(hooks_status.values()):
        recommendations.append("No agent hooks installed yet; run `exomind hooks install --agent all` for auto-memory.")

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
            warnings.append(f"Obsidian mode enabled but missing: {', '.join(obs_missing)}")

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

    return {
        "status": "healthy" if not warnings else "warnings",
        "project": ws.dialogue_id,
        "workspace_dir": str(ws.workspace_dir),
        "checks": {
            "files_ok": len(missing_files) == 0,
            "missing_files": missing_files,
            "sqlite_ok": sqlite_ok,
            "sqlite_integrity": sqlite_msg,
            "total_cards": len(db_cards),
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
        "warnings": warnings,
        "recommendations": recommendations,
    }
