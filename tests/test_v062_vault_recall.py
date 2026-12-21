"""Tests for ExoMind v0.6.2: incremental Vault & Knowledge FTS5 recall, Turkish folding, and Windows regex safety."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import exomind.vault_index as vault_index_mod
from exomind import (
    ExoMindMCPServer,
    ExoMindProfile,
    VaultDocHit,
    __version__,
    close_thread,
    init_exomind_workspace,
    sync_workspace,
    upsert_thread,
)
from exomind.cli import main as exomind_cli_main
from exomind.hooks import _protocol_markdown, run_user_prompt
from exomind.storage.sqlite_fts import _build_fts_query
from exomind.vault_index import (
    discover_vault_markdown_files,
    fold_turkish_ascii,
    search_vault_docs,
    sync_vault_docs,
)


def _create_empty_workspace(tmp_path: Path, *, lang: str = "tr") -> object:
    profile = ExoMindProfile(
        language=lang,  # type: ignore[arg-type]
        user_name="Dev",
        project_name="VaultTest",
        goals=[],
        rules=[],
        obsidian=False,
    )
    return init_exomind_workspace(tmp_path, profile)


def test_v062_version_and_folding_helpers() -> None:
    assert __version__ == "1.0.2"
    assert VaultDocHit is not None
    assert fold_turkish_ascii("Özyeğin Üniversitesi (ÖzÜ) Şişli Işık İSTANBUL Âîû") == (
        "ozyegin universitesi (ozu) sisli isik istanbul aiu"
    )
    fts_q = _build_fts_query("Özyeğin takımı")
    assert '"Özyeğin"' in fts_q
    assert '"ozyegin"' in fts_q
    assert '"takımı"' in fts_q
    assert '"takimi"' in fts_q


def test_vault_discovery_exclusions_and_turkish_recall_cli_mcp(tmp_path: Path) -> None:
    ws = _create_empty_workspace(tmp_path, lang="tr")

    # Root-level instruction files (must be excluded)
    (tmp_path / "AGENTS.md").write_text("# Agents\nÖzyeğin Rover secret ignore.\n", encoding="utf-8")
    (tmp_path / "CLAUDE.md").write_text("# Claude\nÖzyeğin Rover ignore.\n", encoding="utf-8")
    (tmp_path / "GEMINI.md").write_text("# Gemini\nÖzyeğin Rover ignore.\n", encoding="utf-8")

    # Excluded directories (must never be indexed)
    nm = tmp_path / "node_modules" / "pkg"
    nm.mkdir(parents=True)
    (nm / "ozyegin.md").write_text("# Özyeğin node_modules\nRover takımı decoy.\n", encoding="utf-8")

    arch = tmp_path / "900-Archive" / "old"
    arch.mkdir(parents=True)
    (arch / "rover-old.md").write_text("# Özyeğin Rover Archive\nOld archived rover note.\n", encoding="utf-8")

    # Target vault note
    team_dir = tmp_path / "300-Projects" / "Rover" / "Takimlar"
    team_dir.mkdir(parents=True)
    team_note = team_dir / "07-team.md"
    team_note.write_text(
        "---\n"
        'title: "07 · Özyeğin Üniversitesi (ÖzÜ) Rover Team"\n'
        "tags: [rover, team]\n"
        "---\n\n"
        "# Özyeğin Rover Takımı\n\n"
        "## Mekanik ve Otonomi\n"
        "Özyeğin Üniversitesi Rover takımı şasi süspansiyonu ve otonom navigasyon görevini geliştirdi.\n",
        encoding="utf-8",
    )

    # Distractor note + knowledge concept note
    other_dir = tmp_path / "300-Projects" / "Rover" / "Takimlar"
    (other_dir / "08-other.md").write_text(
        "---\ntitle: \"08 · Generic Robotics Notes\"\n---\n\n## Summary\nGeneral rover wheel testing notes.\n",
        encoding="utf-8",
    )
    concept_path = ws.knowledge_concepts_dir / "suspansiyon.md"
    concept_path.write_text(
        "# Süspansiyon Notu\n\n## Detay\nRocker-bogie süspansiyon mekanizması notları.\n",
        encoding="utf-8",
    )

    discovered = discover_vault_markdown_files(tmp_path, ws.workspace_dir)
    rel_discovered = {p.relative_to(tmp_path).as_posix() for p in discovered}
    assert "300-Projects/Rover/Takimlar/07-team.md" in rel_discovered
    assert "300-Projects/Rover/Takimlar/08-other.md" in rel_discovered
    assert ".exomind/vaulttest/knowledge/concepts/suspansiyon.md" in rel_discovered
    assert "AGENTS.md" not in rel_discovered
    assert "CLAUDE.md" not in rel_discovered
    assert "GEMINI.md" not in rel_discovered
    assert "node_modules/pkg/ozyegin.md" not in rel_discovered
    assert "900-Archive/old/rover-old.md" not in rel_discovered

    query = "aga ozyegin ninin rıover takımı ne yapmıstı"

    # 1. CLI text output (zero-card vault must NOT print "(no memories matched)")
    cli_lines: list[str] = []
    rc = exomind_cli_main(["recall", query, "--dir", str(tmp_path)], output_fn=cli_lines.append)
    assert rc == 0
    joined_cli = "\n".join(cli_lines)
    assert "[VAULT & KNOWLEDGE NOTES (read source file for full details)]:" in joined_cli
    assert "300-Projects/Rover/Takimlar/07-team.md" in joined_cli
    assert "07 · Özyeğin Üniversitesi (ÖzÜ) Rover Team" in joined_cli
    assert "(no memories matched)" not in joined_cli

    # 2. CLI --json output
    json_lines: list[str] = []
    rc_json = exomind_cli_main(
        ["recall", query, "--dir", str(tmp_path), "--json"],
        output_fn=json_lines.append,
    )
    assert rc_json == 0
    payload = json.loads("\n".join(json_lines))
    assert payload["vault_notes"]
    assert payload["vault_notes"][0]["path"] == "300-Projects/Rover/Takimlar/07-team.md"
    assert payload["vault_notes"][0]["title"] == "07 · Özyeğin Üniversitesi (ÖzÜ) Rover Team"
    assert payload["vault_notes"][0]["score"] > 0

    # 3. MCP exomind_recall output
    server = ExoMindMCPServer(base_dir=tmp_path)
    mcp_res = server._call_tool("exomind_recall", {"query": query, "budget": 1000})
    assert mcp_res["vault_notes"]
    assert mcp_res["vault_notes"][0]["path"] == "300-Projects/Rover/Takimlar/07-team.md"
    assert mcp_res["vault_notes"][0]["title"] == "07 · Özyeğin Üniversitesi (ÖzÜ) Rover Team"


def test_incremental_vault_sync_no_reread_deletion_and_zero_card_recall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _create_empty_workspace(tmp_path, lang="en")

    notes_dir = tmp_path / "notes"
    notes_dir.mkdir(parents=True)
    note_a = notes_dir / "alpha.md"
    note_b = notes_dir / "beta.md"
    note_a.write_text("# Alpha Architecture\n\n## Design\nEvent sourcing pipeline notes.\n", encoding="utf-8")
    note_b.write_text("# Beta Release\n\n## Checklist\nDeployment verification checklist.\n", encoding="utf-8")

    first = sync_vault_docs(ws)
    assert first["added"] >= 2
    assert first["updated"] == 0
    assert first["removed"] == 0

    # Unchanged files MUST NOT be read from disk on subsequent sync
    parsed_stems: list[str] = []
    orig_parse = vault_index_mod._parse_markdown_note

    def _spy_parse(raw_text: str, *, fallback_stem: str) -> tuple[str, str, str, str]:
        parsed_stems.append(fallback_stem)
        return orig_parse(raw_text, fallback_stem=fallback_stem)

    monkeypatch.setattr(vault_index_mod, "_parse_markdown_note", _spy_parse)

    second = sync_vault_docs(ws)
    assert second["added"] == 0
    assert second["updated"] == 0
    assert second["removed"] == 0
    assert parsed_stems == []

    # Modify note_a (ensure mtime_ns/size changes) -> only alpha is re-read
    note_a.write_text(
        "# Alpha Architecture\n\n## Design\nUpdated event sourcing and telemetry pipeline notes.\n",
        encoding="utf-8",
    )
    st_a = note_a.stat()
    os.utime(note_a, ns=(st_a.st_atime_ns, st_a.st_mtime_ns + 1_000_000))

    third = sync_vault_docs(ws)
    assert third["updated"] == 1
    assert parsed_stems == ["alpha"]

    # Delete note_b -> removed from index
    note_b.unlink()
    fourth = sync_vault_docs(ws)
    assert fourth["removed"] == 1
    assert search_vault_docs(ws, "Beta Release") == []

    # Zero-card workspace still returns vault_hits via ws.recall() & sync_workspace()
    sync_rep = sync_workspace(ws)
    assert "vault_docs" in sync_rep
    assert sync_rep["vault_docs"]["indexed_total"] >= 1

    dec = ws.recall("telemetry pipeline")
    assert dec.selected_cards == []
    assert dec.pinned_rules == []
    assert dec.vault_hits
    assert dec.vault_hits[0].path == "notes/alpha.md"

    # Hook integration: run_user_prompt & protocol markdown
    up = run_user_prompt(ws, prompt="what did we decide previously about telemetry pipeline")
    assert up["triggered"] is True
    assert "- [vault-note] notes/alpha.md — Alpha Architecture" in up["context_block"]
    assert "vault_notes" in _protocol_markdown("en", "exomind", "")
    assert "vault_notes" in _protocol_markdown("tr", "exomind", "")


def test_windows_backslash_paths_in_upsert_and_close_thread(tmp_path: Path) -> None:
    ws = _create_empty_workspace(tmp_path, lang="en")

    win_body_1 = r"Inspecting repo at C:\Users\dev\Projects\exomind\notes\test_x.md"
    win_body_2 = r"Updated repo at C:\Users\dev\Projects\exomind\src\new_file.py"
    win_note_1 = r"Closed at C:\Users\dev\Projects\exomind\temp\x01.txt"
    win_note_2 = r"Verified path C:\Users\dev\Projects\exomind\next\tab_out.log"

    res_ins = upsert_thread(ws, "Windows Path Thread", win_body_1, status="open")
    assert res_ins["action"] == "inserted"

    # Update existing open thread (hits pattern.sub in upsert_thread)
    res_upd = upsert_thread(ws, "Windows Path Thread", win_body_2, status="open")
    assert res_upd["action"] == "updated"
    assert win_body_2 in ws.threads_path.read_text(encoding="utf-8")

    # Close thread with backslash note
    res_cls = close_thread(ws, "Windows Path Thread", note=win_note_1)
    assert res_cls["action"] == "closed"

    # Update resolution on already-closed thread (hits pattern.sub in close_thread)
    res_cls2 = close_thread(ws, "Windows Path Thread", note=win_note_2)
    assert res_cls2["action"] == "already_closed"
    assert res_cls2["resolution_updated"] is True
    threads_txt = ws.threads_path.read_text(encoding="utf-8")
    assert win_note_2 in threads_txt
