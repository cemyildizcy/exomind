"""Comprehensive tests for ExoMind v0.2.0: Companion continuity, hooks, receipts, doctor, compact, and optional Obsidian mode."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from exomind import __version__
from exomind.cli import main as exomind_cli_main
from exomind.continuity import append_journal_entry, record_knowledge_concept, upsert_last_session_card, upsert_thread
from exomind.onboarding import load_active_workspace


def _init_project(tmp_path: Path, *, obsidian: bool = False, lang: str = "en") -> Path:
    args = [
        "init",
        "--dir",
        str(tmp_path),
        "--non-interactive",
        "--lang",
        lang,
        "--user",
        "Cem",
        "--project",
        "ExoMind Core",
        "--goal",
        "Ship v0.2.0; Keep 95% coverage",
        "--rules",
        "Never skip causal checks; Always use UTF-8",
    ]
    args.append("--obsidian" if obsidian else "--no-obsidian")
    assert exomind_cli_main(args, output_fn=lambda _: None) == 0
    return tmp_path / ".exomind" / "exomind-core"


def test_version_bumped_to_0_3_x() -> None:
    assert __version__ == "0.7.2"


def test_obsidian_vs_no_obsidian_init_modes(tmp_path: Path) -> None:
    # Default (--no-obsidian): NO .obsidian/ or Dashboard.md
    dir_no_obs = tmp_path / "plain"
    ws_plain = _init_project(dir_no_obs, obsidian=False, lang="tr")
    assert not (ws_plain / ".obsidian").exists()
    assert not (ws_plain / "Dashboard.md").exists()
    assert (ws_plain / "Last-Session.md").exists()
    assert (ws_plain / "Threads.md").exists()
    assert (ws_plain / "Journal.md").exists()
    assert (ws_plain / "knowledge" / "index.md").exists()

    # Optional --obsidian: scaffolds .obsidian/app.json, graph.json, Dashboard.md, YAML frontmatter + wikilinks
    dir_obs = tmp_path / "vault"
    ws_obs = _init_project(dir_obs, obsidian=True, lang="tr")
    assert (ws_obs / ".obsidian" / "app.json").exists()
    graph_cfg = json.loads((ws_obs / ".obsidian" / "graph.json").read_text(encoding="utf-8"))
    assert len(graph_cfg["colorGroups"]) == 6
    assert any(g["query"] == "path:cards" for g in graph_cfg["colorGroups"])
    dash = (ws_obs / "Dashboard.md").read_text(encoding="utf-8")
    assert "[[Core]]" in dash and "[[Rules]]" in dash and "[[Threads]]" in dash
    core_txt = (ws_obs / "Core.md").read_text(encoding="utf-8")
    assert core_txt.startswith("---\n") and "[[Dashboard]]" in core_txt


def test_continuity_session_cards_threads_knowledge_and_compact(tmp_path: Path) -> None:
    _init_project(tmp_path, obsidian=False)
    ws = load_active_workspace(tmp_path)
    assert ws is not None

    # Insert 3 distinct sessions, then update session s2 in-place without clobbering s1 or s3
    r1 = upsert_last_session_card(ws, "First session work", tag="wave1", session_id="aaa11111")
    r2 = upsert_last_session_card(ws, "Second session draft", tag="wave2", session_id="bbb22222")
    r3 = upsert_last_session_card(ws, "Third session work", tag="wave3", session_id="ccc33333")
    r2_upd = upsert_last_session_card(ws, "Second session updated", tag="wave2", session_id="bbb22222", decisions=["Use CSR PPR"])

    assert r1["action"] == "inserted" and r2["action"] == "inserted" and r3["action"] == "inserted"
    assert r2_upd["action"] == "updated" and r2_upd["total_cards"] == 3
    ls_text = ws.last_session_path.read_text(encoding="utf-8")
    assert "First session work" in ls_text
    assert "Second session updated" in ls_text
    assert "Second session draft" not in ls_text
    assert "Third session work" in ls_text

    # In-place Threads.md update
    t_ins = upsert_thread(ws, "Release Pipeline", "Drafting v0.2.0", owner="marcus-arch")
    t_upd = upsert_thread(ws, "Release Pipeline", "v0.2.0 tests green", owner="marcus-arch", next_step="Tag release")
    assert t_ins["action"] == "inserted" and t_upd["action"] == "updated"
    th_text = ws.threads_path.read_text(encoding="utf-8")
    assert th_text.count("### Release Pipeline") == 1
    assert "v0.2.0 tests green" in th_text

    # Journal & Knowledge concepts
    append_journal_entry(ws, "Shipped ExoMind v0.2.0 hooks.")
    assert "Shipped ExoMind v0.2.0 hooks." in ws.journal_path.read_text(encoding="utf-8")
    c_path = record_knowledge_concept(ws, "Causal PPR", "Sparse CSR Personalized PageRank over strict causal prefix.", refs=["src/exomind/cognitive/causal_graph.py"])
    assert c_path.exists()
    assert "concepts/causal-ppr.md" in ws.knowledge_index_path.read_text(encoding="utf-8")

    # Compact: dry-run then real compact keeping newest 2 (archiving 1)
    out: list[str] = []
    assert exomind_cli_main(["compact", "--dir", str(tmp_path), "--keep", "2", "--dry-run", "--json"], output_fn=out.append) == 0
    dry = json.loads(out[-1])
    assert dry["archived_count"] == 1 and dry["dry_run"] is True

    out.clear()
    assert exomind_cli_main(["compact", "--dir", str(tmp_path), "--keep", "2", "--json"], output_fn=out.append) == 0
    real = json.loads(out[-1])
    assert real["archived_count"] == 1 and real["kept_count"] == 2
    assert Path(real["archive_path"]).exists()
    assert "First session work" in Path(real["archive_path"]).read_text(encoding="utf-8")


def test_hooks_session_start_end_receipt_install_and_doctor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "fake_home")
    _init_project(tmp_path, obsidian=True)
    out: list[str] = []

    # 1. Install hooks for all 6 agents + verify idempotency on second run
    assert exomind_cli_main(["hooks", "install", "--agent", "all", "--dir", str(tmp_path), "--json"], output_fn=out.append) == 0
    inst1 = json.loads(out[-1])
    assert len(inst1["installed"]) == 10  # claude: 2 + codex: 3 + antigravity: 2 + cursor/opencode/hermes: 1 each

    # Pre-existing user text in AGENTS.md must survive idempotent re-install
    agents_md = tmp_path / "AGENTS.md"
    agents_md.write_text("# Custom User Header\n\n" + agents_md.read_text(encoding="utf-8"), encoding="utf-8")
    assert exomind_cli_main(["hooks", "install", "--agent", "all", "--dir", str(tmp_path)], output_fn=lambda _: None) == 0
    assert "# Custom User Header" in agents_md.read_text(encoding="utf-8")
    settings = json.loads((tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8"))
    for ev in ("SessionStart", "UserPromptSubmit", "PostToolUse", "PreCompact", "Stop", "SessionEnd"):
        # v0.7.3 N8: PostToolUse adds two `if`-filtered shell groups (Bash/PowerShell `exomind *`)
        main_groups = [g for g in settings["hooks"][ev] if not any(h.get("if") for h in g["hooks"])]
        assert len(main_groups) == 1
        if ev == "PostToolUse":  # extra groups are all `if`-filtered shell groups (count depends on the CLI form)
            assert len(settings["hooks"][ev]) >= 3
            assert all(h.get("if") for g in settings["hooks"][ev][1:] for h in g["hooks"])
        else:
            assert len(settings["hooks"][ev]) == 1

    # 2. Run session-end hook with rule, fact, thread, decision, file
    out.clear()
    assert (
        exomind_cli_main(
            [
                "hook",
                "session-end",
                "--dir",
                str(tmp_path),
                "--summary",
                "Implemented ExoMind v0.2.0 automatic hooks and doctor.",
                "--tag",
                "v0.2-hooks",
                "--rule",
                "Never clobber other sessions in Last-Session.md",
                "--fact",
                "PostgreSQL runs on port 5432 in production.",
                "--thread",
                "v0.2 Release: Hooks and doctor implemented",
                "--decision",
                "Keep Obsidian mode completely optional",
                "--file",
                "src/exomind/hooks.py",
                "--session-id",
                "deadbeef1234",
                "--json",
            ],
            output_fn=out.append,
        )
        == 0
    )
    end_res = json.loads(out[-1])
    assert end_res["session_id"] == "deadbeef1234"
    assert len(end_res["rules_stored"]) == 1
    assert len(end_res["facts_stored"]) == 1
    assert len(end_res["threads_updated"]) == 1
    assert Path(end_res["daily_log"]).exists()
    assert Path(end_res["receipt"]["receipt_path"]).exists()

    # 3. Standalone receipt command
    out.clear()
    assert (
        exomind_cli_main(
            [
                "receipt",
                "--dir",
                str(tmp_path),
                "--summary",
                "Verified receipt CLI",
                "--files",
                "src/exomind/cli.py",
                "--decision",
                "Expose JSON output on all commands",
                "--json",
            ],
            output_fn=out.append,
        )
        == 0
    )
    rcp = json.loads(out[-1])
    assert Path(rcp["receipt_path"]).exists()

    # 4. Run session-start hook and verify token budget & injected sections
    out.clear()
    assert (
        exomind_cli_main(
            [
                "hook",
                "session-start",
                "--dir",
                str(tmp_path),
                "--budget",
                "900",
                "--query",
                "Which port does PostgreSQL run on?",
                "--json",
            ],
            output_fn=out.append,
        )
        == 0
    )
    start_res = json.loads(out[-1])
    assert start_res["tokens_used"] <= 900
    block = start_res["context_block"]
    assert "Invariant Rules" in block
    assert "Core Identity" in block
    assert "Latest Session Handoff" in block
    assert "Active Threads" in block

    # 5. Run doctor and verify healthy status, SQLite ok, rules parity ok, all 6 hooks detected, Obsidian ok
    out.clear()
    assert exomind_cli_main(["doctor", "--dir", str(tmp_path), "--json"], output_fn=out.append) == 0
    doc = json.loads(out[-1])
    assert doc["status"] == "healthy"
    assert doc["checks"]["files_ok"] is True
    assert doc["checks"]["sqlite_ok"] is True
    assert doc["checks"]["rules_parity_ok"] is True
    assert all(doc["checks"]["hooks"].values())
    assert doc["checks"]["obsidian"]["enabled"] is True and doc["checks"]["obsidian"]["ok"] is True

    # Also test plain text output paths for doctor, session-start, session-end, compact
    txt_out: list[str] = []
    assert exomind_cli_main(["doctor", "--dir", str(tmp_path)], output_fn=txt_out.append) == 0
    assert exomind_cli_main(["hook", "session-start", "--dir", str(tmp_path)], output_fn=txt_out.append) == 0
    assert exomind_cli_main(["compact", "--dir", str(tmp_path)], output_fn=txt_out.append) == 0
    assert any("ExoMind Doctor" in line for line in txt_out)
