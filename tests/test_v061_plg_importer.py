"""Tests for ExoMind v0.6.1: first-60-second PLG auto-importer, init --import-existing, and shareable status card."""

from __future__ import annotations

import json
from pathlib import Path

from exomind import (
    ExoMindProfile,
    __version__,
    discover_instruction_files,
    import_existing_rules,
    init_exomind_workspace,
    upsert_thread,
)
from exomind.cli import main as exomind_cli_main


def test_version_and_exports_v061() -> None:
    assert __version__ == "0.7.1"
    assert callable(discover_instruction_files)
    assert callable(import_existing_rules)


def test_discover_and_import_claude_cursor_and_mdc_with_hook_exclusion(tmp_path: Path) -> None:
    """Import scans CLAUDE.md, .cursorrules, .cursor/rules/*.mdc, strips frontmatter & ExoMind hook blocks."""
    (tmp_path / "CLAUDE.md").write_text(
        "---\n"
        "description: Project coding guidelines\n"
        "alwaysApply: true\n"
        "---\n\n"
        "# Project Rules\n\n"
        "- Always use PostgreSQL in production deployments.\n"
        "- Never commit unredacted API keys or .env secrets.\n"
        "- Short\n"
        "- Backend API runs on FastAPI with Pydantic v2 schemas.\n"
        "1. Strictly validate every webhook payload before queuing.\n\n"
        "<!-- exomind:hooks:start -->\n"
        "## ExoMind Local Memory Protocol\n"
        "- Always run exomind hook session-start at startup.\n"
        "- Never edit memory.sqlite manually.\n"
        "<!-- exomind:hooks:end -->\n",
        encoding="utf-8",
    )
    (tmp_path / ".cursorrules").write_text(
        "* Do not use mutable default arguments in Python functions.\n"
        "* Frontend components live under apps/web/src/components.\n",
        encoding="utf-8",
    )
    mdc_dir = tmp_path / ".cursor" / "rules"
    mdc_dir.mkdir(parents=True)
    (mdc_dir / "turkish.mdc").write_text(
        "---\n"
        "globs: ['**/*.py']\n"
        "---\n\n"
        "- Üretim ortamında asla debug modunu açık bırakma.\n"
        "- Servis logları yapılandırılmış JSON formatında toplanır.\n",
        encoding="utf-8",
    )

    discovered = discover_instruction_files(tmp_path)
    names = [p.name for p in discovered]
    assert names == ["CLAUDE.md", ".cursorrules", "turkish.mdc"]

    ws = init_exomind_workspace(
        tmp_path,
        ExoMindProfile(language="en", user_name="Cem", project_name="PLG App"),
    )

    res = import_existing_rules(ws, base_dir=tmp_path)
    assert res["files_scanned_count"] == 3
    assert res["rules_pinned"] == 5
    assert res["context_cards_indexed"] == 3
    assert res["skipped_duplicates"] == 0
    assert res["raw_file_tokens"] > 0
    assert res["rule_token_cap"] is None  # product rule lane defaults to unlimited (v0.7.0)
    assert res["rule_tokens_used"] > 0

    # Verify ExoMind's own hook block was NEVER imported
    all_texts = " ".join(c.text for c in ws.list_cards())
    assert "exomind hook session-start" not in all_texts
    assert "memory.sqlite" not in all_texts
    assert "PostgreSQL" in all_texts
    assert "FastAPI" in all_texts
    assert "debug modunu" in all_texts

    # Idempotency: re-running import must skip all 8 items and add 0 new cards
    res2 = import_existing_rules(ws, base_dir=tmp_path)
    assert res2["rules_pinned"] == 0
    assert res2["context_cards_indexed"] == 0
    assert res2["skipped_duplicates"] == 8


def test_import_dry_run_and_cli_summary_box(tmp_path: Path) -> None:
    """`exomind import --dry-run` previews without writing, and human output renders the Unicode summary box."""
    # Create a large CLAUDE.md (>1000 raw tokens) so estimated per-turn token savings > 0%
    padding = "\n".join(
        f"Background architecture note {i}: subsystem service worker handles batched telemetry frames cleanly."
        for i in range(90)
    )
    (tmp_path / "CLAUDE.md").write_text(
        "# Guidelines\n"
        "- Always run pytest before opening a pull request.\n"
        "- Documentation builds via mkdocs material theme.\n\n"
        + padding
        + "\n",
        encoding="utf-8",
    )

    ws = init_exomind_workspace(
        tmp_path,
        ExoMindProfile(language="en", user_name="Cem", project_name="Savings Lab"),
    )

    # 1. Dry-run via CLI --json
    out_dry: list[str] = []
    rc = exomind_cli_main(["import", "--dir", str(tmp_path), "--dry-run", "--json"], output_fn=out_dry.append)
    assert rc == 0
    dry_payload = json.loads("\n".join(out_dry))
    assert dry_payload["dry_run"] is True
    assert dry_payload["rules_pinned"] == 1
    assert dry_payload["context_cards_indexed"] == 1
    assert dry_payload["raw_file_tokens"] > 1000
    assert dry_payload["estimated_savings_pct"] > 0.0
    # Nothing persisted on dry-run
    assert ws.list_cards() == []

    # 2. Real import via CLI human output (Unicode summary box)
    out_human: list[str] = []
    rc2 = exomind_cli_main(["import", "--dir", str(tmp_path)], output_fn=out_human.append)
    assert rc2 == 0
    rendered = "\n".join(out_human)
    assert "╭" in rendered and "╰" in rendered
    assert "Files scanned" in rendered
    assert "Rules pinned (CR=0.000)" in rendered
    assert "Context cards indexed" in rendered
    assert "<=1,000 tok" in rendered
    assert "% savings" in rendered
    assert len(ws.list_cards()) == 2


def test_import_explicit_files_and_rule_cap_demotion(tmp_path: Path) -> None:
    """`--files` scopes import explicitly; the default rule lane is unlimited, and an explicitly configured
    `rule_lane_tokens` cap demotes overflow rules cleanly to SEMANTIC."""
    # 15 long constraint rules (~25 tokens each = ~375 tokens > 250 cap)
    many_rules = "\n".join(
        f"- Always enforce deterministic schema validation contract number {i} across all distributed microservices and gateway nodes."
        for i in range(15)
    )
    custom = tmp_path / "custom-rules.md"
    custom.write_text(many_rules + "\n", encoding="utf-8")

    ws = init_exomind_workspace(
        tmp_path,
        ExoMindProfile(language="en", user_name="Cem", project_name="Cap Test"),
    )
    # Default product lane is unlimited: a dry run pins every constraint as a rule
    from exomind.importer import import_existing_rules

    dry = import_existing_rules(ws, base_dir=tmp_path, files=[custom], dry_run=True)
    assert dry["rule_token_cap"] is None
    assert dry["rules_pinned"] == 15
    assert dry["rule_cap_demoted"] == 0

    # Explicit per-workspace lane (persisted to profile.yaml) restores the legacy 250-token behaviour
    from exomind.onboarding import set_profile_value

    set_profile_value(ws.profile, "rule_lane_tokens", 250)
    ws._save_profile()
    out: list[str] = []
    rc = exomind_cli_main(
        ["import", "--dir", str(tmp_path), "--files", str(custom), "--json"],
        output_fn=out.append,
    )
    assert rc == 0
    payload = json.loads("\n".join(out))
    assert payload["files_scanned_count"] == 1
    assert payload["rules_pinned"] > 0
    assert payload["rule_cap_demoted"] > 0
    assert payload["context_cards_indexed"] == payload["rule_cap_demoted"]
    assert payload["rule_tokens_used"] <= 250


def test_init_import_existing_and_hint(tmp_path: Path) -> None:
    """`exomind init` prints a 1-line hint when instruction files exist, and `--import-existing` auto-imports them."""
    dir_hint = tmp_path / "hint_repo"
    dir_hint.mkdir()
    (dir_hint / "AGENTS.md").write_text("- Always write typed Python 3.11+ code.\n", encoding="utf-8")

    out_hint: list[str] = []
    rc = exomind_cli_main(
        ["init", "--non-interactive", "--dir", str(dir_hint), "--project", "HintRepo"],
        output_fn=out_hint.append,
    )
    assert rc == 0
    hint_text = "\n".join(out_hint)
    assert "exomind import" in hint_text
    assert "AGENTS.md" in hint_text

    dir_auto = tmp_path / "auto_repo"
    dir_auto.mkdir()
    (dir_auto / "CLAUDE.md").write_text(
        "- Never push directly to main without CI green.\n"
        "- Architecture uses hexagonal ports and adapters.\n",
        encoding="utf-8",
    )

    out_auto: list[str] = []
    rc2 = exomind_cli_main(
        ["init", "--non-interactive", "--dir", str(dir_auto), "--project", "AutoRepo", "--import-existing"],
        output_fn=out_auto.append,
    )
    assert rc2 == 0
    auto_text = "\n".join(out_auto)
    assert "First-60-Second Importer" in auto_text
    assert "Rules pinned (CR=0.000)" in auto_text

    out_st: list[str] = []
    assert exomind_cli_main(["status", "--dir", str(dir_auto), "--json"], output_fn=out_st.append) == 0
    st = json.loads("\n".join(out_st))
    assert st["tier_counts"]["rule"] == 1
    assert st["tier_counts"]["semantic"] == 1


def test_shareable_status_card_and_unchanged_json(tmp_path: Path) -> None:
    """`exomind status` renders a screenshot-worthy Unicode card while keeping `--json` schema unchanged."""
    ws = init_exomind_workspace(
        tmp_path,
        ExoMindProfile(
            language="en",
            user_name="Cem",
            project_name="Demo Brain",
            goals=["Ship v0.6.1 PLG"],
            rules=["Always keep memory local-first."],
        ),
    )
    ws.remember("Telemetry uses local SQLite FTS5.", force_semantic=True)
    upsert_thread(ws, "PLG Launch", "Shipping v0.6.1", status="open")

    out_human: list[str] = []
    assert exomind_cli_main(["status", "--dir", str(tmp_path)], output_fn=out_human.append) == 0
    card = "\n".join(out_human)
    assert "╭" in card and "╰" in card
    assert f"ExoMind v{__version__} · Local Second Brain" in card
    assert "Demo Brain (demo-brain)" in card
    assert "rule=1, semantic=1, episodic=0" in card
    assert "1 open" in card
    assert "1,000 tok + rule lane (unlimited)" in card
    assert "13 MCP tools" in card

    out_json: list[str] = []
    assert exomind_cli_main(["status", "--dir", str(tmp_path), "--json"], output_fn=out_json.append) == 0
    st = json.loads("\n".join(out_json))
    expected_keys = {
        "project_name",
        "project_slug",
        "language",
        "user_name",
        "agent_name",
        "agent_role",
        "obsidian",
        "workspace_dir",
        "total_cards",
        "inactive_cards",
        "tier_counts",
        "goals_count",
        "active_rules",
        "jev",
    }
    assert expected_keys.issubset(st.keys())
    assert st["tier_counts"] == {"rule": 1, "semantic": 1, "episodic": 0}
