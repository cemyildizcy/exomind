"""End-to-end regression tests for ExoMind v0.6.3 fixes and polish items."""

from __future__ import annotations

import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import exomind
from exomind import (
    ExoMindProfile,
    HuggingFaceNF4Backend,
    MemoryTier,
    OllamaLlamaCppBackend,
    __version__,
    build_setup_prompt,
    detect_workspace_agents,
    import_existing_rules,
    ingest_inbox,
    init_exomind_workspace,
    interactive_onboarding,
    load_active_workspace,
    parse_threads,
    resolve_exomind_command,
    run_doctor,
    sync_workspace,
)
from exomind.cli import main as cli_main
from exomind.cognitive.importance import build_rule_proposition
from exomind.contracts import MemoryCard
from exomind.tokenization import TiktokenCounter


def test_version_and_top_level_llm_backend_exports() -> None:
    """Verify v0.6.3 version and top-level lazy exports for LLM backends."""
    assert __version__ == "0.6.3"
    assert "OllamaLlamaCppBackend" in exomind.__all__
    assert "HuggingFaceNF4Backend" in exomind.__all__

    ollama = OllamaLlamaCppBackend("llama3:8b", base_url="http://127.0.0.1:11434")
    assert ollama.model_name == "llama3:8b"
    assert ollama.base_url == "http://127.0.0.1:11434"

    hf = HuggingFaceNF4Backend("meta-llama/Meta-Llama-3-8B-Instruct", device_map="auto")
    assert hf.model_id == "meta-llama/Meta-Llama-3-8B-Instruct"
    assert hf.device_map == "auto"


def test_python_sdk_docs_snippet_runs_end_to_end(tmp_path: Path) -> None:
    """Execute the canonical v0.6.3 Python SDK workflow end to end."""
    project_dir = tmp_path / "my-project"
    profile = ExoMindProfile(
        language="en",
        user_name="Alice",
        project_name="My Project",
        rules=["Always use UTC timestamps in logs."],
    )
    ws = init_exomind_workspace(project_dir, profile)
    ws.remember("Never commit production secrets.", force_rule=True)
    ws.remember("Backend API is built with FastAPI and SQLite.", force_semantic=True)

    reloaded = load_active_workspace(project_dir)
    assert reloaded is not None

    decision = reloaded.recall("What framework powers the backend API?", budget_total=1000)
    b_map = {b.card_id: b for b in decision.ranked_breakdowns}
    rendered: list[tuple[str, float, str]] = []
    for card in decision.selected_cards:
        rendered.append((card.tier.value, round(b_map[card.card_id].score, 3), card.text))

    assert len(rendered) >= 1
    assert any("FastAPI" in text for _, _, text in rendered)
    assert isinstance(decision.vault_hits, list)


def test_supersede_card_preserves_tier_and_avoids_spurious_rule_sync(tmp_path: Path) -> None:
    """BUG-1: supersede_card keeps EPISODIC/SEMANTIC cards from being promoted to RULE."""
    ws = init_exomind_workspace(tmp_path, ExoMindProfile(project_name="TierCheck"))

    # 1. Episodic card superseded -> stays episodic (not rule), does not touch Rules.md
    ep_old = ws.remember("Met with the design team about dark mode spacing.")
    assert ep_old.tier == MemoryTier.EPISODIC
    with patch.object(ws, "sync_rules_files", wraps=ws.sync_rules_files) as spy_sync:
        res_ep = ws.supersede_card(ep_old.card_id, "Met with the design team about grid spacing.")
        spy_sync.assert_not_called()
    ep_new = ws.sqlite_store.get_card(res_ep["new_card_id"])
    assert ep_new is not None
    assert ep_new.tier != MemoryTier.RULE
    assert ep_new.rule_prop is None

    # 2. Semantic card superseded -> stays semantic
    sem_old = ws.remember("Service runs on port 8080 behind nginx.", force_semantic=True)
    assert sem_old.tier == MemoryTier.SEMANTIC
    with patch.object(ws, "sync_rules_files", wraps=ws.sync_rules_files) as spy_sync:
        res_sem = ws.supersede_card(sem_old.card_id, "Service runs on port 9090 behind Caddy.")
        spy_sync.assert_not_called()
    sem_new = ws.sqlite_store.get_card(res_sem["new_card_id"])
    assert sem_new is not None
    assert sem_new.tier == MemoryTier.SEMANTIC
    assert sem_new.rule_prop is None

    # 3. Rule card superseded -> remains rule and syncs Rules.md
    rule_old = ws.remember("Always format Python code with ruff.", force_rule=True)
    assert rule_old.tier == MemoryTier.RULE
    with patch.object(ws, "sync_rules_files", wraps=ws.sync_rules_files) as spy_sync:
        res_rule = ws.supersede_card(rule_old.card_id, "Always format Python code with black.")
        assert spy_sync.call_count >= 1
    rule_new = ws.sqlite_store.get_card(res_rule["new_card_id"])
    assert rule_new is not None
    assert rule_new.tier == MemoryTier.RULE
    assert rule_new.rule_prop is not None and rule_new.rule_prop.active is True

    rules_md = ws.rules_path.read_text(encoding="utf-8")
    assert "Always format Python code with black." in rules_md
    assert "grid spacing" not in rules_md
    assert "port 9090" not in rules_md


def test_ingest_inbox_strips_utf8_bom_and_parses_thread_metadata(tmp_path: Path) -> None:
    """BUG-2: UTF-8 BOM on line 1/lines is stripped and THREAD pipe metadata is parsed."""
    ws = init_exomind_workspace(tmp_path, ExoMindProfile(project_name="InboxCheck"))
    inbox = tmp_path / "inbox.md"
    content = (
        "\ufeffRULE: Never drop production databases.\n"
        "\ufeff- RULE: Always run pytest before release.\n"
        "THREAD: Release v0.6.3 | status=open | owner=alice | next=Publish wheel\n"
        "THREAD: Legacy Migration: Finalize SQL backfill | status=closed | owner=bob | next=Verify row counts\n"
    )
    inbox.write_bytes(content.encode("utf-8-sig"))

    res = ingest_inbox(ws, inbox)
    assert res["rules_added"] == 2
    assert res["threads_updated"] == 2
    assert res["memories_added"] == 0

    active_rules = ws.list_cards(tier="rule")
    assert len(active_rules) == 2
    for card in active_rules:
        assert "\ufeff" not in card.text
        assert "RULE:" not in card.text

    threads = {t.title: t for t in parse_threads(ws.threads_path.read_text(encoding="utf-8"))}
    assert "Release v0.6.3" in threads
    assert threads["Release v0.6.3"].status == "open"
    assert threads["Release v0.6.3"].owner == "alice"
    assert threads["Release v0.6.3"].next_step == "Publish wheel"

    assert "Legacy Migration" in threads
    assert threads["Legacy Migration"].status == "closed"
    assert threads["Legacy Migration"].owner == "bob"
    assert threads["Legacy Migration"].next_step == "Verify row counts"
    assert "Finalize SQL backfill" in threads["Legacy Migration"].state


def test_duplicate_rule_idempotency_and_strict_doctor_parity(tmp_path: Path) -> None:
    """BUG-3: remember() is idempotent on exact duplicate rules; doctor detects & sync deduplicates raw DB duplicates."""
    ws = init_exomind_workspace(tmp_path, ExoMindProfile(project_name="DupRuleCheck"))
    t0 = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(hours=2)

    c1 = ws.remember("NEVER leak API keys in stdout.", force_rule=True, source="cli", now_dt=t0)
    c2 = ws.remember("  never   leak api keys in stdout. ", force_rule=True, source="mcp", now_dt=t1)

    assert c1.card_id == c2.card_id
    assert c2.last_access_ts_hours > c1.created_ts_hours
    assert c2.metadata.get("source") == "mcp"
    assert len(ws.list_cards(tier="rule")) == 1

    # Manually inject a duplicate active RULE row directly into SQLite (simulating legacy pre-0.6.3 DB)
    dup_prop = build_rule_proposition(
        text="NEVER leak API keys in stdout.",
        language="en",
        entities=c1.entities,
        concept_roots=c1.concept_roots,
        created_ts_hours=c1.created_ts_hours + 0.5,
        source_turn_id="dup_turn_99",
    )
    dup_card = MemoryCard(
        card_id="card_duprulecheck_t99",
        dialogue_id=ws.dialogue_id,
        tier=MemoryTier.RULE,
        text="user: NEVER leak API keys in stdout.",
        token_count=c1.token_count,
        created_ts_hours=c1.created_ts_hours + 0.5,
        last_access_ts_hours=c1.created_ts_hours + 0.5,
        retrieval_count=0,
        omega=5.0,
        entities=c1.entities,
        concept_roots=c1.concept_roots,
        source_turn_ids=("dup_turn_99",),
        rule_prop=dup_prop,
        metadata={"turn_index": 99, "session_id": 1, "speaker": "user", "language": "en"},
    )
    ws.sqlite_store.upsert_card(dup_card, turn_index=99)

    doc_before = run_doctor(ws, tmp_path)
    assert doc_before["checks"]["rules_md_count"] == 1
    assert doc_before["checks"]["rules_db_count"] == 2
    assert doc_before["checks"]["rules_parity_ok"] is False
    assert any("duplicate_db_rules=1" in err for err in doc_before["errors"])

    # sync_workspace must deactivate the duplicate with superseded_by="duplicate_rule_dedup"
    sync_res = sync_workspace(ws)
    assert sync_res["rules_deactivated_in_db"] == 1

    reloaded_dup = ws.sqlite_store.get_card("card_duprulecheck_t99")
    assert reloaded_dup is not None and reloaded_dup.rule_prop is not None
    assert reloaded_dup.rule_prop.active is False
    assert reloaded_dup.rule_prop.superseded_by == "duplicate_rule_dedup"

    doc_after = run_doctor(ws, tmp_path)
    assert doc_after["checks"]["rules_parity_ok"] is True
    assert doc_after["checks"]["rules_db_count"] == 1
    assert doc_after["checks"]["rules_md_count"] == 1


def test_interactive_init_respects_cli_defaults(tmp_path: Path) -> None:
    """BUG-4: interactive_onboarding and `exomind init` honor default_lang/obsidian/project/user/agent on empty Enter."""
    prompts_seen: list[str] = []

    def fake_input(prompt: str) -> str:
        prompts_seen.append(prompt)
        return ""

    out: list[str] = []
    rc = cli_main(
        [
            "init",
            "--dir",
            str(tmp_path),
            "--lang",
            "tr",
            "--obsidian",
            "--project",
            "Atlas Lab",
            "--user",
            "Deniz",
            "--agent",
            "Nova",
        ],
        input_fn=fake_input,
        output_fn=out.append,
    )
    assert rc == 0
    assert "[tr]:" in prompts_seen[0]
    assert any("[Deniz]:" in p for p in prompts_seen)
    assert any("[Nova]:" in p for p in prompts_seen)
    assert any("[Atlas Lab]:" in p for p in prompts_seen)
    assert any("[E/h]:" in p for p in prompts_seen)

    ws = load_active_workspace(tmp_path)
    assert ws is not None
    assert ws.profile.language == "tr"
    assert ws.profile.obsidian is True
    assert ws.profile.project_name == "Atlas Lab"
    assert ws.profile.user_name == "Deniz"
    assert ws.profile.agent_name == "Nova"

    # Also verify EN default_obsidian=True shows [Y/n] and direct call works
    en_dir = tmp_path / "en_ws"
    en_prompts: list[str] = []
    ws_en = interactive_onboarding(
        en_dir,
        default_lang="en",
        default_obsidian=True,
        default_project="Orbit",
        input_fn=lambda p: (en_prompts.append(p) or ""),
        output_fn=lambda _: None,
    )
    assert ws_en.profile.obsidian is True
    assert any("[Y/n]:" in p for p in en_prompts)


def test_polish_items_tr_localization_gitignore_importer_hooks_prompts(tmp_path: Path) -> None:
    """Verify TR init output, Dashboard link, .gitignore, importer token parity, agy detection, quoting, and prompts."""
    # 1. TR non-interactive init localization & Dashboard.md TR label & .gitignore
    out: list[str] = []
    rc = cli_main(
        ["init", "--dir", str(tmp_path), "--non-interactive", "--lang", "tr", "--obsidian", "--project", "Polisaj"],
        output_fn=out.append,
    )
    assert rc == 0
    joined = "\n".join(out)
    assert "ExoMind çalışma alanı başlatıldı:" in joined
    assert "obsidian=açık" in joined

    ws = load_active_workspace(tmp_path)
    assert ws is not None
    dash = ws.dashboard_path.read_text(encoding="utf-8")
    assert "[[knowledge/index|Bilgi Dizini]]" in dash

    gi_lines = {ln.strip() for ln in (tmp_path / ".exomind" / ".gitignore").read_text(encoding="utf-8").splitlines()}
    assert {"session-touched.json", "*.sqlite-wal", "*.sqlite-shm"} <= gi_lines

    # 2. Importer rule token count includes `- ` prefix (matching bullet line tokens)
    (tmp_path / "CLAUDE.md").write_text(
        "- Always enforce strict type checks across all modules.\n"
        "- Never bypass automated CI validation before merging.\n",
        encoding="utf-8",
    )
    imp = import_existing_rules(ws, base_dir=tmp_path)
    counter = TiktokenCounter("cl100k_base")
    expected_tok = counter.count_tokens("- Always enforce strict type checks across all modules.") + counter.count_tokens(
        "- Never bypass automated CI validation before merging."
    )
    assert imp["rule_tokens_used"] == expected_tok

    # 3. detect_workspace_agents detects antigravity via `agy` on PATH
    orig_which = shutil.which

    def fake_which(name: str) -> str | None:
        if name == "agy":
            return "/usr/local/bin/agy"
        return orig_which(name) if name not in ("claude", "codex", "cursor", "opencode") else None

    with patch("exomind.hooks.shutil.which", side_effect=fake_which):
        agents = detect_workspace_agents(tmp_path, include_path_clis=True)
    assert "antigravity" in agents

    # 4. resolve_exomind_command always quotes full py_exe when force_python_module=True
    cli_cmd, py_exe, _ = resolve_exomind_command(force_python_module=True)
    assert cli_cmd == f'"{py_exe}" -m exomind'

    # 5. build_setup_prompt runs the setup wizard with suggestions, places vault in Documents/<Name>OS, and opens new chat
    for agent in ("claude", "codex"):
        for lang in ("en", "tr"):
            p = build_setup_prompt(agent, lang=lang)  # type: ignore[arg-type]
            assert "--import-existing" in p["prompt"]
            assert "exomind audit" in p["prompt"]
            if agent == "codex":
                assert 'trust_level = "trusted"' in p["prompt"]
            if lang == "tr":
                assert "Kurulum sihirbazını sohbet içinde çalıştır" in p["prompt"]
                assert "~/Documents/<AdSoyad>OS" in p["prompt"]
                assert "YENİ BİR SOHBET" in p["prompt"]
            else:
                assert "Run the setup wizard in chat" in p["prompt"]
                assert "~/Documents/<NameSurname>OS" in p["prompt"]
                assert "NEW CHAT" in p["prompt"]
