"""v0.7.0: uncapped additive rule lane, hook char ceiling, profile forward-compat, rule-shape lint + retier,
Turkish-aware threads, persisted vault-sync TTL, expiring memories, `<private>` stripping, path-scoped rules."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from exomind.cli import main as cli_main
from exomind.continuity import close_thread, close_threads_bulk, compact_workspace, parse_threads, upsert_thread
from exomind.contracts import MemoryTier
from exomind.doctor import run_doctor
from exomind.hooks import (
    install_agent_hooks,
    read_last_injection,
    read_session_state,
    run_post_tool,
    run_pre_compact,
    run_session_end,
    run_session_start,
    run_user_prompt,
)
from exomind.mcp_server import MCP_TOOLS, ExoMindMCPServer
from exomind.memory_policy import (
    HOOK_CONTEXT_CHAR_CEILING,
    lint_rule_text,
    parse_ttl,
    path_matches_glob,
    strip_private,
    tr_casefold,
)
from exomind.onboarding import ExoMindProfile, init_exomind_workspace, load_active_workspace, set_profile_value


@pytest.fixture(autouse=True)
def _no_update_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXOMIND_NO_UPDATE_CHECK", "1")


def _init_ws(tmp_path: Path, *, lang: str = "tr"):
    profile = ExoMindProfile(language=lang, user_name="Cem", project_name="LaneTest")
    return init_exomind_workspace(tmp_path, profile)


_TOPICS = (
    "Python", "Rust", "Go", "TypeScript", "Kotlin", "Swift", "Ruby", "Elixir", "Haskell", "Scala",
    "Lua", "Perl", "Dart", "Julia", "Zig", "Nim", "OCaml", "Erlang", "Clojure", "Fortran",
    "COBOL", "Pascal", "Ada", "Prolog", "Racket", "Crystal", "Groovy", "Solidity",
)


def _add_rules(ws, n: int, *, long: bool = False) -> list[str]:
    ids: list[str] = []
    for i in range(n):
        topic = _TOPICS[i % len(_TOPICS)]
        filler = " ve her değişiklikte birim testleri güncel tut" if long else ""
        card = ws.remember(
            f"{topic} kodunda her zaman açık tip ipuçları kullan{filler} (kural {i}).",
            force_rule=True,
            auto_supersede=False,
        )
        ids.append(card.card_id)
    return ids


# ---------------------------------------------------------------------------
# 1. Rule lane: uncapped, additive, under the hook char ceiling
# ---------------------------------------------------------------------------


def test_session_start_with_28_rules_shows_all_rules_core_and_threads(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    _add_rules(ws, 28)
    upsert_thread(ws, "LOBİ 6", "Ses kartı entegrasyonu sürüyor")
    upsert_thread(ws, "Apex Agent", "Kayıt akışı tasarımda")

    res = run_session_start(ws, budget=1000)
    block = res["context_block"]
    for topic in _TOPICS:
        assert f"{topic} kodunda her zaman" in block
    assert res["rules"]["total"] == 28
    assert res["rules"]["shown_in_full"] == 28
    assert res["rules"]["indexed"] == 0
    assert "### Core Identity" in block
    assert "### Active Threads" in block
    assert "**LOBİ 6**" in block and "**Apex Agent**" in block
    assert "rules=28/28" in block
    # Rules are additive: the dynamic budget (1000) is not consumed by the rule lane
    assert res["tokens_used"] <= 1000
    assert res["rule_tokens"] > 250
    assert len(block) <= HOOK_CONTEXT_CHAR_CEILING
    # Highest priority (newest) rule comes first
    assert block.index("Solidity") < block.index("Python kodunda")


def test_rule_lane_char_ceiling_overflow_emits_index_line(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    _add_rules(ws, 28, long=True)
    res = run_session_start(ws, budget=1000, char_ceiling=1800)
    block = res["context_block"]
    assert len(block) <= 1800
    rules = res["rules"]
    assert 0 < rules["shown_in_full"] < 28
    assert rules["indexed"] == 28 - rules["shown_in_full"]
    assert f"[+{rules['indexed']} more rules: exomind list --tier rule]" in block
    assert "- Index: " in block
    # Newest rules win the full slots
    assert "Solidity kodunda" in block
    assert any(t["section"] == "rules" for t in res["truncated_sections"])


def test_configured_rule_lane_tokens_caps_lane(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    _add_rules(ws, 10)
    set_profile_value(ws.profile, "rule_lane_tokens", 60)
    res = run_session_start(ws, budget=1000)
    assert res["rules"]["shown_in_full"] < 10
    assert "more rules: exomind list --tier rule]" in res["context_block"]


def test_pre_compact_reinjects_full_rule_lane(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    _add_rules(ws, 20)
    res = run_pre_compact(ws, budget=600)
    for topic in _TOPICS[:20]:
        assert f"{topic} kodunda" in res["context_block"]
    assert res["tokens_used"] <= 600


def test_truncated_sections_marker_and_status_row(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    ws.core_path.write_text("# Core\n\n" + "\n".join(f"- Core satırı {i} " + "x" * 60 for i in range(80)), encoding="utf-8")
    res = run_session_start(ws, budget=1000)
    assert "more lines truncated: read Core.md]" in res["context_block"]
    assert any(t["section"] == "core" for t in res["truncated_sections"])
    last = read_last_injection(ws)
    assert last is not None and last["hook"] == "session-start"
    out: list[str] = []
    assert cli_main(["status", "--dir", str(tmp_path)], output_fn=out.append) == 0
    joined = "\n".join(out)
    assert "Last Injection" in joined and "truncated: core" in joined
    assert "13 MCP tools" in joined


def test_mcp_recall_rules_do_not_starve_dynamic_cards(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path, lang="en")
    for i in range(30):
        ws.remember(
            f"Always keep {_TOPICS[i % len(_TOPICS)]} services behind the gateway number {i} with strict typing.",
            force_rule=True,
            auto_supersede=False,
        )
    ws.remember("The payments microservice listens on port 7311 behind Envoy.", force_semantic=True)
    srv = ExoMindMCPServer(base_dir=tmp_path)
    res = srv._call_tool("exomind_recall", {"query": "payments microservice port", "budget": 120})
    assert res["budget_rule_used"] > 120  # full rule lane on top of the dynamic budget
    assert any("7311" in c["text"] for c in res["selected_cards"])
    assert res["budget_dyn_used"] <= 120
    assert len(res["pinned_rules"]) == 30


# ---------------------------------------------------------------------------
# 2. Profile forward compatibility
# ---------------------------------------------------------------------------


def test_profile_unknown_keys_round_trip_and_new_keys_not_written_by_default(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    raw = yaml.safe_load(ws.profile_path.read_text(encoding="utf-8"))
    assert "rule_lane_tokens" not in raw  # 0.6.5 machines would crash on unknown keys
    raw["future_key_from_v09"] = {"nested": [1, 2]}
    ws.profile_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")

    ws2 = load_active_workspace(tmp_path)
    assert ws2 is not None
    ws2.remember("Kod yorumları Türkçe olsun.", force_rule=True)  # triggers profile save via sync_rules_files
    saved = yaml.safe_load(ws2.profile_path.read_text(encoding="utf-8"))
    assert saved["future_key_from_v09"] == {"nested": [1, 2]}
    assert "rule_lane_tokens" not in saved

    set_profile_value(ws2.profile, "rule_lane_tokens", None)  # explicit -> persisted even at default
    ws2._save_profile()
    saved = yaml.safe_load(ws2.profile_path.read_text(encoding="utf-8"))
    assert "rule_lane_tokens" in saved and saved["rule_lane_tokens"] is None
    ws3 = load_active_workspace(tmp_path)
    assert ws3 is not None and ws3.profile.rule_lane_tokens is None


# ---------------------------------------------------------------------------
# 3. Rule-shape lint, retier/demote, rules lint
# ---------------------------------------------------------------------------


def test_rule_shape_lint_demotes_status_text_and_warns_on_explicit_rule(tmp_path: Path) -> None:
    status_text = (
        "LOBİ 6 durumu: v0.6.5 yayınlandı, testler PASS. Bundan sonra deploy adımına geçilecek. "
        "Ses kartı entegrasyonu tamamlandı."
    )
    assert not lint_rule_text(status_text).ok
    assert lint_rule_text("Kod yorumları her zaman Türkçe olsun.").ok

    ws = _init_ws(tmp_path)
    auto = ws.remember(status_text)
    assert auto.tier == MemoryTier.SEMANTIC
    assert auto.metadata["importance_reason"] == "rule_shape_demoted"

    out: list[str] = []
    rc = cli_main(["remember", "Status: 2026-12-20 sprint PASS, asla geri alma.", "--rule", "--dir", str(tmp_path)], output_fn=out.append)
    assert rc == 0
    joined = "\n".join(out)
    assert "tier=rule" in joined and "[warning]" in joined and "exomind demote" in joined

    out.clear()
    rc = cli_main(
        ["remember", "Status: 2026-12-21 release PASS, asla geri alma.", "--rule", "--force", "--json", "--dir", str(tmp_path)],
        output_fn=out.append,
    )
    assert rc == 0 and json.loads(out[-1])["warnings"] == []

    out.clear()
    assert cli_main(["remember", "Python projelerinde uv kullan.", "--rule", "--dir", str(tmp_path)], output_fn=out.append) == 0
    assert "Not a rule? `exomind demote" in "\n".join(out)

    out.clear()
    assert cli_main(["rules", "lint", "--dir", str(tmp_path), "--json"], output_fn=out.append) == 0
    lint = json.loads(out[-1])
    assert lint["flagged_count"] == 2
    assert all(item["command"].startswith("exomind demote card_") for item in lint["flagged"])

    rep = run_doctor(ws, tmp_path)
    assert any("exomind demote" in r for r in rep["recommendations"])
    assert not any("Shorten Rules.md" in r for r in rep["recommendations"])


def test_retier_keeps_rules_md_db_parity_cli_and_mcp(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    keep = ws.remember("Kod yorumları Türkçe olsun.", force_rule=True)
    bad = ws.remember("Apex Agent sprint durumu: v0.3 PASS, kayıt akışı tasarımda.", force_rule=True, source="manual")

    out: list[str] = []
    assert cli_main(["demote", bad.card_id, "--dir", str(tmp_path), "--json"], output_fn=out.append) == 0
    res = json.loads(out[-1])
    assert res["new_tier"] == "semantic" and res["archived_reason"] == "retiered_to:semantic"

    ws = load_active_workspace(tmp_path)
    assert ws is not None
    rules_md = ws.rules_path.read_text(encoding="utf-8")
    assert "- Kod yorumları Türkçe olsun." in rules_md
    assert "- Apex Agent sprint durumu" not in rules_md
    new_card = ws.sqlite_store.get_card(res["new_card_id"])
    assert new_card is not None and new_card.tier == MemoryTier.SEMANTIC
    assert new_card.metadata["source"] == "manual" and new_card.metadata["retiered_from"] == bad.card_id
    assert "retiered_to:semantic" in (ws.archive_dir / "forgotten.md").read_text(encoding="utf-8")
    rep = run_doctor(ws, tmp_path)
    assert rep["checks"]["rules_parity_ok"] is True

    # Promote back via MCP
    srv = ExoMindMCPServer(base_dir=tmp_path)
    assert "exomind_retier" in {t["name"] for t in MCP_TOOLS} and len(MCP_TOOLS) == 13
    back = srv._call_tool("exomind_retier", {"id": res["new_card_id"], "tier": "rule"})
    assert back["new_tier"] == "rule"
    ws = load_active_workspace(tmp_path)
    assert ws is not None
    assert "Apex Agent sprint durumu" in ws.rules_path.read_text(encoding="utf-8")
    assert run_doctor(ws, tmp_path)["checks"]["rules_parity_ok"] is True
    with pytest.raises(ValueError):
        ws.retier_card(keep.card_id, "rule")


def test_rule_lint_length_threshold_is_script_aware() -> None:
    tr_rule = (
        "Cem ile konuşurken samimi, kısa, direkt ve akıcı Türkçe kullan; kurumsal dolgu, gereksiz özür ve "
        "uzun girişlerden kaçın, teknik terimleri gerektiğinde İngilizce bırak, örnekleri somut tut, cevapları şişirme"
    )
    en_rule = (
        "When talking to the user always be warm, short, direct and fluent; avoid corporate filler, needless "
        "apologies and long introductions, keep technical terms in English where needed, keep examples concrete, "
        "prefer bullet-free prose, never pad answers, keep headings short, end each reply with one clear "
        "conclusion and avoid repeating the question back to the user"
    )
    tr_res, en_res = lint_rule_text(tr_rule), lint_rule_text(en_rule)
    assert 60 < tr_res.tokens <= 100 and tr_res.ok
    assert en_res.tokens > 60 and not en_res.ok


def test_importer_reuses_rule_shape_lint() -> None:
    from exomind.importer import is_constraint_item

    assert is_constraint_item("Never push directly to main without CI green.")
    assert not is_constraint_item("Always ship v0.7.0 by 2026-12-30; status: tests PASS. Then deploy. Then announce.")


# ---------------------------------------------------------------------------
# 4. User-prompt hook: durable directives only, cheap gate
# ---------------------------------------------------------------------------


def test_user_prompt_rule_notice_only_for_durable_directives(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    assert run_user_prompt(ws, prompt="Bu fonksiyon her zaman None mu döndürüyor?")["rule_reminder"] is False
    assert run_user_prompt(ws, prompt="Does this API always return JSON or never?")["rule_reminder"] is False
    res = run_user_prompt(ws, prompt="Bundan sonra commit mesajlarını İngilizce yaz.")
    assert res["rule_reminder"] is True
    assert "düz `exomind remember" in res["context_block"]
    assert run_user_prompt(ws, prompt="From now on, stop doing force pushes.")["rule_reminder"] is True
    long_prompt = "Bundan sonra " + ("çok uzun bir açıklama " * 30)
    assert run_user_prompt(ws, prompt=long_prompt)["rule_reminder"] is False


def test_user_prompt_skips_full_recall_when_cheap_gate_finds_nothing(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    ws.remember("Redis cache port 6390 olarak ayarlandı.", force_semantic=True)
    with patch.object(type(ws), "recall", side_effect=AssertionError("full recall must be skipped")):
        res = run_user_prompt(ws, prompt="zzqx qqvv tamamen alakasız kelimeler")
    assert res["recalled_count"] == 0


# ---------------------------------------------------------------------------
# 5. Threads: Turkish-aware, fuzzy, reopen, bulk close
# ---------------------------------------------------------------------------


def test_turkish_dotted_i_thread_upsert_and_close(tmp_path: Path) -> None:
    assert tr_casefold("LOBİ 6") == tr_casefold("lobi 6") == tr_casefold("LOBI 6")
    ws = _init_ws(tmp_path)
    upsert_thread(ws, "LOBİ 6", "Ses kartı")
    res = upsert_thread(ws, "lobi 6", "Ses kartı tamam, deploy sırada")
    assert res["action"] == "updated" and res["title"] == "LOBİ 6"
    items = parse_threads(ws.threads_path.read_text(encoding="utf-8"))
    assert [t.title for t in items if t.section == "open"] == ["LOBİ 6"]

    closed = close_thread(ws, "lobi 6", note="bitti")
    assert closed["action"] == "closed" and closed["title"] == "LOBİ 6"
    items = parse_threads(ws.threads_path.read_text(encoding="utf-8"))
    assert [t.title for t in items if t.section == "closed"] == ["LOBİ 6"]


def test_fuzzy_title_is_suggestion_only_and_reopen_moves_closed_thread_to_open(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    upsert_thread(ws, "HyperFrames köprüsü", "taslak")
    fz = upsert_thread(ws, "Hyperframes kopriisu", "ilerliyor")
    # Near-duplicate never overwrites: a new thread is inserted and the close match is suggested
    assert fz["action"] == "inserted" and fz["similar_to"] == "HyperFrames köprüsü"
    # Numbers are identity: not even suggested across "Sprint 6" / "Sprint 7"
    upsert_thread(ws, "Sprint 6 planı", "a")
    s7 = upsert_thread(ws, "Sprint 7 planı", "b")
    assert s7["action"] == "inserted" and s7["similar_to"] is None

    close_thread(ws, "HyperFrames köprüsü")
    re_open = upsert_thread(ws, "hyperframes köprüsü", "yeniden açıldı")
    assert re_open["action"] == "reopened"
    items = parse_threads(ws.threads_path.read_text(encoding="utf-8"))
    hf = [t for t in items if t.title == "HyperFrames köprüsü"]
    assert len(hf) == 1 and hf[0].section == "open" and hf[0].state == "yeniden açıldı"


def test_bulk_close_stale_and_match_with_dry_run(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    old = datetime.now(timezone.utc) - timedelta(days=40)
    upsert_thread(ws, "Eski konu", "unutuldu", now_dt=old)
    upsert_thread(ws, "LOBİ 6", "aktif")
    upsert_thread(ws, "LOBİ 7", "aktif")

    dry = close_threads_bulk(ws, stale_days=30, dry_run=True)
    assert dry["matched_count"] == 1 and dry["closed_count"] == 0
    out: list[str] = []
    assert cli_main(["thread", "close", "--match", "lobi*", "--dir", str(tmp_path), "--json"], output_fn=out.append) == 0
    assert json.loads(out[-1])["closed_count"] == 2
    assert close_threads_bulk(ws, stale_days=30)["closed"] == ["Eski konu"]
    assert not [t for t in parse_threads(ws.threads_path.read_text(encoding="utf-8")) if t.section == "open"]


def test_compact_closed_days_keeps_recently_closed(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    old = datetime.now(timezone.utc) - timedelta(days=60)
    upsert_thread(ws, "Çok eski", "x", status="closed", now_dt=old)
    upsert_thread(ws, "Yeni kapanan", "y", status="closed")
    res = compact_workspace(ws, closed_older_than_days=30)
    assert res["archived_closed_threads"] == 1 and res["kept_closed_threads"] == 1
    text = ws.threads_path.read_text(encoding="utf-8")
    assert "### Yeni kapanan" in text and "### Çok eski" not in text


def test_hygiene_notice_names_fix_commands(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    for j in range(12):
        upsert_thread(ws, f"Konu {j}", f"durum {j}")
    res = run_session_start(ws, budget=1000)
    notice = res["hygiene_notice"] or ""
    assert "exomind thread close --stale-days" in notice and "exomind compact" in notice
    # Compact rendering keeps every open thread visible
    for j in range(12):
        assert f"**Konu {j}**" in res["context_block"]


# ---------------------------------------------------------------------------
# 6. Vault sync TTL across processes
# ---------------------------------------------------------------------------


def test_vault_sync_ttl_persists_across_workspace_objects(tmp_path: Path) -> None:
    """Deterministic: injected wall clock + fingerprint (real fingerprint stability is tested separately)."""
    _init_ws(tmp_path, lang="en")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "telemetry.md").write_text("# Telemetry\n\nPipeline uses OTLP.\n", encoding="utf-8")

    from exomind import vault_index

    real_sync = vault_index.sync_vault_docs
    calls: list[int] = []
    clock = {"now": 1_000_000.0}
    fingerprint = {"value": "fp-1"}

    def _counting(ws):
        calls.append(1)
        return real_sync(ws)

    with patch.object(vault_index, "sync_vault_docs", side_effect=_counting), patch.object(
        vault_index, "_wall_clock", side_effect=lambda: clock["now"]
    ), patch.object(vault_index, "vault_dir_fingerprint", side_effect=lambda *_a: fingerprint["value"]):
        ws1 = load_active_workspace(tmp_path)
        assert ws1 is not None and vault_index.search_vault_docs(ws1, "telemetry pipeline")
        assert len(calls) == 1

        # A new hook process = new workspace object, still inside the persisted TTL
        clock["now"] += vault_index._VAULT_SYNC_TTL_SECONDS - 1
        ws2 = load_active_workspace(tmp_path)
        assert ws2 is not None and vault_index.search_vault_docs(ws2, "telemetry pipeline")
        assert len(calls) == 1

        # Past the TTL with an unchanged fingerprint: no walk
        clock["now"] += vault_index._VAULT_SYNC_TTL_SECONDS + 1
        ws3 = load_active_workspace(tmp_path)
        assert ws3 is not None
        vault_index.search_vault_docs(ws3, "telemetry")
        assert len(calls) == 1

        # Fingerprint changes (new folder/note) -> full sync picks up the new note
        (tmp_path / "notes" / "sub").mkdir()
        (tmp_path / "notes" / "sub" / "otlp.md").write_text("# OTLP exporter\n", encoding="utf-8")
        fingerprint["value"] = "fp-2"
        clock["now"] += vault_index._VAULT_SYNC_TTL_SECONDS + 1
        ws4 = load_active_workspace(tmp_path)
        assert ws4 is not None
        hits = vault_index.search_vault_docs(ws4, "OTLP exporter")
        assert len(calls) == 2
        assert any(h.path.endswith("otlp.md") for h in hits)

        # Unchanged fingerprint but past the max staleness window -> periodic full rescan
        clock["now"] += vault_index._VAULT_FULL_RESCAN_SECONDS + 1
        ws5 = load_active_workspace(tmp_path)
        assert ws5 is not None
        vault_index.search_vault_docs(ws5, "telemetry")
        assert len(calls) == 3


def test_vault_dir_fingerprint_stable_across_reads_and_ignores_exomind_writes(tmp_path: Path) -> None:
    """Regression: Windows DirEntry.stat() serves lazily-updated NTFS parent-index mtimes for new folders."""
    from exomind import vault_index

    ws = _init_ws(tmp_path, lang="en")
    for i in range(10):
        sub = tmp_path / f"notes{i}" / "deep"
        sub.mkdir(parents=True)
        (sub / f"n{i}.md").write_text(f"# Note {i}\n", encoding="utf-8")
        fp1 = vault_index.vault_dir_fingerprint(ws.project_root, ws.workspace_dir)
        vault_index.sync_vault_docs(ws)  # reads every new folder/file
        assert vault_index.vault_dir_fingerprint(ws.project_root, ws.workspace_dir) == fp1

    fp = vault_index.vault_dir_fingerprint(ws.project_root, ws.workspace_dir)
    ws.remember("Fingerprint must ignore ExoMind's own writes.", force_rule=True)
    run_session_end(ws, summary="Wrote receipts, daily log and session state.")
    assert vault_index.vault_dir_fingerprint(ws.project_root, ws.workspace_dir) == fp


# ---------------------------------------------------------------------------
# 7. Expiring memories
# ---------------------------------------------------------------------------


def test_expiring_memories_hidden_from_recall_and_session_start(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path, lang="en")
    past = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
    out: list[str] = []
    assert cli_main(
        ["remember", "Staging database password rotates on Friday.", "--expires", past, "--semantic", "--dir", str(tmp_path), "--json"],
        output_fn=out.append,
    ) == 0
    expired_id = json.loads(out[-1])["card_id"]
    out.clear()
    assert cli_main(
        ["remember", "Never deploy on Friday during the freeze.", "--rule", "--ttl", "2w", "--dir", str(tmp_path), "--json"],
        output_fn=out.append,
    ) == 0
    live_rule = json.loads(out[-1])
    assert live_rule["expires_at"] > datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ws.remember("Always pin dependencies with hashes.", force_rule=True, expires_at="2000-01-01T00:00:00Z")

    ws = load_active_workspace(tmp_path)
    assert ws is not None
    dec = ws.recall("staging database password Friday")
    assert expired_id not in {c.card_id for c in dec.selected_cards}
    dec_all = ws.recall("staging database password Friday", show_expired=True)
    assert expired_id in {c.card_id for c in dec_all.selected_cards}

    block = run_session_start(ws, budget=1000)["context_block"]
    assert "Never deploy on Friday" in block
    assert "pin dependencies with hashes" not in block

    card_md = next(ws.cards_dir.rglob(f"{expired_id}.md")).read_text(encoding="utf-8")
    assert '"expires_at"' in card_md

    from exomind.audit import run_audit

    audit = run_audit(ws, no_git=True)
    assert sum(1 for f in audit["findings"] if f["code"] == "EXPIRED_MEMORY") == 2
    assert any("expired" in w for w in run_doctor(ws, tmp_path)["warnings"])

    res = compact_workspace(ws, archive_expired=True)
    assert len(res["archived_expired_cards"]) == 2
    assert "pin dependencies with hashes" not in ws.rules_path.read_text(encoding="utf-8").split("##")[0]

    with pytest.raises(ValueError):
        parse_ttl("7 days")


def test_mcp_remember_accepts_expires_at_and_ttl(tmp_path: Path) -> None:
    _init_ws(tmp_path, lang="en")
    srv = ExoMindMCPServer(base_dir=tmp_path)
    res = srv._call_tool("exomind_remember", {"text": "Demo token valid for the workshop.", "expires_at": "2099-01-02"})
    assert res["expires_at"] == "2099-01-02T23:59:59Z"
    res2 = srv._call_tool("exomind_remember", {"text": "Temporary feature flag is on.", "ttl": "12h"})
    assert res2["expires_at"]


# ---------------------------------------------------------------------------
# 8. <private> stripping
# ---------------------------------------------------------------------------


def test_private_tags_are_stripped_before_persistence(tmp_path: Path) -> None:
    assert strip_private("a <PRIVATE>sır\nçok gizli</Private> b") == "a [private] b"
    assert strip_private("x <private>unterminated secret") == "x [private]"

    ws = _init_ws(tmp_path, lang="en")
    card = ws.remember("API host is api.example.com <private>token=sk-live-123</private> in prod.")
    assert "sk-live-123" not in card.text and "[private]" in card.text
    with pytest.raises(ValueError):
        ws.remember("<private>only secret</private>")

    srv = ExoMindMCPServer(base_dir=tmp_path)
    mres = srv._call_tool("exomind_remember", {"text": "Wifi is <private>hunter2</private> at office."})
    assert "hunter2" not in mres["text"]

    end = run_session_end(
        ws,
        summary="Fixed login <private>password=swordfish</private> flow.",
        facts=["DB user is admin <private>pw=letmein</private>."],
        decisions=["Rotate <private>key-abc</private> monthly"],
    )
    vault_text = "\n".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in ws.workspace_dir.rglob("*.md")
    )
    for secret in ("sk-live-123", "hunter2", "swordfish", "letmein", "key-abc"):
        assert secret not in vault_text
    assert end["facts_stored"]

    up = run_user_prompt(ws, prompt="What is the API host? <private>my-secret-q</private>")
    assert "my-secret-q" not in json.dumps(up)


# ---------------------------------------------------------------------------
# 9. Path-scoped rules
# ---------------------------------------------------------------------------


def test_path_scoped_rules_injected_once_per_session(tmp_path: Path) -> None:
    assert path_matches_glob("src/exomind/hooks.py", "src/**/*.py")
    assert path_matches_glob("src/app.py", "src/**/*.py")
    assert not path_matches_glob("docs/a/b.md", "docs/*.md")
    assert path_matches_glob("a/b/README.md", "*.md")

    ws = _init_ws(tmp_path, lang="en")
    ws.remember("Keep code comments in English.", force_rule=True)
    out: list[str] = []
    assert cli_main(
        ["remember", "Use pathlib instead of os.path.", "--paths", "src/**/*.py", "--dir", str(tmp_path), "--json"],
        output_fn=out.append,
    ) == 0
    scoped = json.loads(out[-1])
    assert scoped["tier"] == "rule" and scoped["paths"] == ["src/**/*.py"]

    ws = load_active_workspace(tmp_path)
    assert ws is not None
    ss = run_session_start(ws, budget=1000, stdin_payload={"session_id": "s1"})
    assert "Keep code comments in English." in ss["context_block"]
    assert "Use pathlib instead of os.path." not in ss["context_block"]
    assert ss["rules"]["path_scoped_deferred"] == 1

    miss = run_post_tool(ws, files=["README.md"], stdin_payload={"session_id": "s1"})
    assert miss["context_block"] == ""
    hit = run_post_tool(ws, files=["src/pkg/mod.py"], stdin_payload={"session_id": "s1"})
    assert "Use pathlib instead of os.path." in hit["context_block"]
    assert hit["scoped_rules"] == [scoped["card_id"]]
    again = run_post_tool(ws, files=["src/other.py"], stdin_payload={"session_id": "s1"})
    assert again["context_block"] == ""
    assert scoped["card_id"] in read_session_state(ws, "s1")["scoped_rules_delivered"]

    # A different session gets it again, here via a prompt that names a matching path
    up = run_user_prompt(ws, prompt="Please refactor src/exomind/cli.py for readability", stdin_payload={"session_id": "s2"})
    assert "Use pathlib instead of os.path." in up["context_block"]

    # CLI post-tool hook emits additionalContext for Claude
    out.clear()
    assert cli_main(
        ["hook", "post-tool", "--harness", "claude", "--dir", str(tmp_path)],
        output_fn=out.append,
        stdin_text=json.dumps({"session_id": "s3", "tool_input": {"file_path": str(tmp_path / "src" / "x.py")}}),
    ) == 0
    payload = json.loads(out[-1])
    assert "Use pathlib" in payload["hookSpecificOutput"]["additionalContext"]
    assert payload["hookSpecificOutput"]["hookEventName"] == "PostToolUse"


# ---------------------------------------------------------------------------
# 10. Codex installer: additionalContextLimit
# ---------------------------------------------------------------------------


def test_codex_hooks_request_full_additional_context(tmp_path: Path) -> None:
    _init_ws(tmp_path, lang="en")
    install_agent_hooks(tmp_path, agent="codex")
    data = json.loads((tmp_path / ".codex" / "hooks.json").read_text(encoding="utf-8"))
    ss = data["hooks"]["SessionStart"][0]["hooks"][0]
    assert ss["additionalContextLimit"] == 0
    assert "additionalContextLimit" not in data["hooks"]["Stop"][0]["hooks"][0]
