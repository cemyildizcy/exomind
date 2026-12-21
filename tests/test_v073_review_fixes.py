"""v0.7.3 independent-review fixes (F1-F4, F6, F7, L1-L3, F11, F12) regression suite."""

from __future__ import annotations

import os

import json
import re
import time
from pathlib import Path

import pytest

from exomind.bridge import install_bridge, run_bridge_event
from exomind.cli import main as cli_main
from exomind.continuity import upsert_last_session_card, upsert_thread
from exomind.hooks import (
    is_continuity_only_query,
    is_continuity_query,
    read_session_state,
    run_post_tool,
    run_session_end,
    run_session_start,
    run_user_prompt,
    write_session_state,
)
from exomind.onboarding import ExoMindProfile, init_exomind_workspace

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _no_update_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXOMIND_NO_UPDATE_CHECK", "1")
    monkeypatch.delenv("EXOMIND_NO_RECEIPT_REMINDER", raising=False)
    monkeypatch.delenv("EXOMIND_RECEIPT_REMINDER", raising=False)


def _ws(root: Path, *, lang: str = "tr", project: str = "CemYildiz"):
    return init_exomind_workspace(root, ExoMindProfile(language=lang, user_name="Cem", project_name=project))


_TR_CARDS = (
    "Docker Compose ile Postgres ve Redis servislerini ayağa kaldırdık; volume yolu Windows için düzeltildi.",
    "Veritabanı olarak SQLite seçildi; FTS5 indeksi ile hızlı arama yapılıyor.",
    "Tez danışmanı ile görüşme: tez konusu olarak hafıza sistemleri onaylandı.",
    "Cem günde en fazla 2 fincan kahve içiyor; akşam kahve uykusunu bozuyor.",
    "Rover motor sürücüsü CAN bus 500 kbps kullanıyor.",
)


def _seed_tr(ws) -> None:
    for text in _TR_CARDS:
        ws.remember(text, force_semantic=True)
    upsert_last_session_card(ws, "ExoMind v0.7.2 GitHub yayını tamamlandı.", session_id="seed-ls-1")
    upsert_thread(ws, "Hook Parity", "8 pillar uygulanıyor", status="open")


# ---------------------------------------------------------------------------
# F1: continuity phrase + substantive topic -> handoff AND recall
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prompt", "needle"),
    [
        ("Docker konusunda ne yaptık?", "Docker Compose"),
        ("son oturumda veritabanı için ne karar verdik?", "SQLite"),
        ("Docker için ne yapmıştık", "Docker Compose"),
        ("son durum nedir tez danışmanı ile", "Tez danışmanı"),
    ],
)
def test_f1_continuity_with_topic_recalls_cards_and_handoff(tmp_path: Path, prompt: str, needle: str) -> None:
    ws = _ws(tmp_path)
    _seed_tr(ws)
    assert is_continuity_query(prompt) is True
    assert is_continuity_only_query(prompt) is False
    res = run_user_prompt(ws, prompt=prompt, stdin_payload={"session_id": "f1-" + str(abs(hash(prompt)))})
    assert res["recalled_count"] >= 1, res["context_block"]
    assert needle in res["context_block"]
    assert "Latest Session Handoff" in res["context_block"]
    # precision: the unrelated Rover card never rides along
    assert "Rover" not in res["context_block"]
    assert len(res["context_block"]) <= 9_500


def test_f1_pure_continuity_stays_handoff_only(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    _seed_tr(ws)
    for prompt in ("nerede kaldık?", "kaldıgın yerden devam et limiti fulledim", "son oturumda ne yaptık?", "where were we"):
        assert is_continuity_only_query(prompt) is True, prompt
        res = run_user_prompt(ws, prompt=prompt, stdin_payload={"session_id": "f1-pure"})
        assert res.get("continuity_routed") is True
        assert res["recalled_count"] == 0
        assert "Latest Session Handoff" in res["context_block"]
        assert "Docker" not in res["context_block"]


def test_f1_session_start_query_with_continuity_and_topic_recalls(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    _seed_tr(ws)
    res = run_session_start(ws, query="Docker konusunda ne yaptık?", budget=1200)
    assert "Docker Compose" in res["context_block"]
    res_pure = run_session_start(ws, query="nerede kaldık?", budget=1200)
    assert res_pure["recalled_count"] == 0


# ---------------------------------------------------------------------------
# F3: Turkish inflection in the overlap gate (precision kept)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prompt", "needle"),
    [
        ("veritabanı seçimini hatırlıyor musun", "SQLite"),
        ("kahve içmeli miyim", "kahve"),
        ("tez danışmanımla görüşmede ne konuştuk", "Tez danışmanı"),
    ],
)
def test_f3_turkish_inflected_questions_recall_right_card(tmp_path: Path, prompt: str, needle: str) -> None:
    ws = _ws(tmp_path)
    _seed_tr(ws)
    res = run_user_prompt(ws, prompt=prompt, stdin_payload={"session_id": "f3-" + str(abs(hash(prompt)))})
    assert res["recalled_count"] >= 1, res
    assert needle in res["context_block"]
    assert "Rover" not in res["context_block"]


@pytest.mark.parametrize(
    "prompt",
    [
        "kahvaltıda ne yiyelim bugün",
        "frontend tipografi kontrol listesi nedir",
        "motosiklet ehliyeti için hangi belgeler gerekiyor",
    ],
)
def test_f3_unrelated_turkish_questions_stay_filtered(tmp_path: Path, prompt: str) -> None:
    ws = _ws(tmp_path)
    _seed_tr(ws)
    res = run_user_prompt(ws, prompt=prompt, stdin_payload={"session_id": "f3-neg"})
    assert res["recalled_count"] == 0, res["context_block"]


def test_f3_single_accidental_overlap_in_long_query_still_filtered(tmp_path: Path) -> None:
    ws = _ws(tmp_path, lang="en")
    ws.remember("Coffee beans from Ethiopia roasted on Monday.", force_semantic=True)
    res = run_user_prompt(
        ws, prompt="Explain Monday deployment checklist for frontend typography.", stdin_payload={"session_id": "f3-en"}
    )
    assert "Ethiopia" not in res["context_block"]


# ---------------------------------------------------------------------------
# F4: 20-minute topic anchor re-injected on deictic follow-ups
# ---------------------------------------------------------------------------


def test_f4_topic_anchor_reinjected_for_deictic_followup_within_ttl(tmp_path: Path) -> None:
    ws = _ws(tmp_path, lang="en")
    ws.remember("ADR-0007 specifies PostgreSQL advisory locks on port 5432 for billing worker.", force_semantic=True)
    first = run_user_prompt(ws, prompt="Check ADR-0007 status please", stdin_payload={"session_id": "anc-1"})
    assert "5432" in first["context_block"]

    # G3: the anchored card is still in context (already delivered) -> no duplicate re-injection
    same = run_user_prompt(ws, prompt="bunu yap", stdin_payload={"session_id": "anc-1"})
    assert same.get("abstain_reason") == "reference_only"
    assert "5432" not in same["context_block"]

    # After compaction the delivered set is reset, so the follow-up re-surfaces the anchored card
    from exomind.hooks import run_pre_compact

    run_pre_compact(ws, stdin_payload={"session_id": "anc-1"})
    follow = run_user_prompt(ws, prompt="bunu yap", stdin_payload={"session_id": "anc-1"})
    assert follow.get("anchor_reinjected") == 1
    assert "Topic Anchor" in follow["context_block"]
    assert "5432" in follow["context_block"]

    run_pre_compact(ws, stdin_payload={"session_id": "anc-1"})
    cont = run_user_prompt(ws, prompt="devam et lütfen", stdin_payload={"session_id": "anc-1"})
    assert "5432" in cont["context_block"]
    run_pre_compact(ws, stdin_payload={"session_id": "anc-1"})

    # Plain acknowledgements do not re-inject
    ack = run_user_prompt(ws, prompt="teşekkürler kanka", stdin_payload={"session_id": "anc-1"})
    assert "5432" not in ack["context_block"]

    # Expired anchor (> 20 min) is cleared and nothing is re-injected
    st = read_session_state(ws, "anc-1")
    st["topic_anchor_at"] = time.time() - 1300
    write_session_state(ws, "anc-1", st)
    late = run_user_prompt(ws, prompt="bunu yap", stdin_payload={"session_id": "anc-1"})
    assert "5432" not in late["context_block"]
    assert read_session_state(ws, "anc-1")["topic_anchor_ids"] == []


def test_f4_anchor_is_per_session(tmp_path: Path) -> None:
    ws = _ws(tmp_path, lang="en")
    ws.remember("ADR-0007 specifies PostgreSQL advisory locks on port 5432 for billing worker.", force_semantic=True)
    run_user_prompt(ws, prompt="Check ADR-0007 status please", stdin_payload={"session_id": "anc-a"})
    other = run_user_prompt(ws, prompt="bunu yap", stdin_payload={"session_id": "anc-b"})
    assert "5432" not in other["context_block"]


# ---------------------------------------------------------------------------
# F2: passive SessionEnd records real conversation/decision sessions
# ---------------------------------------------------------------------------


def _write_transcript(path: Path, records: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    return path


def test_f2_passive_session_end_records_decision_from_transcript(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    tr = _write_transcript(
        tmp_path / "decision.jsonl",
        [
            {"type": "user", "message": {"role": "user", "content": "Veritabanı için SQLite mı Postgres mi kullanalım?"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "Karar: yerel-first mimari olduğu için SQLite + FTS5 kullanıyoruz; "
                            "Postgres geçişini sunucu sürümüne erteledik.",
                        }
                    ],
                },
            },
            {"type": "user", "message": {"role": "user", "content": "<command-name>/exit</command-name>"}},
            {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Görüşürüz!"}]}},
        ],
    )
    out: list[str] = []
    rc = cli_main(
        ["hook", "session-end", "--harness", "claude", "--dir", str(tmp_path)],
        output_fn=out.append,
        stdin_text=json.dumps(
            {"session_id": "dec-session-1", "hook_event_name": "SessionEnd", "transcript_path": str(tr)}
        ),
    )
    assert rc == 0 and json.loads(out[-1]) == {}
    ls_text = ws.last_session_path.read_text(encoding="utf-8")
    assert "SQLite + FTS5" in ls_text
    assert "Görüşürüz" not in ls_text
    assert list((ws.workspace_dir / "receipts").glob("*"))


def test_f2_passive_session_end_skips_ack_only_and_already_receipted(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    before = ws.last_session_path.read_text(encoding="utf-8")
    tr = _write_transcript(
        tmp_path / "ack.jsonl",
        [
            {"type": "user", "message": {"role": "user", "content": "selam"}},
            {
                "type": "assistant",
                "message": {"role": "assistant", "content": [{"type": "text", "text": "Merhaba! Nasıl yardımcı olabilirim bugün?"}]},
            },
        ],
    )
    res = run_session_end(
        ws,
        stdin_payload={"session_id": "ack-1", "hook_event_name": "SessionEnd", "transcript_path": str(tr)},
        harness="claude",
    )
    assert res["skipped"] is True and res["reason"] == "passive_session_end"
    assert ws.last_session_path.read_text(encoding="utf-8") == before

    # A session that already wrote an explicit handoff is not overwritten by the passive extractor
    run_session_end(ws, summary="Explicit handoff: tez planı hazırlandı ve danışmana gönderildi.", session_id="exp-1")
    tr2 = _write_transcript(
        tmp_path / "exp.jsonl",
        [
            {"type": "user", "message": {"role": "user", "content": "Tez planını danışmana gönderelim mi?"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Plan danışmana gönderildi, haftaya pazartesi geri dönüş bekleniyor."}],
                },
            },
        ],
    )
    res2 = run_session_end(
        ws,
        stdin_payload={"session_id": "exp-1", "hook_event_name": "SessionEnd", "transcript_path": str(tr2)},
        harness="claude",
    )
    assert res2["skipped"] is True
    ls_text = ws.last_session_path.read_text(encoding="utf-8")
    assert "Explicit handoff" in ls_text
    assert "haftaya pazartesi" not in ls_text


def test_f2_passive_session_end_respects_optout(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    before = ws.last_session_path.read_text(encoding="utf-8")
    run_user_prompt(ws, prompt="Bunu kaydetme [no-memory]", stdin_payload={"session_id": "opt-1"})
    tr = _write_transcript(
        tmp_path / "opt.jsonl",
        [
            {"type": "user", "message": {"role": "user", "content": "Gizli maaş pazarlığı stratejisini konuşalım."}},
            {
                "type": "assistant",
                "message": {"role": "assistant", "content": [{"type": "text", "text": "Strateji: önce teklif bekle, sonra yüzde on beş fazlasını iste."}]},
            },
        ],
    )
    res = run_session_end(
        ws, stdin_payload={"session_id": "opt-1", "transcript_path": str(tr)}, harness="claude"
    )
    assert res["skipped"] is True
    assert ws.last_session_path.read_text(encoding="utf-8") == before


# ---------------------------------------------------------------------------
# F6 + L1 + F7: bridge rule lane, quoted session id, workspace requirement
# ---------------------------------------------------------------------------


def _bridge_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo_name: str = "my app"):
    fake_home = tmp_path / "home"
    projects = fake_home / "Projects"
    vault = projects / "Vault"
    ext_repo = projects / repo_name
    for d in (vault, ext_repo / ".git"):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    ws = _ws(vault, lang="en", project="MainVault")
    return fake_home, projects, vault, ext_repo, ws


def test_f6_bridge_rule_lane_not_cut_by_context_chars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _home, projects, vault, ext_repo, ws = _bridge_env(tmp_path, monkeypatch, repo_name="my-app")
    for i in range(30):
        ws.remember(f"Global rule number {i:02d}: always keep module {i:02d} deterministic and documented.", force_rule=True)
    proj_dir = vault / "🏰 300-Projects" / "my-app"
    proj_dir.mkdir(parents=True, exist_ok=True)
    (proj_dir / "Kurallar.md").write_text("# my-app Kurallari\n- REST v1 uclari geriye uyumlu kalir.\n", encoding="utf-8")
    out = json.loads(
        run_bridge_event(
            vault=vault,
            harness="claude",
            project_roots=[projects],
            project_slug=ws.dialogue_id,
            context_chars=1800,
            raw_stdin=json.dumps({"hook_event_name": "SessionStart", "session_id": "b1", "cwd": str(ext_repo)}),
        )
    )
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "...[truncated]" not in ctx
    assert "REST v1 uclari geriye uyumlu kalir." in ctx
    assert "Global rule number 29" in ctx or "more rules: exomind list --tier rule" in ctx
    assert len(ctx) <= 9_500


def test_l1_bridge_session_id_quoted_when_repo_path_has_spaces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _home, projects, vault, ext_repo, ws = _bridge_env(tmp_path, monkeypatch, repo_name="my app")
    common = dict(vault=vault, harness="claude", project_roots=[projects], project_slug=ws.dialogue_id)
    start = json.loads(
        run_bridge_event(
            **common, raw_stdin=json.dumps({"hook_event_name": "SessionStart", "session_id": "s1", "cwd": str(ext_repo)})
        )
    )
    ctx = start["hookSpecificOutput"]["additionalContext"]
    assert re.search(r'--session-id "bridge:[^"]*my app[^"]*:s1"', ctx), ctx
    run_bridge_event(
        **common, raw_stdin=json.dumps({"hook_event_name": "PostToolUse", "session_id": "s1", "cwd": str(ext_repo)})
    )
    stop = json.loads(
        run_bridge_event(**common, raw_stdin=json.dumps({"hook_event_name": "Stop", "session_id": "s1", "cwd": str(ext_repo)}))
    )
    m = re.search(r'--session-id "([^"]+)"', stop["reason"])
    assert m and "my app" in m.group(1)
    # The quoted id round-trips through `exomind receipt` and closes the bridge gate
    rc = cli_main(
        ["receipt", "--dir", str(vault), "--session-id", m.group(1), "--summary", "Bridge work recorded"],
        output_fn=lambda _: None,
    )
    assert rc == 0
    again = run_bridge_event(
        **common, raw_stdin=json.dumps({"hook_event_name": "Stop", "session_id": "s1", "cwd": str(ext_repo)})
    )
    assert again == "{}"


def test_f7_bridge_install_requires_exomind_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    projects = fake_home / "Projects"
    not_a_vault = fake_home / "random-folder"
    for d in (projects, not_a_vault):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    with pytest.raises(ValueError, match="ExoMind workspace"):
        install_bridge(not_a_vault, [projects], agents=("claude",), home=fake_home)
    out: list[str] = []
    rc = cli_main(
        ["bridge", "install", "--vault", str(not_a_vault), "--project-root", str(projects), "--agent", "claude"],
        output_fn=out.append,
    )
    assert rc != 0
    assert any("ExoMind workspace" in line for line in out)
    assert not (fake_home / ".claude" / "settings.json").exists()


def test_f7_bridge_install_from_vault_subfolder_binds_to_vault_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home, projects, vault, _ext, ws = _bridge_env(tmp_path, monkeypatch, repo_name="my-app")
    sub = vault / "📥 000-Inbox"
    sub.mkdir(parents=True, exist_ok=True)
    res = install_bridge(sub, [projects], agents=("claude",), project_slug=ws.dialogue_id, home=fake_home)
    assert Path(res["vault"]) == vault.resolve()


# ---------------------------------------------------------------------------
# L2: final hook output never exceeds the 9,500-char ceiling
# ---------------------------------------------------------------------------


def test_l2_post_tool_and_antigravity_notice_respect_char_ceiling(tmp_path: Path) -> None:
    ws = _ws(tmp_path, lang="en")
    for i in range(40):
        ws.remember(
            f"Scoped rule {i:02d}: " + ("keep python modules tidy and typed " * 8),
            force_rule=True,
            paths="src/**/*.py",
        )
    pt = run_post_tool(ws, stdin_payload={"session_id": "big-1", "tool_input": {"file_path": "src/a.py"}})
    assert len(pt["context_block"]) <= 9_500

    # Antigravity: a huge queued notice + SessionStart context must still be capped on the final output
    out_pt: list[str] = []
    cli_main(
        ["hook", "post-tool", "--harness", "antigravity", "--dir", str(tmp_path)],
        output_fn=out_pt.append,
        stdin_text=json.dumps({"conversationId": "ag-big", "tool_input": {"file_path": "src/b.py"}}),
    )
    out_ss: list[str] = []
    cli_main(
        ["hook", "pre-invocation", "--harness", "antigravity", "--dir", str(tmp_path)],
        output_fn=out_ss.append,
        stdin_text=json.dumps({"conversationId": "ag-big", "invocationNum": 0, "lastUserInput": "python modules check"}),
    )
    msg = json.loads(out_ss[-1])["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert len(msg) <= 9_500


# ---------------------------------------------------------------------------
# L3: Last-Session title keeps dotted versions
# ---------------------------------------------------------------------------


def test_l3_last_session_title_keeps_version_dots(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    upsert_last_session_card(ws, "ExoMind v0.7.2 GitHub yayını tamamlandı. Sonraki adım PyPI.", session_id="exomind-v0-7-2-github")
    head = ws.last_session_path.read_text(encoding="utf-8")
    first_card_header = next(ln for ln in head.splitlines() if ln.startswith("## ") and "exomind-v0-7-2-github" in ln)
    assert "v0.7.2" in first_card_header
    assert "ExoMind v0 ·" not in first_card_header


# ---------------------------------------------------------------------------
# F11 + F12: attribution and release hygiene
# ---------------------------------------------------------------------------


def test_f11_notice_file_and_ported_headers() -> None:
    notice = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "avenoxbeyin" in notice and "MIT License" in notice and "Copyright (c) 2026 Avenox" in notice
    for rel in ("src/exomind/shell_edits.py", "src/exomind/bridge.py", "src/exomind/hooks.py"):
        head = (REPO_ROOT / rel).read_text(encoding="utf-8")[:1200]
        assert "avenoxbeyin" in head and "NOTICE" in head, rel


def test_f12_publish_workflow_requires_ci() -> None:
    publish = (REPO_ROOT / ".github" / "workflows" / "publish-pypi.yml").read_text(encoding="utf-8")
    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "workflow_call:" in ci
    assert "uses: ./.github/workflows/ci.yml" in publish
    assert re.search(r"needs:\s*\[?\s*ci", publish)


# ---------------------------------------------------------------------------
# F13: one shared target term must not auto-supersede an unrelated rule
# ---------------------------------------------------------------------------

_T7 = (
    "Antigravity oturumlarında alt ajanları varsayılan olarak Gemini 4 Neon (Model: flash) ile çalıştır, "
    "Carbon kotasını alt ajanlarda eritme; çapraz-model işlerinde antigravity-ajan-ordusu, agy-cli ve "
    "codex-cli düzenini uygula."
)
_AGY_PRIVACY = "agy/Gemini CLI'ye gizli veya kişisel veri içeren dosya gönderme; agy dosyaları Google'a iletir."


def test_f13_unrelated_rule_sharing_one_term_is_not_superseded(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    t7 = ws.remember(_T7, force_rule=True)
    out: list[str] = []
    rc = cli_main(["remember", _AGY_PRIVACY, "--rule", "--dir", str(tmp_path)], output_fn=out.append)
    assert rc == 0
    reloaded = ws.sqlite_store.get_card(t7.card_id)
    assert reloaded is not None and reloaded.rule_prop is not None
    assert reloaded.rule_prop.active is True
    assert reloaded.rule_prop.superseded_by is None
    joined = "\n".join(out)
    assert "Superseded" not in joined
    assert "[possible conflict]" in joined and t7.card_id in joined
    assert f"exomind supersede {t7.card_id}" in joined
    rules_md = ws.rules_path.read_text(encoding="utf-8") if hasattr(ws, "rules_path") else ""
    if rules_md:
        assert "~~Antigravity oturumlarında" not in rules_md

    js: list[str] = []
    cli_main(["remember", "Gemini CLI çıktısını her zaman Türkçe özetle.", "--rule", "--dir", str(tmp_path), "--json"], output_fn=js.append)
    assert json.loads(js[-1])["superseded_card_ids"] == []


def test_f13_same_subject_contradiction_still_auto_supersedes(tmp_path: Path) -> None:
    ws = _ws(tmp_path, lang="en")
    old = ws.remember("Always use PostgreSQL in production.", force_rule=True)
    new = ws.remember("Never use PostgreSQL in production, always use MySQL instead.", force_rule=True)
    assert old.card_id in new.metadata.get("superseded_card_ids", [])
    ws_tr = _ws(tmp_path / "tr")
    old_tr = ws_tr.remember("Testlerde her zaman pytest kullan.", force_rule=True)
    new_tr = ws_tr.remember("Testlerde asla pytest kullanma, unittest kullan.", force_rule=True)
    assert old_tr.card_id in new_tr.metadata.get("superseded_card_ids", []), new_tr.metadata


# ---------------------------------------------------------------------------
# E2E fresh-PC findings (E1-E9)
# ---------------------------------------------------------------------------

from exomind.doctor import probe_hook_output_schema  # noqa: E402
from exomind.hooks import validate_hook_output  # noqa: E402


def test_e1_validator_rejects_precompact_hook_specific_output() -> None:
    bad = json.dumps({"hookSpecificOutput": {"hookEventName": "PreCompact", "additionalContext": "x"}})
    assert validate_hook_output("claude", "PreCompact", bad)
    assert validate_hook_output("claude", "PreCompact", "{}") == []
    assert validate_hook_output("claude", "SessionEnd", json.dumps({"decision": "block", "reason": "x"}))
    ok = json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "ctx"}})
    assert validate_hook_output("claude", "SessionStart", ok) == []
    assert validate_hook_output("claude", "Stop", json.dumps({"decision": "block", "reason": "r"})) == []
    assert validate_hook_output("antigravity", "Stop", json.dumps({"decision": "maybe"}))


@pytest.mark.parametrize("harness", ["claude", "codex"])
def test_e1_precompact_emits_empty_object_but_still_resets_dedupe(tmp_path: Path, harness: str) -> None:
    ws = _ws(tmp_path, lang="en")
    ws.remember("Always use SQLite for the local database.", force_rule=True)
    st = read_session_state(ws, "pc-1")
    st["delivered_ids"] = ["card_x"]
    write_session_state(ws, "pc-1", st)
    out: list[str] = []
    rc = cli_main(
        ["hook", "pre-compact", "--harness", harness, "--dir", str(tmp_path)],
        output_fn=out.append,
        stdin_text=json.dumps({"session_id": "pc-1", "hook_event_name": "PreCompact", "trigger": "auto"}),
    )
    assert rc == 0 and json.loads(out[-1]) == {}
    assert read_session_state(ws, "pc-1")["delivered_ids"] == []


def test_e1_every_event_output_matches_harness_schema() -> None:
    res = probe_hook_output_schema()
    assert res["probed"] == 18
    assert res["violations"] == [], res


def _seed_ece(ws) -> None:
    ws.remember("Her zaman Türkçe cevap ver", force_rule=True)
    ws.remember("ML projesi: MNIST üzerinde PyTorch ile CNN. Teslim tarihi 2027-01-22.", force_semantic=True)
    ws.remember("ML projesi henüz kod içermiyor; sıfırdan başlanacak. Eğitim donanımı: GPU yok, sadece laptop CPU.", force_semantic=True)
    ws.remember(
        "Ece genelde gece çalışıyor; sabahları verimsiz. Çalışma planları ve öneriler akşam/gece saatlerine göre yapılmalı.",
        force_semantic=True,
    )


@pytest.mark.parametrize(
    ("prompt", "needle"),
    [
        ("yarın için bana çalışma saati önerir misin", "gece çalışıyor"),
        ("ML projesinde hangi kütüphaneyi kullanıyoruz?", "PyTorch"),
    ],
)
def test_e2_fresh_pc_turkish_questions_get_preference_and_project_cards(tmp_path: Path, prompt: str, needle: str) -> None:
    ws = _ws(tmp_path)
    _seed_ece(ws)
    res = run_user_prompt(ws, prompt=prompt, stdin_payload={"session_id": "e2-" + str(abs(hash(prompt)))})
    assert needle in res["context_block"], res


def test_e2_request_words_are_not_topic_terms() -> None:
    from exomind.hooks import extract_substantive_topic_tokens

    toks = extract_substantive_topic_tokens("yarın için bana çalışma saati önerir misin, ne zaman hangi")
    for w in ("bana", "misin", "zaman", "onerir", "hangi"):
        assert w not in toks
    assert "calisma" in toks and "saati" in toks


def test_e3_memory_written_session_gets_stop_nudge_and_auto_handoff(tmp_path: Path) -> None:
    from exomind.hooks import run_stop

    ws = _ws(tmp_path)
    before = ws.last_session_path.read_text(encoding="utf-8")
    run_post_tool(
        ws,
        stdin_payload={
            "session_id": "mem-1",
            "tool_name": "mcp__exomind__exomind_remember",
            "tool_input": {"text": "Ece ML projesinde PyTorch kullanıyor."},
        },
    )
    st = run_stop(ws, stdin_payload={"session_id": "mem-1"}, harness="claude")
    assert st["decision"] == "block" and "Memory was written" in st["gate_reason"]
    assert run_stop(ws, stdin_payload={"session_id": "mem-1"}, harness="claude")["decision"] == "allow"

    res = run_session_end(ws, stdin_payload={"session_id": "mem-1", "hook_event_name": "SessionEnd"}, harness="claude")
    assert not res.get("skipped"), res
    after = ws.last_session_path.read_text(encoding="utf-8")
    assert after != before and "PyTorch" in after

    # Shell `exomind remember` seen only in the transcript also leaves a trace
    tr = _write_transcript(
        tmp_path / "shell_mem.jsonl",
        [
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "name": "Bash", "input": {"command": 'exomind remember --rule "Commit mesajlari Turkce olsun"'}}
                    ],
                },
            }
        ],
    )
    res2 = run_session_end(ws, stdin_payload={"session_id": "mem-2", "transcript_path": str(tr)}, harness="claude")
    assert not res2.get("skipped")
    assert "Commit mesajlari Turkce olsun" in ws.last_session_path.read_text(encoding="utf-8")


def test_e4_session_start_injects_open_goals(tmp_path: Path) -> None:
    ws = init_exomind_workspace(
        tmp_path,
        ExoMindProfile(language="tr", user_name="Ece", project_name="EceOS", goals=["ML projesini 22 Ocak'ta teslim et", "IELTS 7.0"]),
    )
    ws.goals_path.write_text(ws.goals_path.read_text(encoding="utf-8") + "- [x] Eski bitmis hedef\n", encoding="utf-8")
    res = run_session_start(ws, budget=1200)
    assert "Active Goals" in res["context_block"]
    assert "ML projesini 22 Ocak'ta teslim et" in res["context_block"]
    assert "Eski bitmis hedef" not in res["context_block"]


def test_e5_handoff_open_items_follow_live_threads(tmp_path: Path) -> None:
    from exomind.continuity import close_thread

    ws = _ws(tmp_path)
    upsert_thread(ws, "MNIST Egitimi", "baslanacak", status="open")
    run_session_end(ws, summary="ML ortam karari verildi.", threads=["MNIST Egitimi: baslanacak"], session_id="th-1")
    close_thread(ws, "MNIST Egitimi", note="bitti")
    res = run_session_start(ws, budget=1200)
    block = res["context_block"]
    assert "- **Open:** MNIST Egitimi" not in block
    assert "Closed since:** MNIST Egitimi" in block


def test_e6_continuity_prompt_does_not_repeat_session_start_handoff(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    _seed_tr(ws)
    run_session_start(ws, stdin_payload={"session_id": "dup-1"})
    up = run_user_prompt(ws, prompt="nerede kaldık?", stdin_payload={"session_id": "dup-1"})
    assert "### Latest Session Handoff" not in up["context_block"]
    assert "oturumun başında" in up["context_block"]
    # after compaction the handoff may surface again
    from exomind.hooks import run_pre_compact

    run_pre_compact(ws, stdin_payload={"session_id": "dup-1"})
    up2 = run_user_prompt(ws, prompt="nerede kaldık?", stdin_payload={"session_id": "dup-1"})
    assert "### Latest Session Handoff" in up2["context_block"]


def test_e7_previous_handoff_survives_a_trivial_closeout(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    upsert_last_session_card(ws, "MNIST CNN eğitim ortamı kararı: laptop CPU + Colab GPU.", session_id="big-1")
    upsert_last_session_card(ws, "README typo düzeltildi.", session_id="tiny-2")
    res = run_session_start(ws, budget=1200)
    assert "README typo" in res["context_block"]
    assert "Previous Session Handoff" in res["context_block"]
    assert "Colab GPU" in res["context_block"]


def test_e8_session_end_hook_timeout_is_10s(tmp_path: Path) -> None:
    from exomind.hooks import install_agent_hooks

    _ws(tmp_path, lang="en")
    install_agent_hooks(tmp_path, agent="claude")
    data = json.loads((tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8"))
    se = data["hooks"]["SessionEnd"][0]["hooks"][0]
    assert se["timeout"] == 10
    pt = data["hooks"]["PostToolUse"][0]["matcher"]
    assert "exomind_(?:remember" in pt and pt.startswith("Edit|Write")


def test_e9_supersede_semantic_card_label(tmp_path: Path) -> None:
    ws = _ws(tmp_path, lang="en")
    card = ws.remember("Project deadline is 2027-01-15.", force_semantic=True)
    out: list[str] = []
    rc = cli_main(["supersede", card.card_id, "Project deadline is 2027-01-22.", "--dir", str(tmp_path)], output_fn=out.append)
    assert rc == 0
    joined = "\n".join(out)
    assert "New rule:" not in joined and "New semantic card:" in joined


# ---------------------------------------------------------------------------
# Gate review findings (G1-G8)
# ---------------------------------------------------------------------------


def test_g1_small_talk_session_leaves_no_passive_handoff(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    upsert_last_session_card(ws, "MNIST CNN eğitim ortamı kararı: laptop CPU + Colab GPU.", session_id="real-1")
    before = ws.last_session_path.read_text(encoding="utf-8")
    tr = _write_transcript(
        tmp_path / "smalltalk.jsonl",
        [
            {"type": "user", "message": {"role": "user", "content": "selam nasılsın"}},
            {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "İyiyim, teşekkürler! Sen nasılsın? Bugün sana nasıl yardımcı olabilirim?"}]}},
            {"type": "user", "message": {"role": "user", "content": "iyiyim sağol, teşekkürler"}},
            {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Ne güzel, sevindim! Görüşürüz, iyi günler dilerim, kendine iyi bak."}]}},
            {"type": "user", "message": {"role": "user", "content": "hello how are you doing today"}},
            {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "I'm doing great, thanks for asking! Have a wonderful day, see you later."}]}},
        ],
    )
    res = run_session_end(ws, stdin_payload={"session_id": "chat-1", "transcript_path": str(tr)}, harness="claude")
    assert res.get("skipped") is True
    assert ws.last_session_path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    "prompt",
    ["bu sabah ne yaptık", "dün akşam ne yaptık", "ne yaptık bugün genel olarak", "son oturumda Cem için ne karar verdik"],
)
def test_g2_temporal_and_name_words_route_handoff_only(tmp_path: Path, prompt: str) -> None:
    ws = _ws(tmp_path)
    _seed_tr(ws)
    res = run_user_prompt(ws, prompt=prompt, stdin_payload={"session_id": "g2-" + str(abs(hash(prompt)))})
    assert res["recalled_count"] == 0, res["context_block"]
    assert "Latest Session Handoff" in res["context_block"]


def test_g3_anchor_replaced_by_unrelated_turn_without_recall(tmp_path: Path) -> None:
    ws = _ws(tmp_path, lang="en")
    ws.remember("ADR-0007 specifies PostgreSQL advisory locks on port 5432 for billing worker.", force_semantic=True)
    run_user_prompt(ws, prompt="Check ADR-0007 status please", stdin_payload={"session_id": "g3"})
    run_user_prompt(ws, prompt="Write a haiku about autumn leaves falling", stdin_payload={"session_id": "g3"})
    assert read_session_state(ws, "g3")["topic_anchor_ids"] == []
    from exomind.hooks import run_pre_compact

    run_pre_compact(ws, stdin_payload={"session_id": "g3"})
    res = run_user_prompt(ws, prompt="bunu yap", stdin_payload={"session_id": "g3"})
    assert "5432" not in res["context_block"]


_G4_CARDS = (
    "Cem günde en fazla 2 fincan kahve içiyor; akşam kahve uykusunu bozuyor.",
    "React + Vite projesinde sayfalar src/pages altında tutuluyor; yönlendirme react-router-dom v7 ile.",
    "Tez konusu: yerel AI ajan hafızası (ExoMind); danışman onayladı.",
    "Rover motor sürücüsü CAN bus 500 kbps hızında çalışıyor.",
    "Özdeğer ve özvektör: lineer cebir finalinin üçüncü konusu, Ax = λx.",
    "Docker Compose ile Postgres ve Redis servislerini ayağa kaldırdık.",
    "Haftada üç gün sabah koşusu yapılıyor, hedef 10 km.",
)


@pytest.mark.parametrize(
    ("prompt", "needle"),
    [
        ("kahve tüketimim hakkında ne biliyorsun", "fincan kahve"),
        ("React projesine yeni bir sayfa ekleyelim", "src/pages"),
        ("tez konum ne olmuştu", "Tez konusu"),
        ("Rover için hangi CAN hızını seçmiştik", "500 kbps"),
        ("özdeğer konusunu anlatır mısın", "Özdeğer"),
    ],
)
def test_g4_top_ranked_fts_hit_with_inflected_verbs_is_recalled(tmp_path: Path, prompt: str, needle: str) -> None:
    ws = _ws(tmp_path)
    for text in _G4_CARDS:
        ws.remember(text, force_semantic=True)
    res = run_user_prompt(ws, prompt=prompt, stdin_payload={"session_id": "g4-" + str(abs(hash(prompt)))})
    assert needle in res["context_block"], res
    assert res["recalled_count"] <= 2, res["context_block"]


def test_g4_uppercase_acronym_survives_stopwords() -> None:
    from exomind.hooks import extract_substantive_topic_tokens

    assert "can" in extract_substantive_topic_tokens("Rover için hangi CAN hızını seçmiştik")
    assert "can" not in extract_substantive_topic_tokens("can you help me")


def test_g5_passive_handoff_refs_only_from_its_own_session(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    run_post_tool(ws, stdin_payload={"session_id": "other-sess", "tool_input": {"file_path": "src/other_secret.py"}})
    tr = _write_transcript(
        tmp_path / "dec.jsonl",
        [
            {"type": "user", "message": {"role": "user", "content": "Veritabanı için SQLite mı Postgres mi kullanalım?"}},
            {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Karar: yerel-first olduğu için SQLite + FTS5 kullanıyoruz; Postgres sunucu sürümüne ertelendi."}]}},
        ],
    )
    res = run_session_end(ws, stdin_payload={"session_id": "mine-1", "transcript_path": str(tr)}, harness="claude")
    assert not res.get("skipped")
    assert "other_secret.py" not in ws.last_session_path.read_text(encoding="utf-8")


def test_g6_memory_only_handoff_does_not_displace_meaningful_one(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    upsert_last_session_card(ws, "MNIST CNN eğitim ortamı kararı: laptop CPU + Colab GPU; kod device-agnostik.", session_id="real-1")
    run_post_tool(
        ws,
        stdin_payload={"session_id": "mem-9", "tool_name": "mcp__exomind__exomind_remember", "tool_input": {"text": "Ece kahve sevmiyor."}},
    )
    run_session_end(ws, stdin_payload={"session_id": "mem-9"}, harness="claude")
    res = run_session_start(ws, budget=1200)
    block = res["context_block"]
    assert "Colab GPU" in block and "device-agnostik" in block
    assert "Latest Meaningful Handoff" in block


def test_g7_user_prompt_latency_600_cards(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    topics = ["docker", "postgres", "redis", "kahve", "uyku", "rover", "tez", "ielts", "react", "vite", "python", "rust"]
    for i in range(600):
        a, b = topics[i % 12], topics[(i * 7 + 3) % 12]
        ws.remember(f"Not {i}: {a} ile {b} arasında karar {i} alındı; ayrıntı {i * 13}.", force_semantic=True)
    run_user_prompt(ws, prompt="docker ile postgres kararını hatırlıyor musun", stdin_payload={"session_id": "warm"})
    t0 = time.perf_counter()
    res = run_user_prompt(ws, prompt="kahve ve uyku hakkında ne karar aldık", stdin_payload={"session_id": "perf"})
    elapsed = time.perf_counter() - t0
    assert res["recalled_count"] >= 1
    # shared CI runners (esp. windows-latest) are several times slower than a dev machine
    budget = 8.0 if os.environ.get("CI") else 2.0
    assert elapsed < budget, f"UserPromptSubmit took {elapsed:.2f}s at 600 cards (budget {budget}s)"


def test_g8_bridge_header_truncates_at_line_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _home, projects, vault, ext_repo, ws = _bridge_env(tmp_path, monkeypatch, repo_name="my-app")
    out = json.loads(
        run_bridge_event(
            vault=vault, harness="claude", project_roots=[projects], project_slug=ws.dialogue_id, context_chars=300,
            raw_stdin=json.dumps({"hook_event_name": "SessionStart", "session_id": "b8", "cwd": str(ext_repo)}),
        )
    )
    ctx = out["hookSpecificOutput"]["additionalContext"]
    header = ctx.split("\n\n###")[0]
    lines = header.splitlines()
    assert lines[-1].startswith("[+") and "truncated" in lines[-1]
    full = [
        "ExoMind Bridge active", "Vault CLI:", "- Recall:", "- Save rule/fact:", "- Closeout receipt:", "<!-- ExoMind Bridge",
    ]
    for ln in lines[:-1]:
        assert any(ln.startswith(f) for f in full), ln
        assert ln.endswith("`") or ln.endswith("-->") or ln.endswith(").")


# ---------------------------------------------------------------------------
# E2E re-run findings (N1-N9)
# ---------------------------------------------------------------------------


def test_n1_cli_session_end_and_receipt_resolve_current_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from exomind.hooks import resolve_current_session_id

    ws = _ws(tmp_path)
    env_file = tmp_path / "claude_env.sh"
    monkeypatch.setenv("CLAUDE_ENV_FILE", str(env_file))
    monkeypatch.delenv("EXOMIND_SESSION_ID", raising=False)
    run_session_start(ws, stdin_payload={"session_id": "3f2a9c1e-uuid-0001", "hook_event_name": "SessionStart"})
    assert "EXOMIND_SESSION_ID" in env_file.read_text(encoding="utf-8")
    assert resolve_current_session_id(ws) == "3f2a9c1e-uuid-0001"

    out: list[str] = []
    cli_main(
        ["hook", "session-end", "--dir", str(tmp_path), "--summary", "Broker seçimi kesinleşti: HiveMQ.", "--json"],
        output_fn=out.append,
    )
    assert json.loads(out[-1])["session_id"].startswith("3f2a9c1e")
    # the passive SessionEnd for the same session does not add a second card
    tr = _write_transcript(
        tmp_path / "t.jsonl",
        [
            {"type": "user", "message": {"role": "user", "content": "MQTT broker olarak hangisini seçelim?"}},
            {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "HiveMQ Cloud seçildi; Mosquitto yerel test için kalacak, karar kesinleşti."}]}},
        ],
    )
    run_session_end(ws, stdin_payload={"session_id": "3f2a9c1e-uuid-0001", "transcript_path": str(tr)}, harness="claude")
    from exomind.continuity import _split_session_cards

    _, cards = _split_session_cards(ws.last_session_path.read_text(encoding="utf-8"))
    assert sum(1 for _sid, body in cards if "HiveMQ" in body) == 1

    # environment variable wins (Bash commands launched by Claude inherit it via CLAUDE_ENV_FILE)
    monkeypatch.setenv("EXOMIND_SESSION_ID", "env-sess-42")
    assert resolve_current_session_id(ws) == "env-sess-42"
    cli_main(["receipt", "--dir", str(tmp_path), "--summary", "env receipt"], output_fn=lambda _: None)
    assert read_session_state(ws, "env-sess-42")["last_receipt_at"] is not None


def test_n1_audit_flags_duplicate_handoffs_for_one_session(tmp_path: Path) -> None:
    from exomind.audit import run_audit

    ws = _ws(tmp_path)
    upsert_last_session_card(ws, "Broker seçimi kesinleşti: HiveMQ Cloud kullanılacak.", session_id="broker-secimi-kesinlesti-hivemq")
    upsert_last_session_card(ws, "HiveMQ Cloud broker seçimi kesinleşti, Mosquitto yerel testte.", session_id="3f2a9c1e-uuid-0001")
    rep = run_audit(ws, no_git=True)
    assert any(f["code"] == "duplicate_session_handoff" for f in rep["findings"]), rep["findings"]


def test_n2_passive_handoff_title_decisions_and_recap_skip(tmp_path: Path) -> None:
    ws = init_exomind_workspace(tmp_path, ExoMindProfile(language="tr", user_name="Mert", project_name="MertOS"))
    tr = _write_transcript(
        tmp_path / "n2.jsonl",
        [
            {"type": "user", "message": {"role": "user", "content": "selam"}},
            {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Selam Mert! Bugün ne yapalım?"}]}},
            {"type": "user", "message": {"role": "user", "content": "IoT projesi için MQTT broker seçimini yapalım"}},
            {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Karşılaştırdım. HiveMQ Cloud kullanacağız çünkü ücretsiz katman yeterli. Mosquitto yerel testte kalacak."}]}},
        ],
    )
    res = run_session_end(ws, stdin_payload={"session_id": "n2-sess", "transcript_path": str(tr)}, harness="claude")
    assert not res.get("skipped")
    card_hdr = res["last_session"]["heading"] if "heading" in res["last_session"] else ""
    text = ws.last_session_path.read_text(encoding="utf-8")
    header = next(ln for ln in text.splitlines() if ln.startswith("## ") and "n2-sess" in ln)
    assert "Selam" not in header and "Mert" not in header
    assert "MQTT" in header or "broker" in header.lower()
    assert "HiveMQ Cloud kullanacağız" in text.split(header, 1)[1].split("\n## ", 1)[0]
    assert "**Decision" in text.split(header, 1)[1].split("\n## ", 1)[0]
    del card_hdr

    # A session whose only substantive turns are recap/continuity questions writes nothing
    before = ws.last_session_path.read_text(encoding="utf-8")
    tr2 = _write_transcript(
        tmp_path / "recap.jsonl",
        [
            {"type": "user", "message": {"role": "user", "content": "nerede kalmıştık, açık konular neler?"}},
            {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Son oturumda MQTT broker olarak HiveMQ Cloud seçildi; açık konu: sensör firmware güncellemesi."}]}},
        ],
    )
    res2 = run_session_end(ws, stdin_payload={"session_id": "recap-sess", "transcript_path": str(tr2)}, harness="claude")
    assert res2.get("skipped") is True
    assert ws.last_session_path.read_text(encoding="utf-8") == before


def test_n3_single_keyword_turkish_possessive_recall(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    ws.remember("Sinyaller ve Sistemler vizesi: 24 Aralık 2026 Perşembe.", force_semantic=True)
    ws.remember("Rover motor sürücüsü CAN bus 500 kbps kullanıyor.", force_semantic=True)
    for prompt in ("vize ne zaman?", "vizem ne zaman"):
        res = run_user_prompt(ws, prompt=prompt, stdin_payload={"session_id": "n3-" + str(abs(hash(prompt)))})
        assert "24 Aralık" in res["context_block"], (prompt, res)
        assert "Rover" not in res["context_block"]


def test_n4_receipt_thread_and_decision_update_thread_state(tmp_path: Path) -> None:
    from exomind.continuity import parse_threads

    ws = _ws(tmp_path)
    upsert_thread(ws, "MQTT Broker", "Sonraki adım: broker seçimi", status="open")
    cli_main(
        ["receipt", "--dir", str(tmp_path), "--summary", "Broker seçildi", "--thread", "MQTT Broker: HiveMQ Cloud seçildi"],
        output_fn=lambda _: None,
    )
    th = {t.title: t for t in parse_threads(ws.threads_path.read_text(encoding="utf-8"))}
    assert "HiveMQ Cloud seçildi" in th["MQTT Broker"].state
    upsert_thread(ws, "Sensör Firmware", "Sonraki adım: sürüm seçimi", status="open")
    run_session_end(ws, summary="Firmware işi", decisions=["Sensör firmware v2.3 sürümüne geçildi"], session_id="n4")
    th2 = {t.title: t for t in parse_threads(ws.threads_path.read_text(encoding="utf-8"))}
    assert "v2.3" in th2["Sensör Firmware"].state


def test_n5_init_repeatable_rule_flag_keeps_semicolons(tmp_path: Path) -> None:
    out: list[str] = []
    rc = cli_main(
        [
            "init", "--dir", str(tmp_path), "--non-interactive", "--name", "Mert", "--project", "MertOS",
            "--rule", "Commit mesajı Türkçe olsun; İngilizce terim parantezde", "--rule", "Emoji kullanma",
        ],
        output_fn=out.append,
    )
    assert rc == 0, out
    rules = (tmp_path / ".exomind" / "mertos" / "Rules.md").read_text(encoding="utf-8")
    assert "Commit mesajı Türkçe olsun; İngilizce terim parantezde" in rules
    assert "Emoji kullanma" in rules


def test_n6_receipt_clears_prior_session_notice_and_refs_only_edits(tmp_path: Path) -> None:
    from exomind.hooks import extract_from_transcript

    ws = _ws(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    run_post_tool(ws, stdin_payload={"session_id": "n6", "tool_input": {"file_path": "src/a.py"}})
    cli_main(["receipt", "--dir", str(tmp_path), "--session-id", "n6", "--summary", "done"], output_fn=lambda _: None)
    ss = run_session_start(ws, stdin_payload={"session_id": "n6-next"})
    assert "Prior session edited" not in ss["context_block"]

    tr = _write_transcript(
        tmp_path / "n6.jsonl",
        [
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "name": "Read", "input": {"file_path": str(tmp_path / "README.md")}},
                        {"type": "tool_use", "name": "Edit", "input": {"file_path": str(tmp_path / "src" / "a.py")}},
                    ],
                },
            }
        ],
    )
    info = extract_from_transcript(tr)
    assert all("README.md" not in f for f in info["files"])
    run_post_tool(ws, stdin_payload={"session_id": "n6b", "tool_input": {"file_path": "src/a.py"}})
    res = run_session_end(ws, summary="edit", files=[str(tmp_path / "src" / "a.py"), "src/a.py"], session_id="n6b")
    refs = [r for r in res["receipt"].get("files", []) if r.endswith("a.py")]
    assert len(refs) == 1, res["receipt"]


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("bu kalıcı olsun: cevapları kısa tut", True),
        ("özür dileyip durma", True),
        ("asla emoji kullanma", True),
        ("her zaman Türkçe cevap ver", True),
        ("always answer in English", True),
        ("never use emojis", True),
        ("from now on reply briefly", True),
        ("bunu her zaman merak etmişimdir, nasıl çalışıyor?", False),
        ("Docker konusunda ne yaptık?", False),
    ],
)
def test_n7_rule_intent_detection(tmp_path: Path, prompt: str, expected: bool) -> None:
    ws = _ws(tmp_path)
    res = run_user_prompt(ws, prompt=prompt, stdin_payload={"session_id": "n7"})
    assert bool(res["rule_reminder"]) is expected


def test_n8_memory_nudge_once_per_session_and_mcp_receipt_closes(tmp_path: Path) -> None:
    from exomind.hooks import run_stop

    ws = _ws(tmp_path)
    mem = {"tool_name": "mcp__exomind__exomind_remember", "tool_input": {"text": "Mert HiveMQ seçti"}}
    run_post_tool(ws, stdin_payload={"session_id": "n8", **mem})
    assert run_stop(ws, stdin_payload={"session_id": "n8"}, harness="claude")["decision"] == "block"
    run_post_tool(ws, stdin_payload={"session_id": "n8", "tool_name": "mcp__exomind__exomind_remember", "tool_input": {"text": "ikinci not"}})
    assert run_stop(ws, stdin_payload={"session_id": "n8"}, harness="claude")["decision"] == "allow"

    run_post_tool(ws, stdin_payload={"session_id": "n8b", **mem})
    run_post_tool(
        ws,
        stdin_payload={"session_id": "n8b", "tool_name": "mcp__exomind__exomind_session_end", "tool_input": {"summary": "x"}},
    )
    assert run_stop(ws, stdin_payload={"session_id": "n8b"}, harness="claude")["decision"] == "allow"


def test_n8_bash_exomind_commands_reach_post_tool(tmp_path: Path) -> None:
    from exomind.hooks import install_agent_hooks

    _ws(tmp_path, lang="en")
    install_agent_hooks(tmp_path, agent="claude")
    data = json.loads((tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8"))
    groups = data["hooks"]["PostToolUse"]
    ifs = [h.get("if") for g in groups for h in g["hooks"]]
    assert "Bash(exomind *)" in ifs and "PowerShell(exomind *)" in ifs
    install_agent_hooks(tmp_path, agent="claude")  # idempotent
    data2 = json.loads((tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert len(data2["hooks"]["PostToolUse"]) == len(groups)


def test_n9_three_goals_fit_and_empty_vault_notes_skipped(tmp_path: Path) -> None:
    goals = [
        "Sinyaller ve Sistemler vizesinden en az 85 almak ve ödevleri zamanında teslim etmek",
        "IoT sera projesinde MQTT tabanlı sensör ağını Ocak sonuna kadar çalışır hale getirmek",
        "Haftada üç gün 5 km koşu yapmak ve uyku düzenini gece 12'den önce yatacak şekilde korumak",
    ]
    ws = init_exomind_workspace(tmp_path, ExoMindProfile(language="tr", user_name="Mert", project_name="MertOS", goals=goals))
    res = run_session_start(ws, budget=1000)
    for g in goals:
        assert g in res["context_block"]
    assert not any(t.get("section") == "goals" for t in res["truncated_sections"])

    kdir = ws.workspace_dir / "knowledge"
    kdir.mkdir(exist_ok=True)
    (kdir / "index.md").write_text("---\ntitle: Knowledge Index\n---\n\n# Knowledge Index\n\n", encoding="utf-8")
    up = run_user_prompt(ws, prompt="knowledge index içinde ne var", stdin_payload={"session_id": "n9"})
    assert "index.md" not in up["context_block"]



# ---------------------------------------------------------------------------
# Final gate (B1-B3, S1-S5)
# ---------------------------------------------------------------------------

_MERT_FACTS = (
    "Lineer cebir vizesi 24 Aralık 2026 Perşembe saat 10:00'da A-201 salonunda.",
    "Bitirme projesinde MQTT broker olarak HiveMQ Cloud kullanacağız.",
    "Mert sabahları kahve yerine yeşil çay içiyor.",
    "Staj başvurusu için ASELSAN ve Havelsan listede.",
    "Raspberry Pi 4 sensör düğümü DHT22 ile sıcaklık okuyor.",
)


def _mert(root: Path):
    ws = init_exomind_workspace(root, ExoMindProfile(language="tr", user_name="Mert", agent_name="Atlas", project_name="mert"))
    for f in _MERT_FACTS:
        ws.remember(f)
    return ws


def test_b1_two_live_sessions_never_cross_bind_receipts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from exomind.hooks import resolve_current_session_id

    ws = _mert(tmp_path)
    monkeypatch.delenv("EXOMIND_SESSION_ID", raising=False)
    monkeypatch.delenv("CLAUDE_ENV_FILE", raising=False)
    run_session_start(ws, stdin_payload={"session_id": "sessAAAA-1111", "hook_event_name": "SessionStart"})
    assert resolve_current_session_id(ws) == "sessAAAA-1111"  # exactly one live session
    run_session_start(ws, stdin_payload={"session_id": "sessBBBB-2222", "hook_event_name": "SessionStart"})
    assert resolve_current_session_id(ws) is None  # ambiguous -> never guess

    # Session A closes out from a shell without EXOMIND_SESSION_ID (PowerShell / user terminal)
    cli_main(["receipt", "--dir", str(tmp_path), "--summary", "A: ikinci not powershell'den"], output_fn=lambda _: None)
    assert read_session_state(ws, "sessBBBB-2222")["last_receipt_at"] is None

    tB = _write_transcript(
        tmp_path / "tB.jsonl",
        [
            {"type": "user", "message": {"role": "user", "content": "Bitirme projesi için MQTT broker seçimini konuşalım, Mosquitto mu HiveMQ mu?"}},
            {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "İkisini karşılaştırdım: yönetim kolaylığı için HiveMQ Cloud kullanacağız, Mosquitto yerel test için kalsın."}]}},
        ],
    )
    res = run_session_end(ws, stdin_payload={"session_id": "sessBBBB-2222", "transcript_path": str(tB)}, harness="claude")
    assert not res.get("skipped"), res
    assert "Mosquitto" in ws.last_session_path.read_text(encoding="utf-8")

    # after B ended, A is the only live session again
    assert resolve_current_session_id(ws) == "sessAAAA-1111"


def test_b2_prefix_hit_outside_top_and_outside_selection_still_recalled(tmp_path: Path) -> None:
    ws = _mert(tmp_path)
    ws.remember("Fourier serileri konusu vize kapsamında değil, finalde çıkacak.")
    for i in range(120):
        ws.remember(f"Not {i}: proje{i % 37} modülü için ölçüm{i} değeri {i * 7} ve parametre katsayı{i % 11} ayarlandı.")
    res = run_user_prompt(ws, prompt="vize ne zaman?", stdin_payload={"session_id": "b2"})
    assert "24 Aralık" in res["context_block"], res


@pytest.mark.parametrize("prompt", ["aralık ayı tatilleri", "sıcaklık kaç derece", "proje fikri ver"])
def test_s4_prefix_pass_adds_no_noise(tmp_path: Path, prompt: str) -> None:
    ws = _mert(tmp_path)
    res = run_user_prompt(ws, prompt=prompt, stdin_payload={"session_id": "s4-" + str(abs(hash(prompt)))})
    assert res["recalled_count"] == 0, res["context_block"]


def test_b3_transcript_ignores_tool_loaded_blobs_and_system_reminders(tmp_path: Path) -> None:
    from exomind.hooks import extract_from_transcript

    def m(role, text):
        return {"type": role, "message": {"role": role, "content": [{"type": "text", "text": text}]}}

    tr = _write_transcript(
        tmp_path / "tP.jsonl",
        [
            {"type": "user", "message": {"role": "user", "content": "<system-reminder>CLAUDE.md içeriği: Oryen kuralları ve proje rehberi burada uzun uzun yazıyor</system-reminder>"}},
            m("user", "Selam Atlas, bitirme projesi için MQTT broker seçimini konuşalım, Mosquitto mu HiveMQ mu?"),
            {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "name": "ToolSearch", "input": {"query": "select:mcp__exomind__exomind_recall"}}]}},
            {"type": "api-request-blob", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x", "content": "ok"}, {"type": "text", "text": "Tool loaded."}]}},
            {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "y", "content": "ok"}, {"type": "text", "text": "Tool loaded."}]}},
            m("assistant", "İkisini karşılaştırdım: yönetim kolaylığı için HiveMQ Cloud kullanacağız, Mosquitto yerel test için kalsın."),
            m("user", "tamam anlaştık, HiveMQ Cloud ile gidiyoruz"),
            m("assistant", "Tamam, karar: HiveMQ Cloud. Sonraki adım TLS sertifikası ve kullanıcı/parola ayarlarını ESP-IDF tarafında yapılandırmak."),
        ],
    )
    info = extract_from_transcript(tr)
    blob = json.dumps(info, ensure_ascii=False)
    assert "Tool loaded" not in blob and "CLAUDE.md" not in blob
    ws = _mert(tmp_path / "v")
    run_session_end(ws, stdin_payload={"session_id": "pass-B-1", "transcript_path": str(tr)}, harness="claude")
    text = ws.last_session_path.read_text(encoding="utf-8")
    header = next(ln for ln in text.splitlines() if ln.startswith("## ") and "pass-B-1" in ln)
    assert "Tool loaded" not in header and "MQTT" in header


def test_s1_receipt_with_session_refreshes_handoff_and_thread(tmp_path: Path) -> None:
    from exomind.continuity import parse_threads

    ws = _mert(tmp_path)
    upsert_thread(ws, "Fan Gerilimi", "Bekleyen: fan gerilimi seçimi", status="open")
    cli_main(
        ["receipt", "--dir", str(tmp_path), "--session-id", "s1-sess", "--summary", "Fan gerilimi 12V 0.3A olarak seçildi",
         "--decision", "Fan gerilimi 12V 0.3A seçildi"],
        output_fn=lambda _: None,
    )
    text = ws.last_session_path.read_text(encoding="utf-8")
    assert "12V 0.3A" in text
    th = {t.title: t for t in parse_threads(ws.threads_path.read_text(encoding="utf-8"))}
    assert "12V" in th["Fan Gerilimi"].state
    from exomind.hooks import run_stop

    run_post_tool(ws, stdin_payload={"session_id": "s1-gate", "tool_input": {"file_path": "src/x.py"}})
    reason = run_stop(ws, stdin_payload={"session_id": "s1-gate"}, harness="claude")["gate_reason"]
    assert "hook session-end" in reason and "--thread" in reason


def test_s2_one_turn_trivial_session_leaves_no_handoff(tmp_path: Path) -> None:
    ws = _mert(tmp_path)
    before = ws.last_session_path.read_text(encoding="utf-8")
    tr = _write_transcript(
        tmp_path / "one.jsonl",
        [
            {"type": "user", "message": {"role": "user", "content": "src klasöründe hangi dosyalar var listeler misin"}},
            {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "src klasöründe main.py, utils.py ve config.yaml dosyaları bulunuyor; başka dosya yok."}]}},
        ],
    )
    res = run_session_end(ws, stdin_payload={"session_id": "one-1", "transcript_path": str(tr)}, harness="claude")
    assert res.get("skipped") is True
    assert ws.last_session_path.read_text(encoding="utf-8") == before


def test_s3_audit_does_not_flag_two_distinct_harness_uuids(tmp_path: Path) -> None:
    from exomind.audit import run_audit

    ws = _ws(tmp_path)
    upsert_last_session_card(ws, "HiveMQ Cloud broker seçimi kesinleşti.", session_id="0f8e2b6a-3c4d-4e5f-8a9b-1c2d3e4f5a6b")
    upsert_last_session_card(ws, "HiveMQ Cloud broker seçimi TLS ile kesinleşti.", session_id="9a8b7c6d-5e4f-4a3b-9c2d-1e0f9a8b7c6d")
    rep = run_audit(ws, no_git=True)
    assert not any(f["code"] == "duplicate_session_handoff" for f in rep["findings"])


def test_s5_shell_if_patterns_follow_resolved_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import exomind.hooks as hooks_mod

    _ws(tmp_path, lang="en")
    monkeypatch.setattr(
        hooks_mod, "resolve_exomind_command", lambda **_: ("uvx exomind", "uvx", ["exomind"])
    )
    hooks_mod.install_agent_hooks(tmp_path, agent="claude")
    data = json.loads((tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8"))
    ifs = {h.get("if") for g in data["hooks"]["PostToolUse"] for h in g["hooks"]}
    assert {"Bash(exomind *)", "PowerShell(exomind *)", "Bash(uvx exomind *)", "PowerShell(uvx exomind *)"} <= ifs


# ---------------------------------------------------------------------------
# Re-gate F1: unresolved closeouts never sweep other live sessions
# ---------------------------------------------------------------------------

_A_SID = "aaaaaaaa-1111-4111-8111-111111111111"
_B_SID = "bbbbbbbb-2222-4222-8222-222222222222"


def _two_live_with_b_dirty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("EXOMIND_SESSION_ID", raising=False)
    monkeypatch.delenv("CLAUDE_ENV_FILE", raising=False)
    ws = _mert(tmp_path)
    run_session_start(ws, stdin_payload={"session_id": _A_SID, "hook_event_name": "SessionStart"})
    run_session_start(ws, stdin_payload={"session_id": _B_SID, "hook_event_name": "SessionStart"})
    (tmp_path / "notlar.md").write_text("x", encoding="utf-8")
    run_post_tool(ws, stdin_payload={"session_id": _B_SID, "tool_name": "Edit", "tool_input": {"file_path": str(tmp_path / "notlar.md")}})
    assert read_session_state(ws, _B_SID)["dirty_since"] is not None
    return ws


def _b_passive_end(ws, tmp_path: Path) -> None:
    tB = _write_transcript(
        tmp_path / "tB2.jsonl",
        [
            {"type": "user", "message": {"role": "user", "content": "Bitirme projesinde MQTT broker seçimini konuşalım, Mosquitto mu HiveMQ mu?"}},
            {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "HiveMQ Cloud kullanacağız, Mosquitto yerel test için kalsın; notlar.md dosyasını güncelledim."}]}},
        ],
    )
    res = run_session_end(ws, stdin_payload={"session_id": _B_SID, "transcript_path": str(tB)}, harness="claude")
    assert not res.get("skipped"), res
    assert "Mosquitto" in ws.last_session_path.read_text(encoding="utf-8")


def test_regate_f1_unbound_receipt_does_not_mark_other_live_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _two_live_with_b_dirty(tmp_path, monkeypatch)
    cli_main(["receipt", "--dir", str(tmp_path), "--summary", "Terminalden: A işi bitti"], output_fn=lambda _: None)
    st = read_session_state(ws, _B_SID)
    assert st["dirty_since"] is not None and st["last_receipt_at"] is None
    from exomind.hooks import read_session_touched

    assert read_session_touched(ws)["files"], "B's touched list must survive A's unbound receipt"
    _b_passive_end(ws, tmp_path)


def test_regate_f1_unbound_cli_session_end_does_not_mark_other_live_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _two_live_with_b_dirty(tmp_path, monkeypatch)
    cli_main(["hook", "session-end", "--dir", str(tmp_path), "--summary", "Terminalden: A vize planı bitti"], output_fn=lambda _: None)
    st = read_session_state(ws, _B_SID)
    assert st["dirty_since"] is not None and st["last_receipt_at"] is None
    _b_passive_end(ws, tmp_path)


def test_regate_f1_mcp_session_end_without_id_does_not_mark_other_live_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from exomind.mcp_server import ExoMindMCPServer

    ws = _two_live_with_b_dirty(tmp_path, monkeypatch)
    srv = ExoMindMCPServer(tmp_path)
    resp = srv.handle_message(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
         "params": {"name": "exomind_session_end", "arguments": {"summary": "MCP: A tarafı kapanış"}}}
    )
    assert resp is not None and resp["result"]["isError"] is False
    st = read_session_state(ws, _B_SID)
    assert st["dirty_since"] is not None and st["last_receipt_at"] is None
    _b_passive_end(ws, tmp_path)

    # with an explicit session_id the MCP tool binds exactly that session
    resp2 = srv.handle_message(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
         "params": {"name": "exomind_session_end", "arguments": {"summary": "MCP: A kapanış", "session_id": _A_SID}}}
    )
    assert resp2["result"]["isError"] is False
    assert read_session_state(ws, _A_SID)["last_receipt_at"] is not None


def test_regate_n1_exact_fts_hits_outside_mcdm_top_are_considered(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    ws.remember("Docker Compose ile Postgres ve Redis servislerini ayağa kaldırdık; Windows volume yolu düzeltildi.", force_semantic=True)
    for i in range(600):
        ws.remember(f"Not {i}: proje{i % 37} modülü için ölçüm{i} değeri {i * 7} ve parametre katsayı{i % 11} ayarlandı.", force_semantic=True)
    res = run_user_prompt(ws, prompt="Docker konusunda ne yaptık?", stdin_payload={"session_id": "rg-n1"})
    assert "Docker Compose" in res["context_block"], res


def test_regate_n2_embedding_cache_is_versioned_and_pruned(tmp_path: Path) -> None:
    from exomind.onboarding import EMBED_CACHE_MODEL_TAG, prune_embedding_cache

    ws = _ws(tmp_path, lang="en")
    card = ws.remember("Temporary note about the staging cluster rotation.", force_semantic=True)
    ws.recall("staging cluster rotation")
    assert "v1" in EMBED_CACHE_MODEL_TAG
    removed_before = prune_embedding_cache(ws)
    assert removed_before["kept"] >= 1
    ws.forget_card(card.card_id, reason="test")
    res = prune_embedding_cache(ws)
    assert res["removed"] >= 1


def test_regate_n3_if_patterns_quote_paths_with_spaces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import exomind.hooks as hooks_mod

    _ws(tmp_path, lang="en")
    exe = r'"C:\Program Files\ExoMind\exomind.exe"'
    monkeypatch.setattr(hooks_mod, "resolve_exomind_command", lambda **_: (exe, exe, []))
    hooks_mod.install_agent_hooks(tmp_path, agent="claude")
    data = json.loads((tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8"))
    ifs = {h.get("if") for g in data["hooks"]["PostToolUse"] for h in g["hooks"]}
    assert 'Bash("C:\\Program Files\\ExoMind\\exomind.exe" *)' in ifs
    assert "Bash(exomind *)" in ifs


def test_regate_n4_concurrent_session_starts_keep_every_live_entry(tmp_path: Path) -> None:
    import threading

    from exomind.hooks import _read_live_sessions, write_current_session_pointer

    ws = _ws(tmp_path, lang="en")
    sids = [f"sess-{i:02d}-0000" for i in range(12)]
    threads = [threading.Thread(target=write_current_session_pointer, args=(ws, s)) for s in sids]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert set(sids) <= set(_read_live_sessions(ws))


def test_regate_n5_suggestions_are_not_decisions() -> None:
    from exomind.hooks import _extract_decision_sentences

    got = _extract_decision_sentences(
        [
            "Mosquitto önerildi ama henüz seçilmedi.",
            "Bu durumda HiveMQ önerilir.",
            "Ben Mosquitto öneriyorum.",
            "Karar: HiveMQ Cloud kullanacağız.",
        ]
    )
    assert got == ["Karar: HiveMQ Cloud kullanacağız."]
