"""v0.7.3 independent-review fixes (F1-F4, F6, F7, L1-L3, F11, F12) regression suite."""

from __future__ import annotations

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

    follow = run_user_prompt(ws, prompt="bunu yap", stdin_payload={"session_id": "anc-1"})
    assert follow.get("abstain_reason") == "reference_only"
    assert follow.get("anchor_reinjected") == 1
    assert "Topic Anchor" in follow["context_block"]
    assert "5432" in follow["context_block"]

    cont = run_user_prompt(ws, prompt="devam et lütfen", stdin_payload={"session_id": "anc-1"})
    assert "5432" in cont["context_block"]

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
