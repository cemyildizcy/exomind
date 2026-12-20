"""Regression tests for the v0.7.0 independent review (H1, M1-M5, L1-L5)."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from exomind.cli import main as cli_main
from exomind.continuity import close_thread, parse_threads, upsert_thread
from exomind.contracts import MemoryTier
from exomind.doctor import _parse_rules_md_lines, run_doctor
from exomind.hooks import _rules_md_bullets, run_session_end, run_session_start, run_user_prompt
from exomind.onboarding import ExoMindProfile, init_exomind_workspace, load_active_workspace, set_profile_value


@pytest.fixture(autouse=True)
def _no_update_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXOMIND_NO_UPDATE_CHECK", "1")


def _ws(tmp_path: Path, *, lang: str = "en", project: str = "ReviewFix"):
    return init_exomind_workspace(tmp_path, ExoMindProfile(language=lang, user_name="Cem", project_name=project))


def _threads(ws):
    return {t.title: t for t in parse_threads(ws.threads_path.read_text(encoding="utf-8"))}


# ---------------------------------------------------------------------------
# H1: fuzzy matches never overwrite a different thread
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "first,second",
    [
        ("ExoMind viewer", "ExoMind reviewer"),
        ("Deploy staging", "Deploy staging env"),
        ("Rover SLAM test", "Rover SLAM tests"),
    ],
)
def test_near_duplicate_titles_insert_new_thread_and_keep_original(tmp_path: Path, first: str, second: str) -> None:
    ws = _ws(tmp_path)
    upsert_thread(ws, first, "original state", next_step="original next")
    res = upsert_thread(ws, second, "other work")
    assert res["action"] == "inserted" and res["title"] == second
    assert res["similar_to"] == first
    items = _threads(ws)
    assert items[first].state == "original state" and items[first].next_step == "original next"
    assert items[second].state == "other work"


def test_session_end_thread_flag_never_clobbers_similar_thread(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    upsert_thread(ws, "ExoMind viewer", "UI shipped", next_step="polish")
    run_session_end(ws, summary="Reviewer pass done.", threads=["ExoMind reviewer: audit running"])
    items = _threads(ws)
    assert items["ExoMind viewer"].state == "UI shipped"
    assert items["ExoMind reviewer"].state == "audit running"


def test_exact_update_keeps_previous_state_as_history(tmp_path: Path) -> None:
    ws = _ws(tmp_path, lang="tr")
    upsert_thread(ws, "LOBİ 6", "ses kartı entegrasyonu")
    res = upsert_thread(ws, "lobi 6", "deploy sırada")
    assert res["action"] == "updated" and res["matched"] == "exact"
    text = ws.threads_path.read_text(encoding="utf-8")
    assert "- **State:** deploy sırada" in text
    assert "- **Previous:** ses kartı entegrasyonu" in text
    assert text.count("### LOBİ 6") == 1


# ---------------------------------------------------------------------------
# L5: reopen keeps Resolution; heading variants accepted like parse_threads
# ---------------------------------------------------------------------------


def test_reopen_keeps_previous_resolution(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    upsert_thread(ws, "Billing retries", "in progress")
    close_thread(ws, "Billing retries", note="shipped in v2")
    res = upsert_thread(ws, "Billing retries", "regression found")
    assert res["action"] == "reopened"
    text = ws.threads_path.read_text(encoding="utf-8")
    assert "- **Previous resolution:** shipped in v2" in text
    assert _threads(ws)["Billing retries"].section == "open"


def test_heading_variants_are_honoured_for_update_and_close(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    ws.threads_path.write_text(
        "# Threads\n\n## 🧵 Open Threads (active)\n\n### Alpha\n- **Meta:** status=open, updated=2026-12-01\n"
        "- **State:** a\n\n## Closed Threads — archive\n",
        encoding="utf-8",
    )
    assert upsert_thread(ws, "Alpha", "b")["action"] == "updated"
    assert close_thread(ws, "Alpha")["action"] == "closed"
    text = ws.threads_path.read_text(encoding="utf-8")
    assert text.count("### Alpha") == 1
    assert "## Open Threads\n" not in text and "## Closed Threads\n\n### Alpha" not in text
    assert _threads(ws)["Alpha"].section == "closed"


# ---------------------------------------------------------------------------
# M1 / M2: expired rules and the Rules.md fallback
# ---------------------------------------------------------------------------


def test_all_rules_expired_are_not_reinjected_from_rules_md(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    ws.remember("Always pin dependencies with hashes.", force_rule=True, expires_at="2000-01-01T00:00:00Z")
    ws.remember("Use pathlib instead of os.path.", force_rule=True, paths="src/**/*.py")
    block = run_session_start(ws, budget=1000)["context_block"]
    assert "pin dependencies" not in block and "pathlib" not in block

    rules_md = ws.rules_path.read_text(encoding="utf-8")
    assert "<!-- exomind: expires_at=2000-01-01T00:00:00Z -->" in rules_md
    assert "<!-- exomind: paths=src/**/*.py -->" in rules_md
    # <= 0.6.5-style bullet parser still sees exactly the rule texts -> parity and sync stay intact
    assert _parse_rules_md_lines(ws.rules_path) == [
        "Always pin dependencies with hashes.",
        "Use pathlib instead of os.path.",
    ]
    assert run_doctor(ws, tmp_path)["checks"]["rules_parity_ok"] is True
    # Fallback parser (empty DB) honours the metadata comments
    assert _rules_md_bullets(ws) == []
    assert "<!-- exomind:" not in block


def test_readd_of_expired_rule_without_expiry_makes_it_permanent(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    old = ws.remember("Never deploy on Friday.", force_rule=True, expires_at="2000-01-01T00:00:00Z")
    again = ws.remember("Never deploy on Friday.", force_rule=True)
    assert again.card_id == old.card_id
    assert "expires_at" not in again.metadata
    assert "Never deploy on Friday." in run_session_start(ws, budget=1000)["context_block"]
    assert "expires_at" not in ws.rules_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# M3: retier ordering, rollback and supersession reporting
# ---------------------------------------------------------------------------


def test_retier_failure_never_leaves_card_archived_without_successor(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    card = ws.remember("Sprint status: v0.3 PASS, signup flow in design.", force_rule=True)
    with patch.object(type(ws), "remember", side_effect=RuntimeError("disk full")):
        with pytest.raises(RuntimeError):
            ws.retier_card(card.card_id, "semantic")
    still = ws.sqlite_store.get_card(card.card_id)
    assert still is not None and still.tier == MemoryTier.RULE and not still.metadata.get("archived")

    real_forget = type(ws).forget_card
    calls: list[str] = []

    def _flaky_forget(self, identifier, **kw):
        calls.append(identifier)
        if len(calls) == 1:
            raise OSError("locked")
        return real_forget(self, identifier, **kw)

    with patch.object(type(ws), "forget_card", _flaky_forget):
        with pytest.raises(OSError):
            ws.retier_card(card.card_id, "semantic")
    assert not ws.sqlite_store.get_card(card.card_id).metadata.get("archived")
    semantic_live = [c for c in ws.list_cards(tier="semantic") if "Sprint status" in c.text]
    assert semantic_live == []  # rolled back


def test_retier_to_rule_reports_superseded_rules(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    old_rule = ws.remember("Always use PostgreSQL in production.", force_rule=True)
    fact = ws.remember("Never use PostgreSQL in production, always use MySQL instead.", force_semantic=True)
    res = ws.retier_card(fact.card_id, "rule")
    assert old_rule.card_id in res["superseded_card_ids"]
    from exomind.mcp_server import MCP_TOOLS

    desc = next(t for t in MCP_TOOLS if t["name"] == "exomind_retier")["description"]
    assert "without data loss" not in desc and "superseded_card_ids" in desc


# ---------------------------------------------------------------------------
# M4: doctor warns about v0.7.0-only profile keys
# ---------------------------------------------------------------------------


def test_doctor_warns_when_new_profile_keys_are_set(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    assert not any("0.6.5" in w for w in run_doctor(ws, tmp_path)["warnings"])
    set_profile_value(ws.profile, "rule_lane_tokens", 400)
    ws._save_profile()
    assert any("rule_lane_tokens" in w and "0.6.5" in w for w in run_doctor(ws, tmp_path)["warnings"])


# ---------------------------------------------------------------------------
# M5: git-pulled cards / hand-edited Rules.md reach session-start without `exomind sync`
# ---------------------------------------------------------------------------


def test_session_start_reconciles_git_pulled_rules_and_hand_edits(tmp_path: Path) -> None:
    a_root, b_root = tmp_path / "laptop", tmp_path / "vps"
    a_root.mkdir()
    b_root.mkdir()
    ws_a = _ws(a_root, project="Shared")
    ws_b = _ws(b_root, project="Shared")
    run_session_start(ws_b, budget=1000)  # B records its markdown signature

    new_rule = ws_a.remember("Never force-push to master.", force_rule=True)
    # "git pull" on B: card file + Rules.md arrive, B's per-machine memory.sqlite is untouched
    src = ws_a.cards_dir / ws_a.dialogue_id / f"{new_rule.card_id}.md"
    dst_dir = ws_b.cards_dir / ws_b.dialogue_id
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst_dir / src.name)
    shutil.copy2(ws_a.rules_path, ws_b.rules_path)

    ws_b = load_active_workspace(b_root)
    assert ws_b is not None
    res = run_session_start(ws_b, budget=1000)
    assert "Never force-push to master." in res["context_block"]
    assert res["markdown_reconcile"]["cards_added"] == 1

    # Unchanged files -> the reconcile is skipped entirely (mtime-gated)
    from exomind import doctor

    with patch.object(doctor, "_sync_cards_from_markdown", side_effect=AssertionError("must be gated")):
        assert run_session_start(ws_b, budget=1000)["markdown_reconcile"] is None

    # Hand edit: user deletes the bullet from Rules.md -> rule is deactivated at next session start
    text = ws_b.rules_path.read_text(encoding="utf-8").replace("- Never force-push to master.\n", "")
    ws_b.rules_path.write_text(text, encoding="utf-8")
    res = run_session_start(ws_b, budget=1000)
    assert "Never force-push to master." not in res["context_block"]
    assert res["markdown_reconcile"]["rules_deactivated"] == 1


def test_reconcile_skips_rules_md_with_conflict_markers(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    ws.remember("Keep commits small.", force_rule=True)
    ws.rules_path.write_text("# Rules\n\n<<<<<<< HEAD\n- Keep commits small.\n=======\n- X\n>>>>>>> b\n", encoding="utf-8")
    res = run_session_start(ws, budget=1000)
    assert res["markdown_reconcile"]["skipped"] == "rules_md_conflict_markers"
    assert "Keep commits small." in res["context_block"]


# ---------------------------------------------------------------------------
# L1: <private> stripped at every sink
# ---------------------------------------------------------------------------


def test_private_stripped_in_receipts_inbox_threads_and_vault_index(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    assert cli_main(
        ["receipt", "--summary", "Rotated <private>sk-receipt-1</private> key", "--decision", "use <private>pw-2</private>",
         "--dir", str(tmp_path), "--json"],
        output_fn=lambda _s: None,
    ) == 0
    inbox = tmp_path / "inbox.md"
    inbox.write_text(
        "- THREAD: Mobile <private>secret-title</private> sync: state <private>multi\nline-secret</private> ok\n"
        "- Wifi password <private>hunter3</private> lives in 1Password\n- <private>only-secret</private>\n",
        encoding="utf-8",
    )
    from exomind.portable import ingest_inbox

    ingest_inbox(ws, inbox)
    upsert_thread(ws, "Ops <private>vault-token</private>", "note <private>tok-9</private>")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "ops.md").write_text("# Ops\n\nDeploy key <private>note-secret</private> rotates.\n", encoding="utf-8")
    from exomind.vault_index import search_vault_docs

    hits = search_vault_docs(ws, "Deploy key rotates")
    assert hits and all("note-secret" not in h.snippet for h in hits)
    from contextlib import closing

    with closing(ws.sqlite_store._connect()) as conn:
        indexed = " ".join(
            str(v) for row in conn.execute("SELECT title, headings, body, folded_text FROM vault_docs_fts") for v in row
        ) + " ".join(str(r[0]) for r in conn.execute("SELECT body_preview FROM vault_docs"))
    assert "note-secret" not in indexed and "note secret" not in indexed

    blob = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in ws.workspace_dir.rglob("*") if p.is_file() and p.suffix in {".md", ".json"})
    for secret in ("sk-receipt-1", "pw-2", "secret-title", "line-secret", "hunter3", "only-secret", "vault-token", "tok-9", "note-secret"):
        assert secret not in blob, secret


# ---------------------------------------------------------------------------
# L2: invalid globs rejected at write time; legacy bad globs never break hooks
# ---------------------------------------------------------------------------


def test_invalid_path_glob_rejected_and_legacy_bad_glob_fails_safe(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    with pytest.raises(ValueError, match="Invalid path glob"):
        ws.remember("Use tabs.", force_rule=True, paths="src/[]x")
    out: list[str] = []
    assert cli_main(["remember", "Use tabs.", "--paths", "src/[]x", "--dir", str(tmp_path)], output_fn=out.append) == 2

    card = ws.remember("Use pathlib.", force_rule=True, paths="src/**/*.py")
    card.metadata["paths"] = ["src/[]x", "src/**/*.py"]  # hand-corrupted card on another machine
    ws.sqlite_store.upsert_card(card)
    res = run_user_prompt(ws, prompt="Please refactor src/app.py now", stdin_payload={"session_id": "g1"})
    assert "Use pathlib." in res["context_block"]


# ---------------------------------------------------------------------------
# L3: the rule lane never vanishes silently
# ---------------------------------------------------------------------------


def test_rule_lane_pointer_survives_tiny_char_budget(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    for i in range(5):
        ws.remember(f"Rule number {i} keeps tests green.", force_rule=True, auto_supersede=False)
    res = run_session_start(ws, budget=1000, char_ceiling=220)
    assert "[+5 more rules: exomind list --tier rule]" in res["context_block"]
    assert any(t["section"] == "rules" for t in res["truncated_sections"])
    assert len(res["context_block"]) <= 220


# ---------------------------------------------------------------------------
# L4: viewer + doctor agree with the lint and per-harness ceilings
# ---------------------------------------------------------------------------


def test_viewer_uses_rule_lint_and_doctor_reports_per_harness(tmp_path: Path) -> None:
    ws = _ws(tmp_path, lang="tr")
    tr_rule = (
        "Cem ile konuşurken samimi, kısa, direkt ve akıcı Türkçe kullan; kurumsal dolgu, gereksiz özür ve "
        "uzun girişlerden kaçın, teknik terimleri gerektiğinde İngilizce bırak, örnekleri somut tut, cevapları şişirme"
    )
    ok_rule = ws.remember(tr_rule, force_rule=True)
    bad_rule = ws.remember("LOBİ 6 durumu: v0.6.5 yayınlandı, testler PASS.", force_rule=True)
    from exomind.viewer import rules_report

    rep = {r["card_id"]: r for r in rules_report(ws)["rules"]}
    assert rep[ok_rule.card_id]["rule_tokens"] > 60 and rep[ok_rule.card_id]["looks_like_fact"] is False
    assert rep[bad_rule.card_id]["looks_like_fact"] is True

    hyg = run_doctor(ws, tmp_path)["checks"]["hygiene"]
    assert {"claude", "codex"} <= set(hyg["rules_shown_in_full_by_harness"])
    assert hyg["rules_shown_in_full_by_harness"]["claude"] == hyg["rules_total"] == 2


def test_viewer_retier_rejects_episodic(tmp_path: Path) -> None:
    import http.client
    import threading

    from exomind.viewer import TOKEN_HEADER, create_viewer_server

    ws = _ws(tmp_path)
    card = ws.remember("Always write tests.", force_rule=True)
    server = create_viewer_server(tmp_path, port=0, token="tok-123")
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=30)
        conn.request(
            "POST",
            "/api/retier",
            body=json.dumps({"id": card.card_id, "tier": "episodic"}).encode("utf-8"),
            headers={
                "Host": f"127.0.0.1:{server.port}",
                TOKEN_HEADER: "tok-123",
                "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{server.port}",
            },
        )
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 400
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)
    assert ws.sqlite_store.get_card(card.card_id).tier == MemoryTier.RULE


# ---------------------------------------------------------------------------
# M6: Codex PostToolUse envelope matches Codex's PostToolUseHookSpecificOutputWire schema
# ---------------------------------------------------------------------------


def test_codex_post_tool_envelope_has_only_schema_keys(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    ws.remember("Use pathlib.", force_rule=True, paths="src/**/*.py")
    out: list[str] = []
    assert cli_main(
        ["hook", "post-tool", "--harness", "codex", "--dir", str(tmp_path)],
        output_fn=out.append,
        stdin_text=json.dumps({"session_id": "cx", "tool_input": {"file_path": str(tmp_path / "src" / "a.py")}}),
    ) == 0
    payload = json.loads(out[-1])
    assert set(payload) == {"hookSpecificOutput"}
    assert set(payload["hookSpecificOutput"]) == {"hookEventName", "additionalContext"}
    assert payload["hookSpecificOutput"]["hookEventName"] == "PostToolUse"


# ---------------------------------------------------------------------------
# v0.7.1: Python 3.11 syntax compatibility (PEP 701 f-string guard)
# ---------------------------------------------------------------------------


def test_no_python_312_only_pep701_fstring_syntax() -> None:
    """Catch Python 3.12+ PEP 701 f-string expressions that raise SyntaxError on Python 3.11."""
    import io
    import re
    import tokenize

    repo_root = Path(__file__).resolve().parents[1]
    targets = sorted(
        list((repo_root / "src" / "exomind").rglob("*.py"))
        + list((repo_root / "tests").rglob("*.py"))
    )
    assert targets

    fstart = getattr(tokenize, "FSTRING_START", None)
    fmid = getattr(tokenize, "FSTRING_MIDDLE", None)
    fend = getattr(tokenize, "FSTRING_END", None)

    def _quote_delim(raw: str) -> str:
        m = re.match(r"^[rRbBuUfF]*(?P<q>'''|\"\"\"|'|\")", raw)
        return m.group("q") if m else ""

    violations: list[str] = []
    for path in targets:
        src = path.read_text(encoding="utf-8")
        if fstart is None:
            compile(src, str(path), "exec")
            continue
        # Stack of (outer_quote_delim, brace_depth)
        stack: list[tuple[str, int]] = []
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            ttype, tstr, (lineno, _), _, _ = tok
            if ttype == fstart:
                q = _quote_delim(tstr)
                if stack and stack[-1][1] > 0:
                    outer_q = stack[-1][0]
                    if q and outer_q and (q == outer_q or (len(outer_q) == 1 and outer_q in q)):
                        violations.append(f"{path.relative_to(repo_root)}:{lineno}: nested quote {q!r} in f-string")
                stack.append((q, 0))
                continue
            if ttype == fend:
                if stack:
                    stack.pop()
                continue
            if not stack or ttype == fmid:
                continue
            if ttype == tokenize.OP and tstr == "{":
                oq, depth = stack[-1]
                stack[-1] = (oq, depth + 1)
                continue
            if ttype == tokenize.OP and tstr == "}":
                oq, depth = stack[-1]
                stack[-1] = (oq, max(0, depth - 1))
                continue
            if stack[-1][1] <= 0:
                continue
            if ttype == tokenize.COMMENT:
                violations.append(f"{path.relative_to(repo_root)}:{lineno}: comment inside f-string expr ({tstr!r})")
            if "\\" in tstr:
                violations.append(f"{path.relative_to(repo_root)}:{lineno}: backslash inside f-string expr ({tstr!r})")
            if ttype == tokenize.STRING:
                inner_q = _quote_delim(tstr)
                outer_q = stack[-1][0]
                if inner_q and outer_q and (inner_q == outer_q or (len(outer_q) == 1 and outer_q in inner_q)):
                    violations.append(f"{path.relative_to(repo_root)}:{lineno}: same quote {inner_q!r} in f-string expr")
    assert not violations, "Python 3.11-incompatible PEP 701 f-strings found:\n" + "\n".join(violations)
