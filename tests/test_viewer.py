"""Tests for the loopback-only ExoMind web viewer (`exomind ui`)."""

from __future__ import annotations

import http.client
import json
import threading
from pathlib import Path
from typing import Any, Iterator

import pytest

from exomind.cli import build_parser
from exomind.onboarding import ExoMindProfile, init_exomind_workspace
from exomind.viewer import TOKEN_HEADER, _call_retier, create_viewer_server

LONG_RULE = (
    "Proje bilgisi: LOBİ 6 sahnesi için Apex Agent köprüsü, HyperFrames render hattı, video QA kontrol listesi, "
    "ses miksajı, altyazı zamanlaması, renk düzeltme, dışa aktarma profilleri ve yayın takvimi her zaman "
    "aynı klasör yapısında tutulur; her teslimde çözünürlük, kare hızı, bit hızı ve ses seviyesi ölçülür."
)


def _init_ws(tmp_path: Path):
    profile = ExoMindProfile(
        language="tr",
        user_name="Cem",
        project_name="ViewerApp",
        rules=["Always write tests.", LONG_RULE],
    )
    ws = init_exomind_workspace(tmp_path, profile)
    ws.remember("Kullanıcı Eskişehir'de matematik okuyor; ğüşıöç karakterleri düzgün görünmeli.", force_semantic=True)
    return ws


@pytest.fixture()
def viewer(tmp_path: Path) -> Iterator[tuple[Any, Any]]:
    ws = _init_ws(tmp_path)
    server = create_viewer_server(tmp_path, port=0, token="test-token-123")
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        yield server, ws
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)


def _req(
    server: Any,
    method: str,
    path: str,
    *,
    token: str | None = "test-token-123",
    host: str | None = None,
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any, dict[str, str]]:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=30)
    try:
        hdrs = {"Host": host if host is not None else f"127.0.0.1:{server.port}"}
        if token is not None:
            hdrs[TOKEN_HEADER] = token
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        hdrs.update(headers or {})
        conn.request(method, path, body=data, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        ctype = resp.getheader("Content-Type", "")
        payload: Any = json.loads(raw.decode("utf-8")) if "json" in ctype else raw.decode("utf-8")
        return resp.status, payload, {k.lower(): v for k, v in resp.getheaders()}
    finally:
        conn.close()


def test_binds_loopback_on_ephemeral_port(viewer) -> None:
    server, _ = viewer
    assert server.server_address[0] == "127.0.0.1"
    assert server.port > 0
    assert server.launch_url == f"http://127.0.0.1:{server.port}/#t=test-token-123"


def test_static_shell_served_with_strict_headers(viewer) -> None:
    server, _ = viewer
    status, body, headers = _req(server, "GET", "/", token=None)
    assert status == 200
    assert "ExoMind Viewer" in body
    assert "default-src 'none'" in headers["content-security-policy"]
    assert headers["x-frame-options"] == "DENY"
    for asset in ("/viewer.css", "/viewer.js"):
        st, _, _ = _req(server, "GET", asset, token=None)
        assert st == 200
    st, _, _ = _req(server, "GET", "/../pyproject.toml", token=None)
    assert st == 404


def test_rejects_missing_or_wrong_token(viewer) -> None:
    server, _ = viewer
    assert _req(server, "GET", "/api/overview", token=None)[0] == 401
    assert _req(server, "GET", "/api/overview", token="nope")[0] == 401
    assert _req(server, "POST", "/api/forget", token=None, body={"id": "x"})[0] == 401


def test_rejects_foreign_host_even_with_token(viewer) -> None:
    server, _ = viewer
    assert _req(server, "GET", "/api/overview", host="evil.example.com")[0] == 403
    assert _req(server, "GET", "/api/overview", host=f"evil.example.com:{server.port}")[0] == 403
    assert _req(server, "GET", "/api/overview", host="127.0.0.1:1")[0] == 403
    assert _req(server, "GET", "/", token=None, host="attacker.test")[0] == 403
    assert _req(server, "GET", "/api/overview", host=f"localhost:{server.port}")[0] == 200


def test_rejects_foreign_origin_on_post_and_options(viewer) -> None:
    server, ws = viewer
    rid = ws.list_cards(tier="rule")[0].card_id
    st, _, _ = _req(server, "POST", "/api/forget", body={"id": rid}, headers={"Origin": "https://evil.example"})
    assert st == 403
    assert _req(server, "OPTIONS", "/api/forget")[0] == 405
    assert len(ws.list_cards(tier="rule")) == 2


def test_overview_and_rules_listing(viewer) -> None:
    server, _ = viewer
    st, ov, _ = _req(server, "GET", "/api/overview")
    assert st == 200
    assert ov["project_slug"] == "viewerapp"
    assert ov["tier_counts"]["rule"] == 2
    assert ov["tier_counts"]["semantic"] >= 1
    assert isinstance(ov["retier_available"], bool)

    st, rules, _ = _req(server, "GET", "/api/rules")
    assert st == 200
    assert rules["count"] == 2
    toks = [r["rule_tokens"] for r in rules["rules"]]
    assert toks == sorted(toks, reverse=True)
    top = rules["rules"][0]
    assert top["text"] == LONG_RULE
    assert top["looks_like_fact"] is True
    assert rules["rules"][1]["looks_like_fact"] is False
    assert rules["fact_like_count"] == 1


def test_cards_threads_sessions_listing(viewer) -> None:
    server, _ = viewer
    st, cards, _ = _req(server, "GET", "/api/cards")
    assert st == 200
    texts = [c["text"] for c in cards["cards"]]
    assert any("ğüşıöç" in t for t in texts)
    st, sem, _ = _req(server, "GET", "/api/cards?tier=semantic")
    assert st == 200 and all(c["tier"] == "semantic" for c in sem["cards"])
    assert _req(server, "GET", "/api/cards?tier=bogus")[0] == 400

    st, th, _ = _req(server, "GET", "/api/threads")
    assert st == 200 and set(th) == {"open", "closed"}
    st, ss, _ = _req(server, "GET", "/api/sessions")
    assert st == 200 and "sessions" in ss


def test_forget_action_soft_archives(viewer) -> None:
    server, ws = viewer
    target = next(c for c in ws.list_cards(tier="rule") if c.text and "tests" in c.text.lower())
    origin = f"http://127.0.0.1:{server.port}"
    st, res, _ = _req(server, "POST", "/api/forget", body={"id": target.card_id}, headers={"Origin": origin})
    assert st == 200, res
    assert res["archived"] is True
    remaining = ws.list_cards(tier="rule")
    assert target.card_id not in {c.card_id for c in remaining}
    assert "~~Always write tests.~~" in ws.rules_path.read_text(encoding="utf-8")
    assert (ws.archive_dir / "forgotten.md").exists()

    st, err, _ = _req(server, "POST", "/api/forget", body={"id": "does-not-exist"})
    assert st == 400 and "not found" in err["error"].lower()


def test_supersede_action_and_post_validation(viewer) -> None:
    server, ws = viewer
    target = ws.list_cards(tier="rule")[0]
    st, res, _ = _req(server, "POST", "/api/supersede", body={"id": target.card_id, "text": "Her zaman test yaz."})
    assert st == 200, res
    assert res["superseded_card_id"] == target.card_id
    assert _req(server, "POST", "/api/supersede", body={"id": target.card_id, "text": "  "})[0] == 400
    # wrong content type and GET-only enforcement
    st, _, _ = _req(server, "POST", "/api/forget", headers={"Content-Type": "text/plain", "Content-Length": "2"})
    assert st in (400, 415)
    assert _req(server, "GET", "/api/forget")[0] == 404


def test_retier_feature_detection(viewer) -> None:
    server, ws = viewer
    if hasattr(ws, "retier_card"):
        pytest.skip("retier_card exists in this build; endpoint exercised by its own tests")
    assert _req(server, "POST", "/api/retier", body={"id": "x", "tier": "semantic"})[0] == 501


def test_call_retier_adapts_to_signature() -> None:
    calls: list[tuple] = []

    class KwWs:
        def retier_card(self, identifier: str, *, new_tier: str) -> dict:
            calls.append(("kw", identifier, new_tier))
            return {"ok": True}

    class PosWs:
        def retier_card(self, identifier, target):
            calls.append(("pos", identifier, target))

    _call_retier(KwWs(), "c1", "semantic")
    _call_retier(PosWs(), "c2", "semantic")
    assert calls == [("kw", "c1", "semantic"), ("pos", "c2", "semantic")]


def test_cli_registers_ui_subcommand() -> None:
    args = build_parser().parse_args(["ui", "--port", "0", "--no-open"])
    assert args.command == "ui" and args.no_open is True and args.port == 0
