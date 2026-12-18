"""Comprehensive v0.6.0 test suite: portable export/redaction, mobile inbox ingest, 12-tool MCP, HTTP bridge + OAuth 2.1, and setup prompts."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import re
import threading
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import pytest

from exomind import (
    ExoMindHTTPServer,
    ExoMindMCPServer,
    __version__,
    build_setup_prompt,
    create_http_server,
    export_context_bundle,
    ingest_inbox,
    maybe_auto_export,
    redact_secrets,
    render_setup_prompt,
    resolve_export_path,
    serve_http,
)
from exomind.cli import main as cli_main
from exomind.continuity import parse_threads, upsert_thread
from exomind.doctor import sync_workspace
from exomind.hooks import run_session_end
from exomind.mcp_server import MCP_TOOLS
from exomind.onboarding import ExoMindProfile, ExoMindWorkspace, init_exomind_workspace, load_active_workspace
from exomind.prompts import PROMPT_AGENTS


def _init_ws(
    base_dir: Path,
    *,
    project: str = "MobileApp",
    lang: str = "en",
    rules: list[str] | None = None,
    goals: list[str] | None = None,
) -> ExoMindWorkspace:
    profile = ExoMindProfile(
        language=lang,  # type: ignore[arg-type]
        user_name="Cem",
        user_context="AI Systems Engineer",
        agent_name="Oryen",
        project_name=project,
        goals=goals if goals is not None else ["Ship v0.6.0 mobile bridge", "Keep zero new deps"],
        rules=rules if rules is not None else ["Always use PostgreSQL for production", "Never leak API keys"],
    )
    return init_exomind_workspace(base_dir, profile)


def _http_request(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        req_headers = dict(headers or {})
        raw_body: bytes | None = None
        if isinstance(body, str):
            raw_body = body.encode("utf-8")
        elif isinstance(body, bytes):
            raw_body = body
        conn.request(method, path, body=raw_body, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, data
    finally:
        conn.close()


@pytest.fixture()
def live_http_server(tmp_path: Path):
    ws = _init_ws(tmp_path)
    ws.remember("Redis cache TTL is 300 seconds for session tokens.")
    upsert_thread(ws, "Mobile Sync", "Testing HTTP MCP bridge")

    token = "test-owner-secret-token-1234567890"
    server = create_http_server(
        base_dir=tmp_path,
        host="127.0.0.1",
        port=0,
        token=token,
        public_url="https://mem.example.com",
        cors_origins=("https://claude.ai",),
        rate_limit_rpm=200,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, port, token, tmp_path
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


# ---------------------------------------------------------------------------
# 0. Version & Exports
# ---------------------------------------------------------------------------


def test_v06_version_and_lazy_exports() -> None:
    assert __version__ == "0.6.1"
    assert callable(redact_secrets)
    assert callable(export_context_bundle)
    assert callable(ingest_inbox)
    assert callable(resolve_export_path)
    assert callable(maybe_auto_export)
    assert callable(create_http_server)
    assert callable(serve_http)
    assert callable(build_setup_prompt)
    assert callable(render_setup_prompt)
    assert ExoMindHTTPServer is not None


# ---------------------------------------------------------------------------
# 1. Secret Redaction & Portable Context Export
# ---------------------------------------------------------------------------


def test_redact_secrets_all_six_families_and_idempotency() -> None:
    sample = (
        "Authorization: Bearer abcdef1234567890XYZ==\n"
        "OpenAI: sk-proj-abcdefghijklmnopqrstuvwxyz123456\n"
        "GitHub classic: ghp_1234567890abcdefghijklmnop\n"
        "GitHub PAT: github_pat_1234567890_abcdefghijklmnop\n"
        "Google: AIzaSyD-1234567890abcdefghijklmnopqrstuvwx\n"
        "Slack: xoxb-1234567890-abcdefghij\n"
        "Env: API_KEY=super_secret_value_123456\n"
        "Already: [REDACTED]\n"
    )
    redacted, count = redact_secrets(sample)
    assert count == 7
    assert "abcdef1234567890XYZ" not in redacted
    assert "sk-proj-" not in redacted
    assert "ghp_1234567890" not in redacted
    assert "github_pat_1234567890" not in redacted
    assert "AIzaSyD-" not in redacted
    assert "xoxb-1234567890" not in redacted
    assert "super_secret_value_123456" not in redacted
    assert "Bearer [REDACTED]" in redacted
    assert "API_KEY=[REDACTED]" in redacted

    # Second pass must be a no-op (never mutates [REDACTED])
    redacted2, count2 = redact_secrets(redacted)
    assert redacted2 == redacted
    assert count2 == 0


def test_export_context_bundle_goals_redaction_budget_and_atomic_out(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    ws.remember("Production webhook uses Bearer supersecrettoken987654321 and Redis cache.")
    upsert_thread(ws, "OAuth Bridge", "Implementing PKCE S256")
    run_session_end(ws, summary="Completed portable export design", files=["src/exomind/portable.py"])

    out_file = tmp_path / "drive" / "ExoMind-Context.md"
    res = export_context_bundle(ws, budget=4000, fmt="md", redact=True, out_path=out_file)
    assert out_file.is_file()
    assert res["out_path"] == str(out_file)
    assert res["redacted"] is True
    assert res["redactions_count"] >= 1
    assert res["tokens_used"] <= 4000

    content = out_file.read_text(encoding="utf-8")
    assert "# ExoMind Context Bundle — MobileApp" in content
    assert "## Invariant Rules (M_rule, omega=5.0)" in content
    assert "## Project Goals" in content
    assert "Ship v0.6.0 mobile bridge" in content
    assert "## Active Open Threads" in content
    assert "OAuth Bridge" in content
    assert "## Recent Session Handoffs" in content
    assert "supersecrettoken987654321" not in content
    assert "[REDACTED]" in content

    # --no-redact preserves raw value
    res_raw = export_context_bundle(ws, budget=4000, fmt="json", redact=False, query="Redis cache")
    parsed_json = json.loads(res_raw["content"])
    assert parsed_json["schema"] == "exomind.context.v1"
    assert parsed_json["redacted"] is False
    assert "supersecrettoken987654321" in res_raw["content"]

    # Budget=0 yields empty sections and 0 tokens
    res_zero = export_context_bundle(ws, budget=0, fmt="md")
    assert res_zero["tokens_used"] == 0

    # Validation errors
    with pytest.raises(ValueError):
        export_context_bundle(ws, budget=-1)
    with pytest.raises(ValueError):
        export_context_bundle(ws, fmt="xml")  # type: ignore[arg-type]


def test_auto_export_hooks_via_env_and_profile_fail_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _init_ws(tmp_path)
    auto_file = tmp_path / "sync-drive" / "Context.md"
    monkeypatch.setenv("EXOMIND_EXPORT_PATH", str(auto_file))

    sync_res = sync_workspace(ws)
    assert sync_res["auto_export"]["exported"] is True
    assert auto_file.is_file()

    # Session end also triggers auto-export
    auto_file.unlink()
    end_res = run_session_end(ws, summary="Verified auto-export on session-end")
    assert end_res["auto_export"]["exported"] is True
    assert auto_file.is_file()

    # Fail-open when target path is a directory (cannot overwrite dir with file)
    bad_dir = tmp_path / "is_a_directory"
    bad_dir.mkdir()
    monkeypatch.setenv("EXOMIND_EXPORT_PATH", str(bad_dir))
    fail_res = maybe_auto_export(ws)
    assert fail_res is not None
    assert fail_res["exported"] is False
    assert fail_res["error"]

    # profile.yaml export_path fallback when env var is unset
    monkeypatch.delenv("EXOMIND_EXPORT_PATH", raising=False)
    ws.profile.export_path = "relative-export/ExoMind.md"
    resolved = resolve_export_path(ws)
    assert resolved == tmp_path / "relative-export" / "ExoMind.md"


# ---------------------------------------------------------------------------
# 2. Mobile Inbox Ingestion
# ---------------------------------------------------------------------------


def test_ingest_inbox_routing_idempotency_and_clear(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    inbox = tmp_path / "ExoMind-Inbox.md"
    inbox.write_text(
        "# Mobile Notes\n\n"
        "<!-- comment -->\n"
        "---\n"
        "- RULE: Always pin Python 3.11+ in CI\n"
        "- [ ] KURAL: Asla mock veri ile test geçme\n"
        "1. THREAD: Mobile Auth: Verify OAuth 2.1 PKCE flow\n"
        "* KONU: Drive Sync\n"
        "- We decided to cache OpenAPI schema dynamically.\n",
        encoding="utf-8",
    )

    r1 = ingest_inbox(ws, inbox, clear=False)
    assert r1["total_parsed"] == 5
    assert r1["ingested_count"] == 5
    assert r1["skipped_duplicates"] == 0
    assert r1["rules_added"] == 2
    assert r1["threads_updated"] == 2
    assert r1["memories_added"] == 1
    assert r1["cleared"] is False

    # Verify source="mobile-inbox" metadata on ingested cards
    cards = ws.list_cards()
    mobile_cards = [c for c in cards if c.metadata.get("source") == "mobile-inbox"]
    assert len(mobile_cards) == 3

    # Verify threads created
    threads = parse_threads(ws.threads_path.read_text(encoding="utf-8"))
    titles = {t.title for t in threads if t.section == "open"}
    assert {"Mobile Auth", "Drive Sync"} <= titles

    # Re-run must be 100% idempotent (0 new items, 5 skipped)
    r2 = ingest_inbox(ws, inbox, clear=True)
    assert r2["ingested_count"] == 0
    assert r2["skipped_duplicates"] == 5
    assert r2["cleared"] is True
    assert inbox.read_text(encoding="utf-8") == ""

    # Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        ingest_inbox(ws, tmp_path / "does-not-exist.md")


# ---------------------------------------------------------------------------
# 3. 12-Tool MCP Server + Thread Safety + Remote & Read-Only Guards
# ---------------------------------------------------------------------------


def test_mcp_12_tools_context_session_end_and_remote_guards(tmp_path: Path) -> None:
    _init_ws(tmp_path)
    assert len(MCP_TOOLS) == 12

    srv = ExoMindMCPServer(base_dir=tmp_path, remote_mode=True)
    # exomind_context
    ctx_resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "exomind_context", "arguments": {"budget": 2000, "format": "md"}},
        }
    )
    assert ctx_resp is not None and ctx_resp["result"]["isError"] is False
    ctx_data = json.loads(ctx_resp["result"]["content"][0]["text"])
    assert "ExoMind Context Bundle" in ctx_data["content"]

    # exomind_session_end tags source="remote-http"
    end_resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "exomind_session_end",
                "arguments": {
                    "summary": "Saved from remote MCP",
                    "facts": ["Remote MCP handoff works cleanly"],
                },
            },
        }
    )
    assert end_resp is not None and end_resp["result"]["isError"] is False
    end_data = json.loads(end_resp["result"]["content"][0]["text"])
    # Remote mode strips host absolute path prefixes from daily_log
    assert str(tmp_path) not in end_data["daily_log"]

    ws = load_active_workspace(tmp_path)
    assert ws is not None
    assert any(c.metadata.get("source") == "remote-http" for c in ws.list_cards())

    # Remote mode blocks exomind_doctor(fix=True)
    doc_fix = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "exomind_doctor", "arguments": {"fix": True}},
        }
    )
    assert doc_fix is not None and doc_fix["result"]["isError"] is True
    assert "disabled in remote mode" in doc_fix["result"]["content"][0]["text"]

    # Read-only mode blocks mutating tools
    ro_srv = ExoMindMCPServer(base_dir=tmp_path, read_only=True)
    rem_ro = ro_srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "exomind_remember", "arguments": {"text": "Should fail"}},
        }
    )
    assert rem_ro is not None and rem_ro["result"]["isError"] is True
    assert "read-only mode" in rem_ro["result"]["content"][0]["text"]


# ---------------------------------------------------------------------------
# 4. Live HTTP Bridge: Health, OpenAPI, REST, MCP, Security & OAuth 2.1
# ---------------------------------------------------------------------------


def test_http_server_refuses_non_loopback_or_public_url_without_token(tmp_path: Path) -> None:
    _init_ws(tmp_path)
    with pytest.raises(ValueError, match="Security error"):
        create_http_server(base_dir=tmp_path, host="0.0.0.0", port=0, token="")
    with pytest.raises(ValueError, match="Security error"):
        create_http_server(base_dir=tmp_path, host="127.0.0.1", port=0, token="", public_url="https://mem.example.com")

    # CLI returns exit code 2 when refusing unsafe serve config
    out: list[str] = []
    rc = cli_main(["serve", "--dir", str(tmp_path), "--host", "0.0.0.0"], output_fn=out.append)
    assert rc == 2


def test_http_health_openapi_rest_auth_and_remote_source(live_http_server) -> None:
    _, port, token, tmp_path = live_http_server
    auth = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    # GET /health (public)
    st, _, body = _http_request(port, "GET", "/health")
    assert st == 200
    health = json.loads(body)
    assert health["status"] == "ok"
    assert health["name"] == "exomind"
    assert health["version"] == "0.6.1"

    # GET /openapi.json (public, dynamic servers, x-openai-isConsequential: false)
    st, _, body = _http_request(port, "GET", "/openapi.json")
    assert st == 200
    spec = json.loads(body)
    assert spec["openapi"] == "3.1.0"
    assert spec["servers"] == [{"url": "https://mem.example.com"}]
    assert spec["paths"]["/v1/remember"]["post"]["x-openai-isConsequential"] is False
    assert spec["paths"]["/v1/threads/close"]["post"]["x-openai-isConsequential"] is False
    assert spec["paths"]["/v1/session-end"]["post"]["x-openai-isConsequential"] is False

    # Unauthorized -> 401 with WWW-Authenticate resource_metadata
    st, hdrs, _ = _http_request(port, "GET", "/v1/status")
    assert st == 401
    assert "resource_metadata=" in hdrs.get("www-authenticate", "")
    assert "https://mem.example.com/.well-known/oauth-protected-resource" in hdrs["www-authenticate"]

    # GET /v1/status & /v1/context
    st, _, body = _http_request(port, "GET", "/v1/status", headers=auth)
    assert st == 200
    st_data = json.loads(body)
    assert st_data["project_slug"] == "mobileapp"
    assert str(tmp_path) not in st_data["workspace_dir"]

    st, _, body = _http_request(port, "GET", "/v1/context?budget=3000&format=md", headers=auth)
    assert st == 200
    assert "ExoMind Context Bundle" in json.loads(body)["content"]

    # POST /v1/remember tags source="remote-http"
    st, _, body = _http_request(
        port,
        "POST",
        "/v1/remember",
        headers=auth,
        body=json.dumps({"text": "Mobile client uses OAuth 2.1 PKCE S256", "rule": False}),
    )
    assert st == 200
    rem_data = json.loads(body)
    assert rem_data["source"] == "remote-http"

    # POST /v1/recall
    st, _, body = _http_request(
        port,
        "POST",
        "/v1/recall",
        headers=auth,
        body=json.dumps({"query": "OAuth PKCE", "budget": 500}),
    )
    assert st == 200
    rec_data = json.loads(body)
    assert any("PKCE" in c["text"] for c in rec_data["selected_cards"])

    # GET /v1/threads & POST /v1/threads/close
    st, _, body = _http_request(port, "GET", "/v1/threads?filter=open", headers=auth)
    assert st == 200
    assert json.loads(body)["count"] == 1

    st, _, body = _http_request(
        port,
        "POST",
        "/v1/threads/close",
        headers=auth,
        body=json.dumps({"title": "Mobile Sync", "note": "Verified live"}),
    )
    assert st == 200
    assert json.loads(body)["action"] == "closed"

    # POST /v1/session-end
    st, _, body = _http_request(
        port,
        "POST",
        "/v1/session-end",
        headers=auth,
        body=json.dumps({"summary": "Mobile REST test session complete"}),
    )
    assert st == 200
    assert json.loads(body)["summary"] == "Mobile REST test session complete"


def test_http_streamable_mcp_single_batch_notification_and_405(live_http_server) -> None:
    _, port, token, _ = live_http_server
    auth = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    # GET /mcp -> 405 Method Not Allowed
    st, hdrs, _ = _http_request(port, "GET", "/mcp", headers=auth)
    assert st == 405
    assert "POST" in hdrs.get("allow", "")

    # OPTIONS /mcp with allowed Origin -> 204 + CORS
    st, hdrs, _ = _http_request(port, "OPTIONS", "/mcp", headers={"Origin": "https://claude.ai"})
    assert st == 204
    assert hdrs.get("access-control-allow-origin") == "https://claude.ai"

    # Notification -> 202 Accepted
    st, _, body = _http_request(
        port,
        "POST",
        "/mcp",
        headers=auth,
        body=json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
    )
    assert st == 202
    assert body == b""

    # Single request -> 200 OK
    st, _, body = _http_request(
        port,
        "POST",
        "/mcp",
        headers=auth,
        body=json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/list", "params": {}}),
    )
    assert st == 200
    data = json.loads(body)
    assert len(data["result"]["tools"]) == 12

    # Batch array (ping + notification + status) -> 200 OK array of 2
    batch = [
        {"jsonrpc": "2.0", "id": 1, "method": "ping"},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "exomind_status", "arguments": {}}},
    ]
    st, _, body = _http_request(port, "POST", "/mcp", headers=auth, body=json.dumps(batch))
    assert st == 200
    arr = json.loads(body)
    assert isinstance(arr, list) and len(arr) == 2

    # Payload > 64 KB -> 413 Payload Too Large
    oversized = "x" * 70_000
    st, _, _ = _http_request(port, "POST", "/mcp", headers=auth, body=oversized)
    assert st == 413


def test_http_read_only_403_and_rate_limit_429(tmp_path: Path) -> None:
    _init_ws(tmp_path)
    token = "ro-secret-token-9999999999"
    server = create_http_server(
        base_dir=tmp_path,
        host="127.0.0.1",
        port=0,
        token=token,
        read_only=True,
        rate_limit_rpm=3,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        auth = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        # 1st req: POST /v1/remember -> 403 Forbidden
        st1, _, _ = _http_request(port, "POST", "/v1/remember", headers=auth, body=json.dumps({"text": "Blocked"}))
        assert st1 == 403
        # 2nd req: GET /health -> 200
        st2, _, _ = _http_request(port, "GET", "/health")
        assert st2 == 200
        # 3rd req: GET /health -> 200
        st3, _, _ = _http_request(port, "GET", "/health")
        assert st3 == 200
        # 4th req: rate limit exceeded -> 429 Too Many Requests + Retry-After
        st4, hdrs4, _ = _http_request(port, "GET", "/health")
        assert st4 == 429
        assert int(hdrs4["retry-after"]) >= 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_http_full_oauth21_dcr_pkce_s256_and_refresh_flow(live_http_server) -> None:
    _, port, owner_token, _ = live_http_server

    # 1. Discovery metadata (RFC 9728 & RFC 8414)
    st, _, body = _http_request(port, "GET", "/.well-known/oauth-protected-resource")
    assert st == 200
    pr = json.loads(body)
    assert pr["resource"] == "https://mem.example.com/mcp"

    st, _, body = _http_request(port, "GET", "/.well-known/oauth-authorization-server")
    assert st == 200
    as_meta = json.loads(body)
    assert as_meta["code_challenge_methods_supported"] == ["S256"]
    assert as_meta["registration_endpoint"] == "https://mem.example.com/oauth/register"

    # 2. Dynamic Client Registration (RFC 7591) with Mobile Gemini redirect URI
    redir_uri = "https://vertexaisearch.cloud.google.com/oauth-redirect"
    st, _, body = _http_request(
        port,
        "POST",
        "/oauth/register",
        headers={"Content-Type": "application/json"},
        body=json.dumps({"client_name": "Gemini Mobile", "redirect_uris": [redir_uri]}),
    )
    assert st == 201
    reg = json.loads(body)
    client_id = reg["client_id"]
    assert client_id.startswith("exo_cli_")

    # 3. Generate PKCE S256 verifier + challenge
    code_verifier = "exomind_pkce_verifier_0123456789abcdefghijklmnopqrstuvwxyz"
    code_challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(code_verifier.encode("ascii")).digest())
        .decode("ascii")
        .rstrip("=")
    )

    # 4. GET /oauth/authorize -> HTML consent form with CSRF nonce
    q = urlencode(
        {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redir_uri,
            "state": "xyz123",
            "scope": "exomind:read exomind:write",
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
    )
    st, _, html_body = _http_request(port, "GET", f"/oauth/authorize?{q}")
    assert st == 200
    html_text = html_body.decode("utf-8")
    m = re.search(r'name="csrf_nonce"\s+value="([^"]+)"', html_text)
    assert m is not None
    csrf_nonce = m.group(1)

    # 5a. Wrong owner token -> 403 Forbidden (consumes nonce)
    bad_form = urlencode(
        {
            "csrf_nonce": csrf_nonce,
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redir_uri,
            "state": "xyz123",
            "scope": "exomind:read exomind:write",
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
            "owner_token": "wrong-token",
        }
    )
    st, _, _ = _http_request(
        port,
        "POST",
        "/oauth/authorize",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        body=bad_form,
    )
    assert st == 403

    # 5b. Re-fetch consent page for fresh CSRF nonce and submit valid owner token -> 302 redirect with code
    st, _, html_body2 = _http_request(port, "GET", f"/oauth/authorize?{q}")
    assert st == 200
    csrf_nonce2 = re.search(r'name="csrf_nonce"\s+value="([^"]+)"', html_body2.decode("utf-8")).group(1)  # type: ignore[union-attr]
    good_form = urlencode(
        {
            "csrf_nonce": csrf_nonce2,
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redir_uri,
            "state": "xyz123",
            "scope": "exomind:read exomind:write",
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
            "owner_token": owner_token,
        }
    )
    st, hdrs, _ = _http_request(
        port,
        "POST",
        "/oauth/authorize",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        body=good_form,
    )
    assert st == 302
    loc = hdrs["location"]
    parsed_loc = urlparse(loc)
    loc_qs = parse_qs(parsed_loc.query)
    assert loc_qs["state"] == ["xyz123"]
    auth_code = loc_qs["code"][0]

    # 6a. Bad PKCE verifier -> 400 invalid_grant (consumes single-use code, so issue a second code for valid exchange)
    st, _, body = _http_request(
        port,
        "POST",
        "/oauth/token",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        body=urlencode(
            {
                "grant_type": "authorization_code",
                "code": auth_code,
                "client_id": client_id,
                "redirect_uri": redir_uri,
                "code_verifier": "wrong_verifier_value",
            }
        ),
    )
    assert st == 400
    assert json.loads(body)["error"] == "invalid_grant"

    # 6b. Issue fresh code and exchange with valid PKCE verifier -> 200 with access_token & refresh_token
    st, _, html_body3 = _http_request(port, "GET", f"/oauth/authorize?{q}")
    csrf_nonce3 = re.search(r'name="csrf_nonce"\s+value="([^"]+)"', html_body3.decode("utf-8")).group(1)  # type: ignore[union-attr]
    st, hdrs3, _ = _http_request(
        port,
        "POST",
        "/oauth/authorize",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        body=urlencode(
            {
                "csrf_nonce": csrf_nonce3,
                "response_type": "code",
                "client_id": client_id,
                "redirect_uri": redir_uri,
                "state": "xyz123",
                "scope": "exomind:read exomind:write",
                "code_challenge": code_challenge,
                "code_challenge_method": "S256",
                "owner_token": owner_token,
            }
        ),
    )
    assert st == 302
    auth_code2 = parse_qs(urlparse(hdrs3["location"]).query)["code"][0]

    st, _, body = _http_request(
        port,
        "POST",
        "/oauth/token",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        body=urlencode(
            {
                "grant_type": "authorization_code",
                "code": auth_code2,
                "client_id": client_id,
                "redirect_uri": redir_uri,
                "code_verifier": code_verifier,
            }
        ),
    )
    assert st == 200
    tok_pair = json.loads(body)
    access_token = tok_pair["access_token"]
    refresh_token = tok_pair["refresh_token"]
    assert tok_pair["token_type"] == "Bearer"

    # 7. Call POST /mcp using the OAuth access_token
    st, _, body = _http_request(
        port,
        "POST",
        "/mcp",
        headers={"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"},
        body=json.dumps({"jsonrpc": "2.0", "id": 77, "method": "ping"}),
    )
    assert st == 200
    assert json.loads(body) == {"jsonrpc": "2.0", "id": 77, "result": {}}

    # 8. Rotate refresh_token
    st, _, body = _http_request(
        port,
        "POST",
        "/oauth/token",
        headers={"Content-Type": "application/json"},
        body=json.dumps(
            {
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": client_id,
            }
        ),
    )
    assert st == 200
    rotated = json.loads(body)
    assert rotated["access_token"] != access_token
    assert rotated["refresh_token"] != refresh_token


# ---------------------------------------------------------------------------
# 5. Setup Prompts & CLI Integration
# ---------------------------------------------------------------------------


def test_setup_prompts_all_agents_en_tr_and_cli(tmp_path: Path) -> None:
    assert len(PROMPT_AGENTS) == 9
    for agent in PROMPT_AGENTS:
        for lang in ("en", "tr"):
            res = build_setup_prompt(agent=agent, lang=lang, public_url="https://exo.example.com")  # type: ignore[arg-type]
            assert res["agent"] == agent
            assert res["lang"] == lang
            assert "ExoMind" in res["prompt"]
            assert "CogMem" not in res["prompt"]
            assert "brAIn" not in res["prompt"]

    # Alias works identically
    assert render_setup_prompt("claude-mobile", lang="en", public_url="https://exo.example.com") == build_setup_prompt(
        "claude-mobile", lang="en", public_url="https://exo.example.com"
    )

    # CLI prompt --json
    out: list[str] = []
    assert cli_main(["prompt", "--agent", "chatgpt-mobile", "--lang", "en", "--json"], output_fn=out.append) == 0
    parsed = json.loads("\n".join(out))
    assert parsed["agent"] == "chatgpt-mobile"
    assert "x-openai-isConsequential" in parsed["prompt"]

    # CLI export & ingest round-trip
    _init_ws(tmp_path)
    exp_out = tmp_path / "bundle.md"
    out.clear()
    assert cli_main(["export", "--dir", str(tmp_path), "--out", str(exp_out)], output_fn=out.append) == 0
    assert exp_out.is_file()

    inbox = tmp_path / "notes.md"
    inbox.write_text("- RULE: Use UTC timestamps everywhere\n", encoding="utf-8")
    out.clear()
    assert cli_main(["ingest", str(inbox), "--dir", str(tmp_path), "--clear", "--json"], output_fn=out.append) == 0
    ing_res = json.loads("\n".join(out))
    assert ing_res["rules_added"] == 1
    assert ing_res["cleared"] is True
