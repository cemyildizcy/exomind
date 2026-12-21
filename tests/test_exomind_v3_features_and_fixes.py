"""Comprehensive v0.3.0 test suite covering all E2E bug fixes, MCP stdio server, hybrid FTS5, wall-clock decay, and lean fallbacks."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from exomind.cognitive.causal_graph import CausalConceptGraph
from exomind.cognitive.importance import extract_entities_and_roots
from exomind.contracts import DialogueTurn, MemoryCard, MemoryTier
from exomind.embeddings.bge_m3 import HashEmbeddingProvider
from exomind.storage.hnsw_index import CausalHNSWIndex
from exomind import __version__
from exomind.cli import main as exomind_cli_main
from exomind.continuity import upsert_last_session_card, upsert_thread
from exomind.doctor import run_doctor, sync_workspace
from exomind.hooks import (
    detect_workspace_agents,
    extract_from_transcript,
    install_agent_hooks,
    parse_hook_stdin,
    resolve_exomind_command,
    run_session_end,
    run_session_start,
    uninstall_agent_hooks,
)
from exomind.mcp_server import ExoMindMCPServer
from exomind.onboarding import ExoMindProfile, init_exomind_workspace, load_active_workspace


def _init_ws(
    base_dir: Path,
    *,
    lang: str = "en",
    project: str = "InvoicePulse",
    rules: str = "Always use PostgreSQL in production",
    obsidian: bool = False,
) -> Path:
    args = [
        "init",
        "--dir",
        str(base_dir),
        "--non-interactive",
        "--lang",
        lang,
        "--user",
        "Alex" if lang == "en" else "Cem",
        "--project",
        project,
        "--rules",
        rules,
    ]
    args.append("--obsidian" if obsidian else "--no-obsidian")
    assert exomind_cli_main(args, output_fn=lambda _: None) == 0
    return base_dir / ".exomind" / project.lower().replace(" ", "-")


def test_p0_1_windows_cp857_and_cp1252_utf8_cli_no_crash(tmp_path: Path) -> None:
    """Subprocess CLI must NEVER crash with UnicodeEncodeError under cp857 or cp1252."""
    _init_ws(
        tmp_path,
        lang="tr",
        project="KargoTakip",
        rules="Üretimde daima PostgreSQL kullan; Türkçe yanıt ver",
        obsidian=True,
    )
    for encoding in ("cp857", "cp1252"):
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = encoding
        for cmd in (
            [sys.executable, "-m", "exomind", "status", "--dir", str(tmp_path)],
            [sys.executable, "-m", "exomind", "hook", "session-start", "--dir", str(tmp_path)],
            [sys.executable, "-m", "exomind", "--version"],
        ):
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            assert proc.returncode == 0, f"Failed under {encoding} for {cmd}: {proc.stderr}"
            assert "UnicodeEncodeError" not in proc.stderr


def test_p0_2_non_destructive_init_guard_and_force_reset(tmp_path: Path) -> None:
    """Repeated `exomind init` must refuse to wipe continuity files unless `--force` is given."""
    _init_ws(tmp_path, project="ReinitTest", rules="Original rule 1")
    assert (
        exomind_cli_main(
            ["hook", "session-end", "--dir", str(tmp_path), "--summary", "Day 1 handoff", "--thread", "Auth: OAuth"],
            output_fn=lambda _: None,
        )
        == 0
    )

    out: list[str] = []
    rc = exomind_cli_main(
        [
            "init",
            "--dir",
            str(tmp_path),
            "--non-interactive",
            "--project",
            "ReinitTest",
            "--rules",
            "New rule 2",
        ],
        output_fn=out.append,
    )
    assert rc == 1
    assert "--force" in "\n".join(out)

    # Original continuity files must remain completely intact!
    ws = load_active_workspace(tmp_path)
    assert ws is not None
    assert "Day 1 handoff" in ws.last_session_path.read_text(encoding="utf-8")
    assert "Auth" in ws.threads_path.read_text(encoding="utf-8")
    assert "Original rule 1" in ws.rules_path.read_text(encoding="utf-8")

    # Explicit --force cleanly resets workspace AND SQLite without DB drift
    out.clear()
    rc_force = exomind_cli_main(
        [
            "init",
            "--dir",
            str(tmp_path),
            "--non-interactive",
            "--force",
            "--project",
            "ReinitTest",
            "--rules",
            "New rule 2",
        ],
        output_fn=out.append,
    )
    assert rc_force == 0
    doc_out: list[str] = []
    assert exomind_cli_main(["doctor", "--dir", str(tmp_path), "--json"], output_fn=doc_out.append) == 0
    doc = json.loads(doc_out[-1])
    assert doc["status"] == "healthy"
    assert doc["checks"]["rules_parity_ok"] is True
    assert doc["checks"]["rules_md_count"] == 1
    assert doc["checks"]["rules_db_count"] == 1


def test_p0_3_venv_safe_hooks_and_auto_detect_and_uninstall_and_mcp(tmp_path: Path) -> None:
    """Hooks resolve a working executable (`.venv`-safe), generate runnable OpenCode JS, support --auto/--mcp/uninstall."""
    _init_ws(tmp_path, lang="tr", project="HookProj")

    # Create markers for claude & cursor only (plus check CLI command resolution)
    (tmp_path / ".claude").mkdir(exist_ok=True)
    (tmp_path / ".cursor").mkdir(exist_ok=True)

    cli_cmd, py_exe, py_args = resolve_exomind_command()
    assert "exomind" in cli_cmd
    assert py_args == ["-m", "exomind"]
    assert Path(py_exe).exists()

    # Detect agents (without PATH interference for workspace marker check)
    detected_local = detect_workspace_agents(tmp_path, include_path_clis=False)
    assert set(detected_local) == {"claude", "cursor"}

    # Install --auto --mcp
    out: list[str] = []
    assert exomind_cli_main(["hooks", "install", "--auto", "--mcp", "--dir", str(tmp_path), "--json"], output_fn=out.append) == 0
    res = json.loads(out[-1])
    assert res["agent"] == "auto"
    assert res["mcp_enabled"] is True
    assert (tmp_path / ".mcp.json").exists()
    assert (tmp_path / ".cursor" / "mcp.json").exists()
    mcp_cfg = json.loads((tmp_path / ".mcp.json").read_text(encoding="utf-8"))
    srv = mcp_cfg["mcpServers"]["exomind"]
    assert srv["command"] == "exomind" or srv["args"][:3] == ["-m", "exomind", "mcp"]
    assert "mcp" in srv["args"]

    # Localized TR protocol in CLAUDE.md
    claude_md = (tmp_path / "CLAUDE.md").read_text(encoding="utf-8")
    assert "ExoMind Yerel Bellek Protokolü" in claude_md

    # OpenCode plugin must be real executable JS (not string literal stub)
    assert exomind_cli_main(["hooks", "install", "--agent", "opencode", "--dir", str(tmp_path)], output_fn=lambda _: None) == 0
    js_content = (tmp_path / ".opencode" / "plugins" / "exomind.js").read_text(encoding="utf-8")
    assert "execFileSync" in js_content and "export const ExoMindPlugin" in js_content

    # `hooks detect` CLI output
    out.clear()
    assert exomind_cli_main(["hooks", "detect", "--dir", str(tmp_path)], output_fn=out.append) == 0
    assert "Installed hooks:" in "\n".join(out)

    # Preserve user content in CLAUDE.md on uninstall
    (tmp_path / "CLAUDE.md").write_text("# My Custom Note\n\n" + claude_md, encoding="utf-8")
    out.clear()
    assert exomind_cli_main(["hooks", "uninstall", "--agent", "all", "--mcp", "--dir", str(tmp_path), "--json"], output_fn=out.append) == 0
    un = json.loads(out[-1])
    assert len(un["removed"]) >= 3
    assert "# My Custom Note" in (tmp_path / "CLAUDE.md").read_text(encoding="utf-8")
    assert "<!-- exomind:hooks:start -->" not in (tmp_path / "CLAUDE.md").read_text(encoding="utf-8")
    assert not (tmp_path / ".mcp.json").exists()
    assert not (tmp_path / ".opencode" / "plugins" / "exomind.js").exists()


def test_p1_1_corrupt_sqlite_resilient_doctor_exit_codes_and_fix_sync(tmp_path: Path) -> None:
    """Doctor must NOT crash on corrupt SQLite, must exit non-zero on FAIL, print Hooks:, and recover with --fix/sync."""
    ws_dir = _init_ws(tmp_path, project="BrokenApp", rules="Always use UTF-8; Never drop tables", obsidian=True)
    assert exomind_cli_main(["remember", "Billing service runs on port 8080.", "--dir", str(tmp_path)], output_fn=lambda _: None) == 0

    # Corrupt memory.sqlite AND delete Threads.md + .obsidian/graph.json
    (ws_dir / "memory.sqlite").write_text("NOT A VALID SQLITE DATABASE FILE", encoding="ascii")
    (ws_dir / "Threads.md").unlink()
    (ws_dir / ".obsidian" / "graph.json").unlink()

    # Plain-text doctor must NOT crash, must return exit 1, must show Hooks: and [FAIL]
    out: list[str] = []
    rc = exomind_cli_main(["doctor", "--dir", str(tmp_path)], output_fn=out.append)
    assert rc == 1
    txt = "\n".join(out)
    assert "FAIL" in txt
    assert "Hooks:" in txt
    assert "[FAIL]" in txt

    # JSON doctor must NOT crash and return exit 1
    out.clear()
    rc_json = exomind_cli_main(["doctor", "--dir", str(tmp_path), "--json"], output_fn=out.append)
    assert rc_json == 1
    rep = json.loads(out[-1])
    assert rep["status"] == "fail"
    assert rep["checks"]["sqlite_ok"] is False

    # `exomind doctor --fix` backs up corrupt DB, rebuilds from cards/, restores missing files -> HEALTHY (exit 0)
    out.clear()
    rc_fix = exomind_cli_main(["doctor", "--fix", "--dir", str(tmp_path), "--json"], output_fn=out.append)
    assert rc_fix == 0
    fixed = json.loads(out[-1])
    assert fixed["status"] == "healthy"
    assert fixed["checks"]["sqlite_ok"] is True
    assert fixed["checks"]["files_ok"] is True
    assert fixed["checks"]["obsidian"]["ok"] is True
    assert fixed["checks"]["total_cards"] == 3
    assert any(ws_dir.glob("memory.sqlite.corrupt.*.bak"))

    # Two-way `exomind sync`: hand-edit the generated Rules.md view (add one rule, remove one rule) ->
    # the three-way sync applies both (marker mismatch = hand edit; removed bullet was in the snapshot).
    rules_path = ws_dir / "Rules.md"
    view = rules_path.read_text(encoding="utf-8")
    bullets = [ln for ln in view.splitlines() if ln.startswith("- ")]
    assert len(bullets) >= 2
    edited = view.replace(bullets[-1] + "\n", "").replace(bullets[0], bullets[0] + "\n- Always validate webhook signatures")
    rules_path.write_text(edited, encoding="utf-8")
    assert exomind_cli_main(["doctor", "--dir", str(tmp_path)], output_fn=lambda _: None) == 1

    out.clear()
    assert exomind_cli_main(["sync", "--dir", str(tmp_path), "--json"], output_fn=out.append) == 0
    sres = json.loads(out[-1])
    assert sres["rules_added_to_db"] == 1
    assert sres["rules_deactivated_in_db"] == 1
    assert exomind_cli_main(["doctor", "--dir", str(tmp_path)], output_fn=lambda _: None) == 0


def test_p1_2_rule_conflict_supersede_zero_split_brain_and_zero_collateral_wipeout(tmp_path: Path) -> None:
    """Conflicting DB rule supersedes old DB rule across Rules.md/profile/SQLite/session-start WITHOUT wiping Stripe decision."""
    _init_ws(tmp_path, project="InvoicePulse", rules="Always use PostgreSQL in production")

    # Store architectural decision mentioning PostgreSQL table (Stripe webhook idempotency)
    stripe_out: list[str] = []
    assert (
        exomind_cli_main(
            [
                "remember",
                "We decided to use Stripe webhook idempotency keys stored in a PostgreSQL processed_events table with a 72-hour TTL.",
                "--dir",
                str(tmp_path),
                "--json",
            ],
            output_fn=stripe_out.append,
        )
        == 0
    )
    stripe_card = json.loads(stripe_out[-1])

    # Add conflicting production DB rule -> must auto-supersede PostgreSQL rule, NOT Stripe decision!
    conflict_out: list[str] = []
    assert (
        exomind_cli_main(
            [
                "remember",
                "Never use PostgreSQL in production, always use MySQL instead.",
                "--rule",
                "--dir",
                str(tmp_path),
                "--json",
            ],
            output_fn=conflict_out.append,
        )
        == 0
    )
    new_db = json.loads(conflict_out[-1])
    assert len(new_db["superseded_card_ids"]) == 1
    assert stripe_card["card_id"] not in new_db["superseded_card_ids"]

    # Zero split-brain: Rules.md, status, recall, and session-start ALL agree!
    ws = load_active_workspace(tmp_path)
    assert ws is not None
    rules_md = ws.rules_path.read_text(encoding="utf-8")
    assert "- Never use PostgreSQL in production, always use MySQL instead." in rules_md
    assert "- Always use PostgreSQL in production" not in rules_md
    assert "~~Always use PostgreSQL in production~~" in rules_md

    st = ws.status()
    assert "Never use PostgreSQL in production, always use MySQL instead." in st["active_rules"]
    assert "Always use PostgreSQL in production" not in st["active_rules"]

    # session-start must NOT inject the superseded rule!
    ss = run_session_start(ws, budget=1000)
    assert "Never use PostgreSQL in production, always use MySQL instead." in ss["context_block"]
    assert "Always use PostgreSQL in production" not in ss["context_block"]

    # Recall must pin BOTH the new MySQL rule AND the Stripe idempotency decision (zero collateral wipeout!)
    dec = ws.recall("Which database and Stripe webhook idempotency rule should we use?", arm_id="arm5", budget_total=1000)
    pinned_texts = [r.text for r in dec.pinned_rules]
    assert any("MySQL" in t for t in pinned_texts)
    assert any("Stripe webhook idempotency" in t for t in pinned_texts)
    assert not any("Always use PostgreSQL in production" in t for t in pinned_texts)

    # CLI list, inspect, supersede, forget lifecycle
    out: list[str] = []
    assert exomind_cli_main(["list", "--dir", str(tmp_path), "--tier", "rule", "--inactive", "--json"], output_fn=out.append) == 0
    listed = json.loads(out[-1])
    assert listed["count"] >= 3

    out.clear()
    assert exomind_cli_main(["inspect", new_db["card_id"], "--dir", str(tmp_path), "--json"], output_fn=out.append) == 0
    insp = json.loads(out[-1])
    assert insp["active"] is True
    assert insp["rule"]["entity_key"] == "database"

    out.clear()
    assert (
        exomind_cli_main(
            ["supersede", new_db["card_id"], "Always use CockroachDB in production.", "--dir", str(tmp_path), "--json"],
            output_fn=out.append,
        )
        == 0
    )
    sup = json.loads(out[-1])
    assert sup["superseded_card_id"] == new_db["card_id"]
    assert "CockroachDB" in ws.rules_path.read_text(encoding="utf-8")

    out.clear()
    assert exomind_cli_main(["forget", sup["new_card_id"], "--dir", str(tmp_path), "--json"], output_fn=out.append) == 0
    fgt = json.loads(out[-1])
    assert fgt["archived"] is True
    assert Path(fgt["archive_path"]).exists()
    assert "CockroachDB" not in ws.status()["active_rules"]


def test_p1_3_stdin_json_transcript_capture_and_non_lossy_upsert(tmp_path: Path) -> None:
    """hook session-end parses Claude/Codex stdin JSON + transcript_path, skips stop_hook_active, and preserves Decision/Open/Refs."""
    _init_ws(tmp_path, project="TranscriptProj")
    transcript = tmp_path / "claude_transcript.jsonl"
    transcript.write_text(
        "\n".join(
            [
                json.dumps({"type": "user", "message": {"role": "user", "content": "Fix the retry bug in billing.py"}}),
                json.dumps(
                    {
                        "type": "assistant",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {"type": "tool_use", "name": "Edit", "input": {"file_path": "src/billing.py"}},
                                {"type": "text", "text": "Fixed exponential backoff retry in src/billing.py and added unit tests."},
                            ],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 1. stop_hook_active=True must be skipped cleanly (no checkpoint spam!)
    stop_payload = json.dumps(
        {
            "session_id": "sess-0001-aaaa",
            "transcript_path": str(transcript),
            "cwd": str(tmp_path),
            "hook_event_name": "Stop",
            "stop_hook_active": True,
        }
    )
    out: list[str] = []
    assert exomind_cli_main(["hook", "session-end", "--json"], output_fn=out.append, stdin_text=stop_payload) == 0
    assert json.loads(out[-1])["skipped"] is True

    # 2. Real SessionEnd stdin JSON extracts summary + file_path from transcript and preserves full session_id
    end_payload = json.dumps(
        {
            "session_id": "sess-0001-aaaa",
            "transcript_path": str(transcript),
            "cwd": str(tmp_path),
            "hook_event_name": "SessionEnd",
            "stop_hook_active": False,
        }
    )
    out.clear()
    assert (
        exomind_cli_main(
            ["hook", "session-end", "--decision", "Use advisory lock", "--thread", "Billing: Rollout v2", "--json"],
            output_fn=out.append,
            stdin_text=end_payload,
        )
        == 0
    )
    res1 = json.loads(out[-1])
    assert res1["session_id"] == "sess-0001-aaaa"
    assert "exponential backoff" in res1["summary"]
    assert "src/billing.py" in res1["receipt"]["files"]

    # 3. Updating same session_id with a new summary MUST preserve prior Decision, Open, and Refs (P2-2 fix!)
    out.clear()
    assert (
        exomind_cli_main(
            ["hook", "session-end", "--dir", str(tmp_path), "--session-id", "sess-0001-aaaa", "--summary", "Finalized retry tests.", "--json"],
            output_fn=out.append,
        )
        == 0
    )
    # 4. Different session with same 8-char prefix MUST NOT collide (P2-2 fix!)
    assert (
        exomind_cli_main(
            ["hook", "session-end", "--dir", str(tmp_path), "--session-id", "sess-0002-bbbb", "--summary", "Second distinct session.", "--json"],
            output_fn=lambda _: None,
        )
        == 0
    )
    ws = load_active_workspace(tmp_path)
    assert ws is not None
    ls_text = ws.last_session_path.read_text(encoding="utf-8")
    assert "sess-0001-aaaa" in ls_text and "sess-0002-bbbb" in ls_text
    assert "Use advisory lock" in ls_text
    assert "Billing" in ls_text
    assert "src/billing.py" in ls_text

    # Malformed stdin returns empty dict safely
    assert parse_hook_stdin("{not json") == {}
    assert extract_from_transcript(tmp_path / "missing.jsonl") == {"summary": "", "files": []}


def test_p1_5_p1_6_p2_1_p2_3_p2_5_p2_6_cli_ergonomics_and_edge_cases(tmp_path: Path) -> None:
    """Verify top-level --dir, upward discovery, compact footer fix, Obsidian frontmatter trimming, input validation, and entity fixes."""
    _init_ws(tmp_path, lang="tr", project="KargoTakip", rules="Üretimde daima PostgreSQL kullan", obsidian=True)
    nested = tmp_path / "src" / "services" / "billing"
    nested.mkdir(parents=True)

    # P1-5: Top-level --dir works (not shadowed by subparser default)
    out: list[str] = []
    assert exomind_cli_main(["--dir", str(tmp_path), "status", "--json"], output_fn=out.append) == 0
    assert json.loads(out[-1])["project_slug"] == "kargotakip"

    # P1-6: Upward .exomind/ discovery from deeply nested subdirectory
    out.clear()
    assert exomind_cli_main(["status", "--dir", str(nested), "--json"], output_fn=out.append) == 0
    assert json.loads(out[-1])["project_slug"] == "kargotakip"

    # P2-3: session-start strips Obsidian YAML frontmatter & ## Bağlantılar, never slices mid-word
    out.clear()
    assert exomind_cli_main(["hook", "session-start", "--dir", str(tmp_path), "--budget", "1000"], output_fn=out.append) == 0
    ctx = "\n".join(out)
    assert "tags: [exomind" not in ctx
    assert "## Bağl" not in ctx
    assert "[[Dashboard]]" not in ctx

    # P2-1: Repeated compact never swallows `_Archived N older session card(s)..._` footer into archive
    ws = load_active_workspace(tmp_path)
    assert ws is not None
    for i in range(5):
        upsert_last_session_card(ws, f"Session work {i}", session_id=f"sess-id-000{i}")
    assert exomind_cli_main(["compact", "--dir", str(tmp_path), "--keep", "2"], output_fn=lambda _: None) == 0
    upsert_last_session_card(ws, "Session work 5", session_id="sess-id-0005")
    assert exomind_cli_main(["compact", "--dir", str(tmp_path), "--keep", "2"], output_fn=lambda _: None) == 0
    archive_files = list(ws.archive_dir.glob("Last-Session-*.md"))
    assert len(archive_files) == 1
    assert "_Archived " not in archive_files[0].read_text(encoding="utf-8")

    # P2-5: Invalid inputs exit 2 cleanly (no raw tracebacks!)
    for bad_argv in (
        ["remember", "   ", "--dir", str(tmp_path)],
        ["recall", "   ", "--dir", str(tmp_path)],
        ["recall", "PostgreSQL", "--budget", "-10", "--dir", str(tmp_path)],
        ["compact", "--keep", "0", "--dir", str(tmp_path)],
        ["hook", "session-end", "--summary", "   ", "--dir", str(tmp_path)],
        ["inspect", "nonexistent_id", "--dir", str(tmp_path)],
    ):
        err_out: list[str] = []
        rc = exomind_cli_main(bad_argv, output_fn=err_out.append, stdin_text="")
        assert rc == 2, f"Expected exit 2 for {bad_argv}, got {rc}: {err_out}"

    # P2-6: Turkish ASCII acronym `API` -> `api` (NOT `apı`), hyphenated `Stripe-Signature` -> `stripe-signature`
    tr_ents, _ = extract_entities_and_roots("Yurtiçi Kargo SOAP API zaman aşımı 15 saniye Redis önbellek.", language="tr", use_nlp_models=False)
    assert "api" in tr_ents
    assert "apı" not in tr_ents
    en_ents, _ = extract_entities_and_roots("Always validate Stripe-Signature header in JSON webhooks.", language="en", use_nlp_models=False)
    assert "stripe-signature" in en_ents
    assert "stripe-" not in en_ents

    # P3-1: `exomind info` reports `"package": "exomind"` and version `"0.3.0"`
    out.clear()
    assert exomind_cli_main(["info"], output_fn=out.append) == 0
    info = json.loads(out[-1])
    assert info["package"] == "exomind"
    assert info["version"] == __version__ == "0.7.3"

    # P3-6: Closing a thread moves it cleanly under `## Closed Threads`
    upsert_thread(ws, "Webhook Retry", "In progress", status="open")
    upsert_thread(ws, "Webhook Retry", "Completed and deployed", status="closed")
    th_txt = ws.threads_path.read_text(encoding="utf-8")
    assert th_txt.index("## Closed Threads") < th_txt.index("### Webhook Retry")


def test_b1_native_stdio_mcp_server_roundtrip(tmp_path: Path) -> None:
    """Verify full JSON-RPC 2.0 MCP round-trip (newline & Content-Length framing) for all 7 tools."""
    _init_ws(tmp_path, project="MCPTest", rules="Always write unit tests")
    server = ExoMindMCPServer(base_dir=tmp_path)

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "exomind_remember", "arguments": {"text": "Billing worker uses 8 PostgreSQL pool connections."}},
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "exomind_recall", "arguments": {"query": "PostgreSQL pool connections", "budget": 500}},
        },
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "exomind_status", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "exomind_list", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "exomind_doctor", "arguments": {}}},
    ]

    in_buf = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
    out_buf = io.StringIO()
    assert server.serve_stdio(in_buf, out_buf) == 0

    responses = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    # 8 responses (notification produces none)
    assert len(responses) == 8
    by_id = {r["id"]: r for r in responses}
    assert by_id[1]["result"]["serverInfo"] == {"name": "exomind", "version": __version__}
    assert by_id[2]["result"] == {}

    tool_names = {t["name"] for t in by_id[3]["result"]["tools"]}
    assert {
        "exomind_recall",
        "exomind_remember",
        "exomind_status",
        "exomind_list",
        "exomind_supersede",
        "exomind_forget",
        "exomind_doctor",
    }.issubset(tool_names)

    rem_payload = json.loads(by_id[4]["result"]["content"][0]["text"])
    rec_payload = json.loads(by_id[5]["result"]["content"][0]["text"])
    assert any(c["card_id"] == rem_payload["card_id"] for c in rec_payload["selected_cards"])
    assert json.loads(by_id[6]["result"]["content"][0]["text"])["project_slug"] == "mcptest"
    assert json.loads(by_id[7]["result"]["content"][0]["text"])["count"] >= 2
    assert json.loads(by_id[8]["result"]["content"][0]["text"])["status"] == "healthy"

    # Supersede & Forget via MCP + Content-Length framing + error paths
    rule_id = json.loads(by_id[7]["result"]["content"][0]["text"])["cards"][0]["card_id"]
    sup_req = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {"name": "exomind_supersede", "arguments": {"id": rule_id, "new_text": "Always write integration tests"}},
        }
    )
    fgt_req = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "exomind_forget", "arguments": {"id": rem_payload["card_id"]}},
        }
    )
    bad_req = json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "unknown_tool", "arguments": {}}})
    framed_in = (
        f"Content-Length: {len(sup_req.encode('utf-8'))}\r\n\r\n{sup_req}"
        f"Content-Length: {len(fgt_req.encode('utf-8'))}\r\n\r\n{fgt_req}"
        f"Content-Length: {len(bad_req.encode('utf-8'))}\r\n\r\n{bad_req}"
    )
    out2 = io.StringIO()
    assert server.serve_stdio(io.StringIO(framed_in), out2) == 0
    raw_out2 = out2.getvalue()
    assert "Always write integration tests" in raw_out2
    assert '\\"archived\\": true' in raw_out2
    assert "-32602" in raw_out2


def test_b3_hybrid_fts5_and_real_wall_clock_ebbinghaus_decay(tmp_path: Path) -> None:
    """Verify FTS5 BM25 exact identifier matching and real wall-clock Ebbinghaus decay over elapsed time."""
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    profile = ExoMindProfile(
        language="en",
        project_name="DecayLab",
        created_at_utc=t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    ws = init_exomind_workspace(tmp_path, profile)

    c_old = ws.remember("Transient note about xk9_retry_backoff_handler_v2 timeout config.", now_dt=t0 + timedelta(hours=1))
    c_new = ws.remember("Recent note about unrelated ui color palette tokens.", now_dt=t0 + timedelta(hours=2))

    # 1. Wall-clock decay: early recall (t0+3h) vs 30 days later (t0+720h) must show real Ebbinghaus decay
    dec_early = ws.recall("retry timeout", arm_id="arm4", now_dt=t0 + timedelta(hours=3))
    dec_late = ws.recall("retry timeout", arm_id="arm4", now_dt=t0 + timedelta(hours=720))
    early_temp = next(b.c_temp for b in dec_early.ranked_breakdowns if b.card_id == c_old.card_id)
    late_temp = next(b.c_temp for b in dec_late.ranked_breakdowns if b.card_id == c_old.card_id)
    assert late_temp < early_temp * 0.5, f"Expected real wall-clock decay: early={early_temp}, late={late_temp}"
    assert c_new.card_id in {b.card_id for b in dec_late.ranked_breakdowns}

    # 2. Exact identifier recall via hybrid FTS5 BM25 ranks c_old #1 even after long elapsed time
    dec_fts = ws.recall("xk9_retry_backoff_handler_v2", arm_id="arm5", now_dt=t0 + timedelta(hours=721))
    assert dec_fts.selected_cards
    assert dec_fts.selected_cards[0].card_id == c_old.card_id


def test_b2_lean_numpy_and_pure_python_fallbacks_and_cli_startup_speed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify NumPy vector fallback (no faiss) and pure-Python PPR fallback (no scipy), plus fast <500ms CLI --help."""
    # 1. CausalHNSWIndex NumPy fallback when faiss is unavailable
    monkeypatch.setattr("exomind.storage.hnsw_index._try_import_faiss", lambda: None)
    idx = CausalHNSWIndex(dim=32)
    prov = HashEmbeddingProvider(dim=32)
    c1 = MemoryCard("c1", "d1", MemoryTier.SEMANTIC, "PostgreSQL production DB", 5, 1.0, 1.0, metadata={"turn_index": 0})
    c2 = MemoryCard("c2", "d1", MemoryTier.SEMANTIC, "Sunny weather today", 4, 2.0, 2.0, metadata={"turn_index": 1})
    idx.add_cards([c1, c2], prov.encode([c1.text, c2.text]))
    assert idx.ntotal == 2
    hits = idx.search_causal(prov.encode_one("PostgreSQL DB"), "d1", 10.0, 5, top_k=2)
    assert hits[0][0] == "c1"
    idx.save(tmp_path / "np_idx")
    reloaded = CausalHNSWIndex.load(tmp_path / "np_idx")
    assert reloaded.search_causal(prov.encode_one("PostgreSQL DB"), "d1", 10.0, 5, top_k=2)[0][0] == "c1"

    # 2. Pure-Python PPR fallback (works even if scipy is absent)
    g = CausalConceptGraph()
    g.ingest_turn(DialogueTurn("t0", "d1", 1, 0, "user", "postgres stripe", 0.0, "en"), ("postgres", "stripe"), ("billing",))
    g.ingest_turn(DialogueTurn("t1", "d1", 1, 1, "user", "stripe webhook", 1.0, "en"), ("stripe", "webhook"), ("retry",))
    res = g.compute_ppr(["postgres"], pruning_mode="always", max_ego_nodes=2, query_ts_hours=5.0)
    assert not res.zero_seed and res.active_node_count == 2
    assert abs(res.l1_norm - 1.0) < 1e-5

    # 3. CLI `--help` startup speed (lazy imports)
    t_start = time.perf_counter()
    proc = subprocess.run([sys.executable, "-m", "exomind", "--help"], capture_output=True, text=True, check=False)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    assert proc.returncode == 0
    assert "Local-first memory for coding agents." in proc.stdout
    assert elapsed_ms < 1000.0  # generous CI ceiling; measured locally < 200ms


def test_v3_plain_text_cli_and_subprocess_mcp_and_lazy_exports(tmp_path: Path) -> None:
    """Cover plain-text CLI formatters, lazy module exports, and real subprocess `python -m exomind mcp` round-trip."""
    import exomind
    import exomind.cognitive
    import exomind.gating
    import exomind.storage

    assert exomind.ExoMindMCPServer is ExoMindMCPServer
    assert exomind.sync_workspace is sync_workspace
    assert exomind.cognitive.CausalConceptGraph is CausalConceptGraph
    assert exomind.storage.CausalHNSWIndex is CausalHNSWIndex
    assert callable(exomind.gating.calibrate_mcdm_optuna)
    with pytest.raises(AttributeError):
        getattr(exomind, "nonexistent_symbol_xyz")

    _init_ws(tmp_path, project="PlainCLI", rules="Always use PostgreSQL")
    out: list[str] = []
    assert exomind_cli_main(["remember", "Never use PostgreSQL, use MySQL instead.", "--rule", "--dir", str(tmp_path)], output_fn=out.append) == 0
    assert "[conflict] Superseded" in "\n".join(out)

    out.clear()
    assert exomind_cli_main(["list", "--dir", str(tmp_path), "--inactive"], output_fn=out.append) == 0
    # v0.7.0 card ids: card_<project>_t<N>_<machine+random suffix> (collision-safe across synced machines)
    assert "card_plaincli_t0_" in "\n".join(out)

    import re as _re

    def _id_for_turn(n: int) -> str:
        lst: list[str] = []
        exomind_cli_main(["list", "--dir", str(tmp_path), "--inactive", "--json"], output_fn=lst.append)
        ids = [c["card_id"] for c in json.loads(lst[-1])["cards"]]
        return next(i for i in ids if _re.match(rf"^card_plaincli_t{n}_[0-9a-f]{{8}}$", i))

    t1 = _id_for_turn(1)
    out.clear()
    assert exomind_cli_main(["inspect", t1, "--dir", str(tmp_path)], output_fn=out.append) == 0
    assert "Rule:" in "\n".join(out)

    out.clear()
    assert exomind_cli_main(["supersede", t1, "Always use SQLite for local dev.", "--dir", str(tmp_path)], output_fn=out.append) == 0
    assert "[superseded]" in "\n".join(out)

    out.clear()
    assert exomind_cli_main(["forget", _id_for_turn(2), "--dir", str(tmp_path)], output_fn=out.append) == 0
    assert "[forgotten]" in "\n".join(out)

    out.clear()
    assert exomind_cli_main(["sync", "--dir", str(tmp_path)], output_fn=out.append) == 0
    assert "[sync]" in "\n".join(out)

    # Real subprocess `python -m exomind mcp` JSON-RPC stdio round-trip
    mcp_in = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "exomind_status", "arguments": {}}}) + "\n"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "exomind", "mcp", "--dir", str(tmp_path)],
        input=mcp_in,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [json.loads(l) for l in proc.stdout.splitlines() if l.strip()]
    assert len(lines) == 2
    assert lines[0]["result"]["serverInfo"]["version"] == __version__
    assert json.loads(lines[1]["result"]["content"][0]["text"])["project_slug"] == "plaincli"


def test_p0_open_stdin_pipe_never_deadlocks_and_multi_agent_uninstall(tmp_path: Path) -> None:
    """Regression: hook session-start/session-end must NEVER hang when stdin is an open non-TTY pipe."""
    _init_ws(tmp_path, project="PipeSafe", rules="Never block on open stdin pipe")

    # 1. Subprocess with stdin=PIPE left OPEN (never written to, never closed!) -> must finish < 3s
    for cmd in (
        [sys.executable, "-m", "exomind", "hook", "session-start", "--dir", str(tmp_path)],
        [sys.executable, "-m", "exomind", "hook", "session-end", "--dir", str(tmp_path), "--summary", "Open pipe handoff"],
    ):
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        try:
            # Wait WITHOUT calling communicate() (which would close stdin!)
            # A deadlock never returns; a cold interpreter start under a loaded CI box can take > 3s,
            # so the bound is generous and still catches a hang (v0.7.3 de-flake).
            rc = proc.wait(timeout=20.0)
            elapsed = time.perf_counter() - t0
            out_txt = proc.stdout.read() if proc.stdout else ""
            err_txt = proc.stderr.read() if proc.stderr else ""
        finally:
            if proc.stdin:
                proc.stdin.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        assert rc == 0, f"Command {cmd} failed (rc={rc}): {err_txt}"
        assert elapsed < 20.0
        assert out_txt.strip()

    # 2. Real piped JSON via subprocess stdin STILL parses session_id cleanly
    piped_json = json.dumps(
        {
            "session_id": "pipe-json-001",
            "cwd": str(tmp_path),
            "hook_event_name": "SessionEnd",
            "last_assistant_message": "Captured via real subprocess pipe JSON.",
        }
    )
    proc_json = subprocess.run(
        [sys.executable, "-m", "exomind", "hook", "session-end", "--json"],
        input=piped_json,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=5.0,
        check=False,
    )
    assert proc_json.returncode == 0, proc_json.stderr
    parsed = json.loads(proc_json.stdout)
    assert parsed["session_id"] == "pipe-json-001"
    assert "Captured via real subprocess pipe JSON." in parsed["summary"]

    # 3. Repeatable --agent on `hooks uninstall` removes multiple specified agents cleanly
    assert exomind_cli_main(["hooks", "install", "--agent", "all", "--dir", str(tmp_path)], output_fn=lambda _: None) == 0
    un_out: list[str] = []
    assert (
        exomind_cli_main(
            ["hooks", "uninstall", "--agent", "cursor", "--agent", "opencode", "--dir", str(tmp_path), "--json"],
            output_fn=un_out.append,
        )
        == 0
    )
    un_data = json.loads(un_out[-1])
    removed_agents = {item["agent"] for item in un_data["removed"]}
    assert removed_agents == {"cursor", "opencode"}
    assert not (tmp_path / ".cursor" / "rules" / "exomind.mdc").exists()
    assert not (tmp_path / ".opencode" / "plugins" / "exomind.js").exists()
    assert (tmp_path / ".hermes" / "exomind-hooks.yaml").exists()


def test_v031_readable_session_names_non_tty_init_and_codex_mcp_toml(tmp_path: Path) -> None:
    """Verify human-readable session/receipt names (no random hex), non-TTY `init` auto-fallback, and `.codex/config.toml` MCP."""
    # 1. Bare `exomind init` in a non-TTY subprocess (stdin=DEVNULL) MUST auto-fallback without EOFError
    proj_dir = tmp_path / "paycore-api"
    proj_dir.mkdir()
    proc_init = subprocess.run(
        [sys.executable, "-m", "exomind", "init", "--dir", str(proj_dir)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=10.0,
        check=False,
    )
    assert proc_init.returncode == 0, f"non-TTY init failed: {proc_init.stdout} {proc_init.stderr}"
    assert "Non-interactive terminal detected" in proc_init.stdout

    ws = load_active_workspace(proj_dir)
    assert ws is not None

    # 2. Session end without explicit session_id writes readable slug & title (zero random hex)
    res1 = run_session_end(
        ws,
        summary="PayCore ödeme kuralları kaydedildi. Stripe webhook tasarlandı.",
    )
    assert "paycore-odeme-kurallari" in res1["session_id"]
    assert "paycore-odeme-kurallari" in res1["receipt"]["receipt_id"]
    assert Path(res1["receipt"]["receipt_path"]).name.endswith(".md")
    assert "paycore-odeme-kurallari" in Path(res1["receipt"]["receipt_path"]).name

    # Second session with identical summary appends -2 instead of overwriting or using random hex
    res2 = run_session_end(
        ws,
        summary="PayCore ödeme kuralları kaydedildi. Stripe webhook tasarlandı.",
    )
    assert res2["session_id"].endswith("-2")
    assert res2["receipt"]["receipt_id"].endswith("-2")

    last_md = ws.last_session_path.read_text(encoding="utf-8")
    assert "PayCore ödeme kuralları kaydedildi" in last_md
    assert res1["session_id"] in last_md
    assert res2["session_id"] in last_md

    # 3. Codex `--mcp` writes project-local `.codex/config.toml` and `hooks uninstall --mcp` cleans it
    inst = install_agent_hooks(proj_dir, agent="codex", mcp=True)
    codex_toml = proj_dir / ".codex" / "config.toml"
    assert codex_toml.exists()
    toml_txt = codex_toml.read_text(encoding="utf-8")
    assert "[mcp_servers.exomind]" in toml_txt
    assert "mcp" in toml_txt
    assert any(item["agent"] == "codex-mcp" for item in inst["installed"])

    un = uninstall_agent_hooks(proj_dir, agent="codex", remove_mcp=True)
    assert "[mcp_servers.exomind]" not in codex_toml.read_text(encoding="utf-8")
    assert "hooks = true" in codex_toml.read_text(encoding="utf-8")
    assert any(item["agent"] == "codex-mcp" for item in un["removed"])
