"""Tests for first-class Threads CLI (`exomind threads`, `exomind thread close`) and v0.4.0 MCP tools."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from exomind.cli import main as cli_main
from exomind.continuity import close_thread, parse_threads, upsert_thread
from exomind.mcp_server import MCP_TOOLS, ExoMindMCPServer
from exomind.onboarding import ExoMindProfile, init_exomind_workspace


def _init_ws(tmp_path: Path):
    profile = ExoMindProfile(
        language="en",
        user_name="Alex",
        project_name="ThreadApp",
        rules=["Always write tests."],
    )
    return init_exomind_workspace(tmp_path, profile)


def test_parse_and_close_threads_lifecycle(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    d1 = datetime(2026, 4, 1, 10, 0, tzinfo=timezone.utc)
    d2 = datetime(2026, 4, 15, 10, 0, tzinfo=timezone.utc)

    upsert_thread(ws, "Billing Migration", "Moving to Stripe v4", owner="alex", next_step="Verify webhooks", now_dt=d1)
    upsert_thread(ws, "Auth Refresh", "Rotating JWT keys", owner="cem", now_dt=d2)

    parsed = parse_threads(ws.threads_path.read_text(encoding="utf-8"), now_dt=d2)
    assert len(parsed) == 2
    billing = next(t for t in parsed if t.title == "Billing Migration")
    assert billing.section == "open"
    assert billing.owner == "alex"
    assert billing.age_days == 14
    assert billing.next_step == "Verify webhooks"

    # Case-insensitive close with resolution note
    res = close_thread(ws, "billing migration", note="Shipped Stripe v4 to prod", now_dt=d2)
    assert res["action"] == "closed"
    assert res["title"] == "Billing Migration"
    assert res["owner"] == "alex"
    assert res["state"] == "Moving to Stripe v4"
    assert res["resolution"] == "Shipped Stripe v4 to prod"

    after = parse_threads(ws.threads_path.read_text(encoding="utf-8"), now_dt=d2)
    open_items = [t for t in after if t.section == "open"]
    closed_items = [t for t in after if t.section == "closed"]
    assert [t.title for t in open_items] == ["Auth Refresh"]
    assert [t.title for t in closed_items] == ["Billing Migration"]
    assert closed_items[0].resolution == "Shipped Stripe v4 to prod"

    # Idempotent re-close
    res_again = close_thread(ws, "Billing Migration", now_dt=d2)
    assert res_again["action"] == "already_closed"

    # Missing thread raises ValueError with closest suggestion
    with pytest.raises(ValueError, match="Auth Refresh"):
        close_thread(ws, "Auth Refres", now_dt=d2)


def test_threads_cli_commands(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    upsert_thread(ws, "API v2", "Designing endpoints", owner="alex")
    upsert_thread(ws, "Docs", "Drafting guide")

    # Default open threads JSON
    out_open: list[str] = []
    assert cli_main(["threads", "--dir", str(tmp_path), "--json"], output_fn=out_open.append) == 0
    data_open = json.loads("\n".join(out_open))
    assert data_open["filter"] == "open"
    assert data_open["count"] == 2

    # Close one via CLI
    out_close: list[str] = []
    rc = cli_main(
        ["thread", "close", "api v2", "--note", "Deployed v2", "--dir", str(tmp_path), "--json"],
        output_fn=out_close.append,
    )
    assert rc == 0
    close_data = json.loads("\n".join(out_close))
    assert close_data["action"] == "closed"
    assert close_data["resolution"] == "Deployed v2"

    # --closed filter
    out_closed: list[str] = []
    assert cli_main(["threads", "--closed", "--dir", str(tmp_path), "--json"], output_fn=out_closed.append) == 0
    assert json.loads("\n".join(out_closed))["count"] == 1

    # --all filter
    out_all: list[str] = []
    assert cli_main(["threads", "--all", "--dir", str(tmp_path), "--json"], output_fn=out_all.append) == 0
    assert json.loads("\n".join(out_all))["count"] == 2

    # Human output smoke
    out_human: list[str] = []
    assert cli_main(["threads", "--all", "--dir", str(tmp_path)], output_fn=out_human.append) == 0
    assert "API v2" in "\n".join(out_human)

    # Human output for already-closed thread and updating resolution note
    out_reclose: list[str] = []
    assert (
        cli_main(
            ["thread", "close", "API v2", "--note", "Updated note", "--dir", str(tmp_path)],
            output_fn=out_reclose.append,
        )
        == 0
    )
    assert "already closed" in "\n".join(out_reclose)

    # Empty closed threads message
    out_empty: list[str] = []
    assert cli_main(["thread", "close", "Docs", "--dir", str(tmp_path)], output_fn=out_empty.append) == 0
    assert "thread closed" in "\n".join(out_empty)
    out_none: list[str] = []
    assert cli_main(["threads", "--dir", str(tmp_path)], output_fn=out_none.append) == 0
    assert "No open threads found" in "\n".join(out_none)


def test_mcp_server_v04_ten_tools_and_ping(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    upsert_thread(ws, "Search", "Indexing FTS5")
    srv = ExoMindMCPServer(base_dir=tmp_path)

    # Verify exactly 13 tools exposed (v0.6.0 adds exomind_context & exomind_session_end; v0.7.0 exomind_retier)
    resp_list = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    assert resp_list is not None
    tools = resp_list["result"]["tools"]
    assert len(tools) == 13
    assert len(MCP_TOOLS) == 13
    tool_names = {t["name"] for t in tools}
    assert {
        "exomind_threads",
        "exomind_thread_close",
        "exomind_audit",
        "exomind_context",
        "exomind_session_end",
    } <= tool_names

    # Verify ping
    resp_ping = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}})
    assert resp_ping == {"jsonrpc": "2.0", "id": 2, "result": {}}

    # Call exomind_threads
    resp_th = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "exomind_threads", "arguments": {"filter": "open"}},
        }
    )
    assert resp_th is not None
    assert resp_th["result"]["isError"] is False
    th_payload = json.loads(resp_th["result"]["content"][0]["text"])
    assert th_payload["count"] == 1

    # Call exomind_thread_close
    resp_cl = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "exomind_thread_close", "arguments": {"title": "Search", "note": "Done"}},
        }
    )
    assert resp_cl is not None
    assert resp_cl["result"]["isError"] is False
    cl_payload = json.loads(resp_cl["result"]["content"][0]["text"])
    assert cl_payload["action"] == "closed"

    # Call exomind_audit
    resp_aud = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "exomind_audit", "arguments": {"no_git": True}},
        }
    )
    assert resp_aud is not None
    assert resp_aud["result"]["isError"] is False
    aud_payload = json.loads(resp_aud["result"]["content"][0]["text"])
    assert aud_payload["read_only"] is True
    assert aud_payload["status"] == "clean"
