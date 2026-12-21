"""Comprehensive tests for ExoMind beyin-v3 lifecycle hook parity across all 6 supported agents."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from exomind.cli import main as exomind_cli_main
from exomind.hooks import (
    install_agent_hooks,
    read_session_state,
    read_session_touched,
    run_post_tool,
    run_pre_compact,
    run_session_end,
    run_session_start,
    run_stop,
    run_user_prompt,
    session_state_dir,
    session_state_path,
    truncate_utf8_bytes,
)
from exomind.onboarding import load_active_workspace


def _init_ws(
    tmp_path: Path,
    *,
    project: str = "ParityTest",
    lang: str = "en",
    rules: str = "Always keep tests deterministic",
) -> Path:
    rc = exomind_cli_main(
        [
            "init",
            "--dir",
            str(tmp_path),
            "--non-interactive",
            "--lang",
            lang,
            "--user",
            "Cem",
            "--project",
            project,
            "--rules",
            rules,
            "--no-obsidian",
        ],
        output_fn=lambda _: None,
    )
    assert rc == 0
    ws = load_active_workspace(tmp_path)
    assert ws is not None
    return ws.workspace_dir


# ---------------------------------------------------------------------------
# 1. Harness JSON Envelopes, Codex 10KB UTF-8 Cap & Fail-Open
# ---------------------------------------------------------------------------


def test_harness_envelopes_codex_10kb_truncation_and_fail_open(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    _init_ws(ws_root, rules="Always use PostgreSQL; Never skip migrations")
    ws = load_active_workspace(ws_root)
    assert ws is not None
    ws.remember("Stripe webhook idempotency uses processed_events table in PostgreSQL.")

    # claude / codex / opencode / hermes -> hookSpecificOutput envelope
    for harness in ("claude", "codex", "opencode", "hermes"):
        out_ss: list[str] = []
        rc = exomind_cli_main(
            ["hook", "session-start", "--harness", harness, "--dir", str(ws_root)],
            output_fn=out_ss.append,
            stdin_text=json.dumps({"session_id": f"s-{harness}"}),
        )
        assert rc == 0
        env = json.loads(out_ss[-1])
        assert env["hookSpecificOutput"]["hookEventName"] == "SessionStart"
        assert "Always use PostgreSQL" in env["hookSpecificOutput"]["additionalContext"]

        out_pc: list[str] = []
        rc_pc = exomind_cli_main(
            ["hook", "pre-compact", "--harness", harness, "--dir", str(ws_root)],
            output_fn=out_pc.append,
            stdin_text=json.dumps({"session_id": f"s-{harness}"}),
        )
        assert rc_pc == 0
        env_pc = json.loads(out_pc[-1])
        if harness in ("claude", "codex"):
            # v0.7.3 (E2E E1): Claude Code rejects hookSpecificOutput for PreCompact; SessionStart(source=compact)
            # re-injects the context after compaction instead.
            assert env_pc == {}
        else:
            assert env_pc["hookSpecificOutput"]["hookEventName"] == "PreCompact"

        out_up: list[str] = []
        rc_up = exomind_cli_main(
            ["hook", "user-prompt", "--harness", harness, "--dir", str(ws_root)],
            output_fn=out_up.append,
            stdin_text=json.dumps({"session_id": f"s-{harness}", "prompt": "ok"}),
        )
        assert rc_up == 0
        assert json.loads(out_up[-1]) == {}

        out_pt: list[str] = []
        assert (
            exomind_cli_main(
                ["hook", "post-tool", "--harness", harness, "--dir", str(ws_root)],
                output_fn=out_pt.append,
                stdin_text=json.dumps({"session_id": f"s-{harness}", "tool_input": {"file_path": "src/x.py"}}),
            )
            == 0
        )
        assert json.loads(out_pt[-1]) == {}

        out_se: list[str] = []
        assert (
            exomind_cli_main(
                ["hook", "session-end", "--harness", harness, "--dir", str(ws_root), "--summary", "done"],
                output_fn=out_se.append,
                stdin_text=json.dumps({"session_id": f"s-{harness}"}),
            )
            == 0
        )
        assert json.loads(out_se[-1]) == {}

    # Codex 10,000-byte UTF-8 cap with multi-byte Turkish characters
    huge_tr = ("ŞĞÜÖÇİ Türkçe bellek testi — çok baytlı karakterler! " * 350).strip()
    assert len(huge_tr.encode("utf-8")) > 10_000
    clipped = truncate_utf8_bytes(huge_tr, 10_000)
    assert len(clipped.encode("utf-8")) <= 10_000
    assert clipped.endswith("\n...[truncated]")

    with patch("exomind.hooks.run_session_start", return_value={"context_block": huge_tr}):
        out_codex_big: list[str] = []
        rc_big = exomind_cli_main(
            ["hook", "session-start", "--harness", "codex", "--dir", str(ws_root)],
            output_fn=out_codex_big.append,
            stdin_text=json.dumps({"session_id": "codex-big"}),
        )
        assert rc_big == 0
        ctx = json.loads(out_codex_big[-1])["hookSpecificOutput"]["additionalContext"]
        assert len(ctx.encode("utf-8")) <= 10_000
        assert ctx.endswith("\n...[truncated]")

    # Default CLI output stays plain-text (non-JSON) for backwards compatibility
    out_def: list[str] = []
    assert exomind_cli_main(["hook", "session-start", "--dir", str(ws_root)], output_fn=out_def.append) == 0
    assert "ExoMind Session-Start" in out_def[-1]
    assert not out_def[-1].strip().startswith("{")

    # Corrupt workspace fails open (exit 0, valid JSON) across ALL harnesses
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    _init_ws(corrupt_dir)
    (corrupt_dir / ".exomind" / "active.json").write_text("{broken json", encoding="utf-8")
    for harness in ("claude", "codex", "opencode", "hermes", "antigravity"):
        for action in ("session-start", "user-prompt", "post-tool", "pre-compact", "stop", "session-end"):
            out_err: list[str] = []
            rc_err = exomind_cli_main(
                ["hook", action, "--harness", harness, "--dir", str(corrupt_dir)],
                output_fn=out_err.append,
                stdin_text=json.dumps({"session_id": "err-1"}),
            )
            assert rc_err == 0
            expected = {"decision": "stop"} if (harness == "antigravity" and action == "stop") else {}
            assert json.loads(out_err[-1]) == expected


# ---------------------------------------------------------------------------
# 2. Stop Receipt Gate + Loop & Safety Guards
# ---------------------------------------------------------------------------


def test_stop_receipt_gate_one_shot_and_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXOMIND_NO_RECEIPT_REMINDER", raising=False)
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    _init_ws(ws_root)
    ws = load_active_workspace(ws_root)
    assert ws is not None

    # Dirty session for claude & codex & antigravity
    for harness, sid, block_decision, allow_obj in (
        ("claude", "sid-claude", "block", {}),
        ("codex", "sid-codex", "block", {}),
        ("antigravity", "sid-ag", "continue", {"decision": "stop"}),
    ):
        # Edit a file
        assert (
            exomind_cli_main(
                ["hook", "post-tool", "--harness", harness, "--dir", str(ws_root)],
                output_fn=lambda _: None,
                stdin_text=json.dumps(
                    {
                        "session_id": sid,
                        "tool_input": {"file_path": str(ws_root / "src" / f"{harness}.py")},
                    }
                ),
            )
            == 0
        )

        # First stop -> blocks once
        out1: list[str] = []
        assert (
            exomind_cli_main(
                ["hook", "stop", "--harness", harness, "--dir", str(ws_root)],
                output_fn=out1.append,
                stdin_text=json.dumps({"session_id": sid}),
            )
            == 0
        )
        res1 = json.loads(out1[-1])
        assert res1["decision"] == block_decision
        assert f"src/{harness}.py" in res1["reason"]
        assert "exomind hook session-end" in res1["reason"]

        # Second stop -> one-shot lock prevents infinite loop!
        out2: list[str] = []
        assert (
            exomind_cli_main(
                ["hook", "stop", "--harness", harness, "--dir", str(ws_root)],
                output_fn=out2.append,
                stdin_text=json.dumps({"session_id": sid}),
            )
            == 0
        )
        assert json.loads(out2[-1]) == allow_obj

        # After session-end -> does NOT block even if a new file was edited before session-end
        time.sleep(0.01)
        run_post_tool(ws, stdin_payload={"session_id": sid, "tool_input": {"file_path": "src/more.py"}})
        assert (
            exomind_cli_main(
                ["hook", "session-end", "--harness", harness, "--dir", str(ws_root), "--summary", "Done"],
                output_fn=lambda _: None,
                stdin_text=json.dumps({"session_id": sid}),
            )
            == 0
        )
        out3: list[str] = []
        assert (
            exomind_cli_main(
                ["hook", "stop", "--harness", harness, "--dir", str(ws_root)],
                output_fn=out3.append,
                stdin_text=json.dumps({"session_id": sid}),
            )
            == 0
        )
        assert json.loads(out3[-1]) == allow_obj

    # Manual CLI session-end (without --session-id) clears active dirty sessions too
    run_post_tool(ws, stdin_payload={"session_id": "sid-manual", "tool_input": {"file_path": "src/m.py"}})
    assert read_session_state(ws, "sid-manual")["dirty_since"] is not None
    run_session_end(ws, summary="Manual closeout without session_id")
    assert read_session_state(ws, "sid-manual")["dirty_since"] is None
    assert run_stop(ws, stdin_payload={"session_id": "sid-manual"}, harness="claude")["decision"] == "allow"

    # Guard 1: EXOMIND_NO_RECEIPT_REMINDER=1
    run_post_tool(ws, stdin_payload={"session_id": "sid-env", "tool_input": {"file_path": "src/e.py"}})
    monkeypatch.setenv("EXOMIND_NO_RECEIPT_REMINDER", "1")
    assert run_stop(ws, stdin_payload={"session_id": "sid-env"}, harness="claude")["decision"] == "allow"
    monkeypatch.delenv("EXOMIND_NO_RECEIPT_REMINDER", raising=False)

    # Guard 2: [kaydetme] opt-out
    run_post_tool(ws, stdin_payload={"session_id": "sid-opt", "tool_input": {"file_path": "src/o.py"}})
    up_opt = run_user_prompt(ws, stdin_payload={"session_id": "sid-opt", "prompt": "Bu kısmı [kaydetme] lütfen"})
    assert up_opt["optout"] is True
    assert read_session_state(ws, "sid-opt")["optout"] is True
    assert read_session_state(ws, "sid-opt")["dirty_since"] is None
    assert run_stop(ws, stdin_payload={"session_id": "sid-opt"}, harness="claude")["decision"] == "allow"

    # Guard 3: stop_hook_active=True
    assert (
        run_stop(ws, stdin_payload={"session_id": "sid-env", "stop_hook_active": True}, harness="claude")[
            "decision"
        ]
        == "allow"
    )

    # Guard 4: Antigravity-specific guards
    run_post_tool(ws, stdin_payload={"conversationId": "ag-guard", "tool_input": {"file_path": "src/ag.py"}})
    for guard_payload in (
        {"conversationId": "ag-guard", "fullyIdle": False},
        {"conversationId": "ag-guard", "error": "rate_limit"},
        {"conversationId": "ag-guard", "terminationReason": "MAX_TOKENS"},
        {"conversationId": "ag-guard", "continuationActive": True},
        {"conversationId": "ag-guard", "executionNum": 1},
    ):
        assert run_stop(ws, stdin_payload=guard_payload, harness="antigravity")["decision"] == "allow"

    # Normal Antigravity stop (fullyIdle=True, terminationReason=model_stop, executionNum=0) DOES block once
    res_ag = run_stop(
        ws,
        stdin_payload={
            "conversationId": "ag-guard",
            "fullyIdle": True,
            "terminationReason": "model_stop",
            "executionNum": 0,
        },
        harness="antigravity",
    )
    assert res_ag["decision"] == "block"


# ---------------------------------------------------------------------------
# 3. PostToolUse Parsing (Antigravity toolCall.args, Error Ignore, apply_patch, .exomind/)
# ---------------------------------------------------------------------------


def test_post_tool_parsing_all_shapes_and_filters(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    _init_ws(ws_root)
    ws = load_active_workspace(ws_root)
    assert ws is not None

    # 1. Errored tool call is ignored completely
    res_err = run_post_tool(
        ws,
        stdin_payload={
            "session_id": "pt-1",
            "error": "Permission denied",
            "tool_input": {"file_path": str(ws_root / "src" / "broken.py")},
        },
    )
    assert res_err["ignored_error"] is True
    assert res_err["added_count"] == 0
    assert read_session_state(ws, "pt-1")["dirty_since"] is None

    # 2. Internal .exomind/ edits are ignored completely
    res_exo = run_post_tool(
        ws,
        stdin_payload={
            "session_id": "pt-1",
            "tool_input": {"AbsolutePath": str(ws.rules_path)},
        },
    )
    assert res_exo["added_count"] == 0
    assert read_session_state(ws, "pt-1")["dirty_since"] is None

    # 3. Antigravity toolCall.args shape (TargetFile / AbsolutePath / Path)
    res_ag = run_post_tool(
        ws,
        stdin_payload={
            "conversationId": "pt-ag",
            "toolCall": {"name": "replace_file_content", "args": {"AbsolutePath": str(ws_root / "src" / "ag_mod.py")}},
        },
    )
    assert res_ag["added_count"] == 1
    assert "src/ag_mod.py" in res_ag["files"]
    assert read_session_state(ws, "pt-ag")["dirty_since"] is not None

    # 4. Codex apply_patch headers
    patch_body = (
        "*** Begin Patch\n"
        "*** Add File: src/new_file.py\n"
        "+print('hi')\n"
        "*** Update File: src/existing.py\n"
        "@@ -1 +1 @@\n"
        "-a = 1\n+a = 2\n"
        "*** Delete File: src/obsolete.py\n"
        "*** End Patch\n"
    )
    res_patch = run_post_tool(
        ws,
        stdin_payload={
            "session_id": "pt-codex",
            "tool_name": "apply_patch",
            "tool_input": {"patch": patch_body},
        },
    )
    assert res_patch["added_count"] == 3
    assert set(["src/new_file.py", "src/existing.py", "src/obsolete.py"]) <= set(res_patch["files"])
    assert read_session_state(ws, "pt-codex")["dirty_since"] is not None


# ---------------------------------------------------------------------------
# 4. Always-On Threshold-Gated UserPromptSubmit Recall & Session Dedupe
# ---------------------------------------------------------------------------


def test_always_on_user_prompt_recall_abstention_and_dedupe(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    _init_ws(ws_root)
    ws = load_active_workspace(ws_root)
    assert ws is not None
    card = ws.remember("Billing worker connects to PostgreSQL port 5432 with advisory locks.")

    # Synthetic / system / subagent prompts must abstain
    for synth in (
        {"session_id": "up-1", "prompt": "<task-notification>Billing PostgreSQL finished</task-notification>"},
        {"session_id": "up-1", "prompt": "<system-reminder>PostgreSQL reminder</system-reminder>"},
        {"session_id": "up-1", "prompt": "<agent-message from='peer'>Billing PostgreSQL</agent-message>"},
        {"session_id": "up-1", "prompt": "Billing PostgreSQL check", "origin": {"kind": "peer"}},
    ):
        r = run_user_prompt(ws, stdin_payload=synth)
        assert r["triggered"] is False
        assert r["context_block"] == ""

    # Trivial greetings/acks must abstain
    for triv in ("ok", "tamam", "selam!", "thanks!", "go"):
        r = run_user_prompt(ws, stdin_payload={"session_id": "up-1", "prompt": triv})
        assert r["triggered"] is False

    # Unrelated substantive prompt must abstain cleanly (no noise!)
    r_noise = run_user_prompt(
        ws,
        stdin_payload={"session_id": "up-1", "prompt": "Write a short haiku about yellow bananas."},
    )
    assert r_noise["triggered"] is False
    assert r_noise["recalled_count"] == 0

    # Substantive prompt WITHOUT regex keywords triggers always-on MCDM recall!
    r_sub = run_user_prompt(
        ws,
        stdin_payload={"session_id": "up-1", "prompt": "How is the billing worker advisory lock configured?"},
    )
    assert r_sub["triggered"] is True
    assert r_sub["recalled_count"] >= 1
    assert "5432" in r_sub["context_block"]
    assert card.card_id in read_session_state(ws, "up-1")["delivered_ids"]

    # Repeated query in same session deduplicates already-delivered card
    r_dup = run_user_prompt(
        ws,
        stdin_payload={"session_id": "up-1", "prompt": "Remind me of the billing worker advisory lock config."},
    )
    assert r_dup["recalled_count"] == 0

    # pre-compact resets delivered_ids so post-compaction recall re-surfaces it!
    run_pre_compact(ws, stdin_payload={"session_id": "up-1"})
    assert read_session_state(ws, "up-1")["delivered_ids"] == []

    r_after = run_user_prompt(
        ws,
        stdin_payload={"session_id": "up-1", "prompt": "How is the billing worker advisory lock configured?"},
    )
    assert r_after["triggered"] is True
    assert r_after["recalled_count"] >= 1
    assert "5432" in r_after["context_block"]


# ---------------------------------------------------------------------------
# 5. Antigravity Multi-Turn PreInvocation + Session-Start Compact/Touched Notices
# ---------------------------------------------------------------------------


def test_antigravity_multiturn_pre_invocation_and_session_start_notices(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    _init_ws(ws_root, rules="Always validate webhook signatures")
    ws = load_active_workspace(ws_root)
    assert ws is not None
    ws.remember("Redis Sentinel listens on port 26379 in production.")

    # Turn 1 (invocationNum=0 or 1): emits SessionStart context
    out1: list[str] = []
    assert (
        exomind_cli_main(
            ["hook", "pre-invocation", "--harness", "antigravity", "--dir", str(ws_root)],
            output_fn=out1.append,
            stdin_text=json.dumps(
                {
                    "conversationId": "ag-multi-1",
                    "invocationNum": 0,
                    "lastUserInput": "Hello let's start working on Redis.",
                }
            ),
        )
        == 0
    )
    p1 = json.loads(out1[-1])
    assert "Always validate webhook signatures" in p1["injectSteps"][0]["systemMessage"]["systemMessage"]

    # Mid-turn tool loop (invocationNum != 0) -> fast-exits with {}
    out_loop: list[str] = []
    assert (
        exomind_cli_main(
            ["hook", "session-start", "--harness", "antigravity", "--dir", str(ws_root)],
            output_fn=out_loop.append,
            stdin_text=json.dumps(
                {
                    "conversationId": "ag-multi-1",
                    "invocationNum": 1,
                    "lastUserInput": "Hello let's start working on Redis.",
                }
            ),
        )
        == 0
    )
    assert json.loads(out_loop[-1]) == {}

    # Turn 2 (invocationNum=0) with NEW substantive prompt -> runs UserPromptSubmit recall!
    out2: list[str] = []
    assert (
        exomind_cli_main(
            ["hook", "session-start", "--harness", "antigravity", "--dir", str(ws_root)],
            output_fn=out2.append,
            stdin_text=json.dumps(
                {
                    "conversationId": "ag-multi-1",
                    "invocationNum": 0,
                    "lastUserInput": "Which port does Redis Sentinel use in production?",
                }
            ),
        )
        == 0
    )
    p2 = json.loads(out2[-1])
    assert "26379" in p2["injectSteps"][0]["systemMessage"]["systemMessage"]

    # SessionStart compact + leftover session-touched.json notices
    run_post_tool(ws, stdin_payload={"session_id": "prev", "tool_input": {"file_path": "src/unclosed.py"}})
    ss = run_session_start(ws, stdin_payload={"source": "compact"})
    assert "[Compacted session: re-injected ExoMind Rules & Active Threads]" in ss["context_block"]
    assert "[Notice] Prior session edited 1 file(s) without session-end receipt." in ss["context_block"]


# ---------------------------------------------------------------------------
# 6. Session-State Path, TTL Pruning, Gitignore & All-Agent Installers
# ---------------------------------------------------------------------------


def test_session_state_ttl_gitignore_and_installers(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    _init_ws(ws_root, project="InstallerCheck")
    ws = load_active_workspace(ws_root)
    assert ws is not None

    # .exomind/.gitignore has session-state/
    gi_lines = {
        ln.strip() for ln in (ws_root / ".exomind" / ".gitignore").read_text(encoding="utf-8").splitlines()
    }
    assert "session-state/" in gi_lines

    # Session state path uses sha256(session_id)[:24]
    sid = "sess-sha-check"
    expected_name = hashlib.sha256(sid.encode("utf-8")).hexdigest()[:24] + ".json"
    assert session_state_path(ws, sid) == session_state_dir(ws) / expected_name

    # Stale >7d session-state files are pruned opportunistically
    stale_file = session_state_dir(ws) / ("a" * 24 + ".json")
    stale_file.parent.mkdir(parents=True, exist_ok=True)
    stale_file.write_text("{}", encoding="utf-8")
    old_mtime = time.time() - (8 * 86400)
    os.utime(stale_file, (old_mtime, old_mtime))

    run_post_tool(ws, stdin_payload={"session_id": sid, "tool_input": {"file_path": "src/fresh.py"}})
    assert not stale_file.exists()
    assert session_state_path(ws, sid).exists()

    # Install all agents and verify --harness wiring & upgraded OpenCode plugin
    install_agent_hooks(ws_root, agent="all")

    claude_cfg = json.loads((ws_root / ".claude" / "settings.json").read_text(encoding="utf-8"))
    for ev in ("SessionStart", "UserPromptSubmit", "PostToolUse", "PreCompact", "Stop", "SessionEnd"):
        cmd = claude_cfg["hooks"][ev][0]["hooks"][0]["command"]
        assert "--harness claude" in cmd

    codex_cfg = json.loads((ws_root / ".codex" / "hooks.json").read_text(encoding="utf-8"))
    for ev in ("SessionStart", "UserPromptSubmit", "PostToolUse", "PreCompact", "Stop", "SessionEnd"):
        cmd = codex_cfg["hooks"][ev][0]["hooks"][0]["command"]
        assert "--harness codex" in cmd

    hermes_cfg = (ws_root / ".hermes" / "exomind-hooks.yaml").read_text(encoding="utf-8")
    assert hermes_cfg.count("--harness hermes") == 6

    ag_cfg = json.loads((ws_root / ".agents" / "hooks.json").read_text(encoding="utf-8"))["exomind"]
    assert "--harness antigravity" in ag_cfg["PreInvocation"][0]["command"]
    assert "--harness antigravity" in ag_cfg["PostToolUse"][0]["hooks"][0]["command"]
    assert "--harness antigravity" in ag_cfg["Stop"][0]["command"]

    opencode_js = (ws_root / ".opencode" / "plugins" / "exomind.js").read_text(encoding="utf-8")
    assert "hookSpecificOutput" in opencode_js
    assert "additionalContext" in opencode_js
    assert "output.system" in opencode_js
    assert "parentID" in opencode_js
    assert '"tool.execute.after"' in opencode_js
    assert "/edit|write|patch/i" in opencode_js
    assert "session.compacted" in opencode_js
    assert "compacting" in opencode_js
    assert "--harness" in opencode_js
    assert "session.idle" not in opencode_js

    node_bin = shutil.which("node")
    if node_bin is not None:
        proc = subprocess.run(
            [node_bin, "--check", str(ws_root / ".opencode" / "plugins" / "exomind.js")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"node --check failed: {proc.stderr}"


# ---------------------------------------------------------------------------
# 7. Audit Regression Tests (Bugs 1-3)
# ---------------------------------------------------------------------------


def test_audit_regressions_pre_compact_ag_turn1_optout_and_raw_patch_str(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    _init_ws(ws_root)
    ws = load_active_workspace(ws_root)
    assert ws is not None
    ws.remember("Billing worker uses PostgreSQL advisory locks on port 5432.")

    # Regression 1: stale session-touched.json session_id must NOT block run_pre_compact({}) default fallback
    run_post_tool(ws, stdin_payload={"session_id": "stale-sess", "tool_input": {"file_path": "src/stale.py"}})
    run_user_prompt(
        ws,
        stdin_payload={"session_id": "active-sess", "prompt": "How is the billing worker advisory lock configured?"},
    )
    assert read_session_state(ws, "active-sess")["delivered_ids"]
    run_pre_compact(ws, stdin_payload={})
    assert read_session_state(ws, "active-sess")["delivered_ids"] == []

    # Regression 2: Antigravity Turn 1 [kaydetme] opt-out skips injection and disables Stop gate
    out_ag1: list[str] = []
    rc_ag1 = exomind_cli_main(
        ["hook", "pre-invocation", "--harness", "antigravity", "--dir", str(ws_root)],
        output_fn=out_ag1.append,
        stdin_text=json.dumps(
            {
                "conversationId": "ag-optout-t1",
                "invocationNum": 0,
                "lastUserInput": "Sadece geçici bir şey soracağım [kaydetme]",
            }
        ),
    )
    assert rc_ag1 == 0
    assert json.loads(out_ag1[-1]) == {}
    ag_state = read_session_state(ws, "ag-optout-t1")
    assert ag_state["optout"] is True
    assert ag_state["dirty_since"] is None

    run_post_tool(ws, stdin_payload={"conversationId": "ag-optout-t1", "tool_input": {"file_path": "src/tmp.py"}})
    out_ag_stop: list[str] = []
    assert (
        exomind_cli_main(
            ["hook", "stop", "--harness", "antigravity", "--dir", str(ws_root)],
            output_fn=out_ag_stop.append,
            stdin_text=json.dumps({"conversationId": "ag-optout-t1"}),
        )
        == 0
    )
    assert json.loads(out_ag_stop[-1]) == {"decision": "stop"}

    # Regression 3: Codex freeform apply_patch raw string in tool_input/arguments
    raw_patch = "*** Begin Patch\n*** Update File: src/freeform.py\n@@ -1 +1 @@\n-x=1\n+x=2\n*** End Patch\n"
    res_raw = run_post_tool(
        ws,
        stdin_payload={
            "session_id": "codex-raw-patch",
            "tool_name": "apply_patch",
            "tool_input": raw_patch,
        },
    )
    assert "src/freeform.py" in res_raw["files"]
    assert read_session_state(ws, "codex-raw-patch")["dirty_since"] is not None
