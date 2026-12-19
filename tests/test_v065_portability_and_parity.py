"""Tests for ExoMind v0.6.5 cross-OS portability, Antigravity 0-indexed/compaction fixes, and Hermes plugin installer."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from exomind.cli import main as exomind_cli_main
from exomind.hooks import (
    _atomic_write_text,
    detect_antigravity_checkpoint_count,
    inspect_configured_hook_and_mcp_commands,
    install_agent_hooks,
    install_mcp_config,
    is_antigravity_nonhuman_turn,
    read_session_state,
    read_session_touched,
    resolve_exomind_command,
    run_post_tool,
    run_stop,
    run_user_prompt,
)
from exomind.onboarding import load_active_workspace


def _init_ws(
    tmp_path: Path,
    *,
    project: str = "PortTest",
    lang: str = "en",
    rules: str = "Always keep configs cross-OS portable",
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
            "Tester",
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


def test_resolve_exomind_command_uv_tool_vs_project_local_venv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_root = tmp_path / "repo"
    project_root.mkdir()
    uv_tool_prefix = tmp_path / "uv" / "tools" / "exomind"
    uv_tool_prefix.mkdir(parents=True)
    local_venv_prefix = project_root / ".venv"
    local_venv_prefix.mkdir(parents=True)

    # 1. uv tool / pipx venv OUTSIDE base_dir + exomind on PATH -> portable "exomind"
    monkeypatch.setattr(sys, "prefix", str(uv_tool_prefix))
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "system_python"))
    with patch("exomind.hooks.shutil.which", return_value="/usr/local/bin/exomind"):
        cli_cmd, _, _ = resolve_exomind_command(base_dir=project_root)
        assert cli_cmd == "exomind"

    # 2. Project-local venv INSIDE base_dir -> quoted "<py_exe>" -m exomind
    monkeypatch.setattr(sys, "prefix", str(local_venv_prefix))
    with patch("exomind.hooks.shutil.which", return_value="/usr/local/bin/exomind"):
        cli_cmd_local, py_exe, _ = resolve_exomind_command(base_dir=project_root)
        assert cli_cmd_local == f'"{py_exe}" -m exomind'


def test_portable_protocol_md_mcp_and_opencode(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    _init_ws(ws_root, project="CrossOS")

    # Even when resolve_exomind_command returns an absolute path, protocol Markdown stays portable `exomind ...`
    fake_abs = '"/home/user/.local/share/uv/tools/exomind/bin/python" -m exomind'
    with patch("exomind.hooks.resolve_exomind_command", return_value=(fake_abs, "/usr/bin/python3", ["-m", "exomind"])):
        install_agent_hooks(ws_root, agent="all", project_slug="crossos", hermes_home=tmp_path / "hermes_h1")

    for rel in ("AGENTS.md", "CLAUDE.md", ".agents/skills/exomind/SKILL.md", ".cursor/rules/exomind.mdc"):
        txt = (ws_root / rel).read_text(encoding="utf-8")
        assert "/home/user/" not in txt
        assert "exomind hook session-start --project crossos" in txt

    # OpenCode JS is portable (EXOMIND_BIN, no PYTHON_BIN) and passes node --check
    oc_txt = (ws_root / ".opencode" / "plugins" / "exomind.js").read_text(encoding="utf-8")
    assert 'const EXOMIND_BIN = process.env.EXOMIND_BIN || "exomind";' in oc_txt
    assert "PYTHON_BIN" not in oc_txt
    assert '"python3"' in oc_txt and '"python"' in oc_txt

    inspected = inspect_configured_hook_and_mcp_commands(ws_root)
    oc_entries = [e for e in inspected if e["target"] == "hook:.opencode/plugins/exomind.js"]
    assert len(oc_entries) == 1
    assert oc_entries[0]["executable"] == "exomind"

    node_bin = shutil.which("node")
    if node_bin is not None:
        proc = subprocess.run(
            [node_bin, "--check", str(ws_root / ".opencode" / "plugins" / "exomind.js")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    # Portable MCP config omits hardcoded --dir when cli_cmd == "exomind"
    with patch("exomind.hooks.resolve_exomind_command", return_value=("exomind", "/usr/bin/python3", ["-m", "exomind"])):
        install_mcp_config(ws_root, targets=("claude", "codex", "cursor"), project_slug="crossos")

    for rel in (".mcp.json", ".cursor/mcp.json"):
        cfg = json.loads((ws_root / rel).read_text(encoding="utf-8"))
        assert cfg["mcpServers"]["exomind"] == {"command": "exomind", "args": ["mcp", "--project", "crossos"]}

    codex_toml = (ws_root / ".codex" / "config.toml").read_text(encoding="utf-8")
    assert 'command = "exomind"' in codex_toml
    assert 'args = ["mcp", "--project", "crossos"]' in codex_toml
    assert "--dir" not in codex_toml


def test_antigravity_fast_exit_subagent_suppression_and_checkpoint_compaction(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    _init_ws(ws_root, rules="Always verify API contracts")
    ws = load_active_workspace(ws_root)
    assert ws is not None
    ws.remember("Postgres replica runs on port 5433 in staging.")

    # 1. invocationNum != 0 fast-exits BEFORE load_active_workspace is even called!
    with patch("exomind.onboarding.load_active_workspace", side_effect=AssertionError("should not load workspace")):
        out_fast: list[str] = []
        rc_fast = exomind_cli_main(
            ["hook", "pre-invocation", "--harness", "antigravity", "--dir", str(ws_root)],
            output_fn=out_fast.append,
            stdin_text=json.dumps({"conversationId": "c-fast", "invocationNum": 1, "lastUserInput": "Hello"}),
        )
        assert rc_fast == 0
        assert json.loads(out_fast[-1]) == {}

    # 2. Subagent/non-human turn suppression: empty lastUserInput
    assert is_antigravity_nonhuman_turn({"lastUserInput": ""}) is True
    out_empty_inp: list[str] = []
    assert (
        exomind_cli_main(
            ["hook", "pre-invocation", "--harness", "antigravity", "--dir", str(ws_root)],
            output_fn=out_empty_inp.append,
            stdin_text=json.dumps({"conversationId": "c-sub1", "invocationNum": 0, "lastUserInput": "   "}),
        )
        == 0
    )
    assert json.loads(out_empty_inp[-1]) == {}

    # 3. Subagent/non-human turn suppression: PLANNER_RESPONSE without USER_INPUT in transcriptPath
    sub_transcript = tmp_path / "subagent.jsonl"
    sub_transcript.write_text(
        json.dumps({"type": "CORTEX_STEP_TYPE_PLANNER_RESPONSE", "text": "internal"}) + "\n",
        encoding="utf-8",
    )
    assert is_antigravity_nonhuman_turn({"transcriptPath": str(sub_transcript)}) is True
    run_post_tool(ws, stdin_payload={"conversationId": "c-sub2", "tool_input": {"file_path": "src/a.py"}})
    assert (
        run_stop(
            ws,
            stdin_payload={"conversationId": "c-sub2", "transcriptPath": str(sub_transcript)},
            harness="antigravity",
        )["decision"]
        == "allow"
    )

    # 4. CHECKPOINT compaction detection resets dedupe and re-injects SessionStart context
    human_transcript = tmp_path / "human.jsonl"
    human_transcript.write_text(
        json.dumps({"type": "CORTEX_STEP_TYPE_USER_INPUT", "text": "Check staging Postgres"}) + "\n",
        encoding="utf-8",
    )
    assert detect_antigravity_checkpoint_count({"transcriptPath": str(human_transcript)}) == 0

    out_t1: list[str] = []
    assert (
        exomind_cli_main(
            ["hook", "pre-invocation", "--harness", "antigravity", "--dir", str(ws_root)],
            output_fn=out_t1.append,
            stdin_text=json.dumps(
                {
                    "conversationId": "c-cp",
                    "invocationNum": 0,
                    "lastUserInput": "Check staging Postgres replica port",
                    "transcriptPath": str(human_transcript),
                }
            ),
        )
        == 0
    )
    assert "Always verify API contracts" in json.loads(out_t1[-1])["injectSteps"][0]["systemMessage"]["systemMessage"]

    # Seed delivered_ids so we can verify compaction resets it
    st = read_session_state(ws, "c-cp")
    st["delivered_ids"] = ["card-1", "card-2"]
    from exomind.hooks import write_session_state

    write_session_state(ws, "c-cp", st)

    # Append CHECKPOINT marker to transcriptPath
    with human_transcript.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "CORTEX_STEP_TYPE_CHECKPOINT"}) + "\n")
    assert detect_antigravity_checkpoint_count({"transcriptPath": str(human_transcript)}) == 1

    out_cp: list[str] = []
    assert (
        exomind_cli_main(
            ["hook", "pre-invocation", "--harness", "antigravity", "--dir", str(ws_root)],
            output_fn=out_cp.append,
            stdin_text=json.dumps(
                {
                    "conversationId": "c-cp",
                    "invocationNum": 0,
                    "lastUserInput": "Continue after compaction",
                    "transcriptPath": str(human_transcript),
                }
            ),
        )
        == 0
    )
    cp_msg = json.loads(out_cp[-1])["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[Compacted session: re-injected ExoMind Rules & Active Threads]" in cp_msg
    assert read_session_state(ws, "c-cp")["delivered_ids"] == []
    assert read_session_state(ws, "c-cp")["antigravity_checkpoints"] == 1


def test_vault_external_edit_suppression_atomic_write_and_synthetic_prompts(tmp_path: Path) -> None:
    ws_root = tmp_path / "vault"
    ws_root.mkdir()
    outside = tmp_path / "other_repo"
    outside.mkdir()
    _init_ws(ws_root)
    ws = load_active_workspace(ws_root)
    assert ws is not None
    ws.remember("Kafka broker runs on port 9092 with SASL_SSL.")

    # 1. Vault-external absolute and traversal paths must NOT mark vault dirty
    res_ext = run_post_tool(
        ws,
        stdin_payload={
            "session_id": "ext-1",
            "tool_input": {"file_path": str(outside / "secret.py")},
        },
    )
    assert res_ext["added_count"] == 0
    assert read_session_touched(ws)["files"] == []
    assert read_session_state(ws, "ext-1")["dirty_since"] is None

    res_trav = run_post_tool(
        ws,
        stdin_payload={
            "session_id": "ext-1",
            "tool_input": {"file_path": "../other_repo/secret.py"},
        },
    )
    assert res_trav["added_count"] == 0
    assert read_session_state(ws, "ext-1")["dirty_since"] is None

    # 2. Atomic write retries on transient PermissionError (Windows AV/indexer sharing violation)
    target = tmp_path / "atomic.json"
    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src: object, dst: object) -> None:
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("WinError 32 sharing violation")
        real_replace(src, dst)  # type: ignore[arg-type]

    with patch("exomind.hooks.os.replace", side_effect=flaky_replace):
        _atomic_write_text(target, '{"ok": true}\n')
    assert calls["n"] == 3
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}

    # 3. Expanded synthetic prompt prefixes abstain cleanly
    for synth_prompt in (
        "<local-command-caveat>Kafka broker port 9092</local-command-caveat>",
        "<command-name>/clear</command-name> Kafka broker port 9092",
        "<local-command-stdout>Kafka broker port 9092</local-command-stdout>",
        "Another Claude session sent a message: check Kafka broker 9092",
        "This is an app-generated request for a suggested next user message. Kafka 9092",
    ):
        r = run_user_prompt(ws, stdin_payload={"session_id": "syn-1", "prompt": synth_prompt})
        assert r["triggered"] is False
        assert r["context_block"] == ""


def test_hermes_plugin_installer_and_runtime_api(tmp_path: Path) -> None:
    ws_root = tmp_path / "vault"
    ws_root.mkdir()
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    _init_ws(ws_root, project="HermesProj", rules="Always prefer deterministic builds")

    res = install_agent_hooks(ws_root, agent="hermes", project_slug="hermesproj", hermes_home=hermes_home)
    installed_paths = {Path(item["file"]).resolve() for item in res["installed"]}
    yaml_path = (ws_root / ".hermes" / "exomind-hooks.yaml").resolve()
    plugin_yaml = (hermes_home / "plugins" / "exomind" / "plugin.yaml").resolve()
    plugin_init = (hermes_home / "plugins" / "exomind" / "__init__.py").resolve()
    assert {yaml_path, plugin_yaml, plugin_init} <= installed_paths
    assert yaml_path.exists() and plugin_yaml.exists() and plugin_init.exists()

    manifest_txt = plugin_yaml.read_text(encoding="utf-8")
    assert "name: exomind" in manifest_txt
    assert "- pre_llm_call" in manifest_txt
    assert "- on_session_finalize" in manifest_txt

    # Load generated plugin module and verify register(ctx) + pre_llm_call / on_session_finalize
    spec = importlib.util.spec_from_file_location("exomind_hermes_plugin_test", plugin_init)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    registered: dict[str, object] = {}

    class FakeCtx:
        def session_cwd(self) -> str:
            return str(ws_root)

        def register_hook(self, name: str, fn: object) -> None:
            registered[name] = fn

    mod.register(FakeCtx())
    assert set(registered.keys()) == {"pre_llm_call", "on_session_finalize"}

    # Patch subprocess invocation to verify exact hook payload contract without external PATH dependency
    captured_calls: list[tuple[str, dict]] = []

    def fake_run(action: str, payload: dict, cwd: str | None = None) -> str:
        captured_calls.append((action, payload))
        return "Injected context" if action == "session-start" else ""

    mod._run_exomind_hook = fake_run  # type: ignore[attr-defined]
    out_first = registered["pre_llm_call"](session_id="h-1", is_first_turn=True, user_message="Hello")  # type: ignore[operator]
    assert out_first == {"context": "Injected context"}
    out_second = registered["pre_llm_call"](session_id="h-1", is_first_turn=False, user_message="Follow up")  # type: ignore[operator]
    assert out_second is None
    assert registered["on_session_finalize"](session_id="h-1") is None  # type: ignore[operator]
    assert [c[0] for c in captured_calls] == ["session-start", "user-prompt", "session-end"]
