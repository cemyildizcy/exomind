"""Tests for native Codex hooks (.codex/hooks.json + .codex/config.toml [features] hooks = true) and Claude JSON guard."""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path

from exomind.cli import main as exomind_cli_main
from exomind.doctor import run_doctor
from exomind.hooks import detect_installed_hooks, install_agent_hooks, uninstall_agent_hooks
from exomind.onboarding import load_active_workspace


def _init_ws(tmp_path: Path, *, project: str = "CodexTest") -> Path:
    rc = exomind_cli_main(
        [
            "init",
            "--dir",
            str(tmp_path),
            "--non-interactive",
            "--lang",
            "en",
            "--user",
            "Cem",
            "--project",
            project,
            "--rules",
            "Always validate Codex hooks",
            "--no-obsidian",
        ],
        output_fn=lambda _: None,
    )
    assert rc == 0
    ws = load_active_workspace(tmp_path)
    assert ws is not None
    return ws.workspace_dir


def test_codex_native_hooks_install_detect_doctor_and_uninstall(tmp_path: Path) -> None:
    _init_ws(tmp_path)
    ws = load_active_workspace(tmp_path)
    assert ws is not None

    assert detect_installed_hooks(tmp_path)["codex"] is False

    res = install_agent_hooks(tmp_path, agent="codex", project_slug="codextest")
    installed_files = {Path(item["file"]).resolve() for item in res["installed"]}
    agents_md = (tmp_path / "AGENTS.md").resolve()
    hooks_json = (tmp_path / ".codex" / "hooks.json").resolve()
    config_toml = (tmp_path / ".codex" / "config.toml").resolve()
    assert {agents_md, hooks_json, config_toml} <= installed_files

    # Verify AGENTS.md markers
    assert "<!-- exomind:hooks:start -->" in agents_md.read_text(encoding="utf-8")

    # Verify .codex/hooks.json all 6 events + timeout=5 + PostToolUse matcher
    hdata = json.loads(hooks_json.read_text(encoding="utf-8"))
    hooks_map = hdata["hooks"]
    expected_events = {
        "SessionStart": ("hook session-start --project codextest", ""),
        "UserPromptSubmit": ("hook user-prompt --project codextest", ""),
        "PostToolUse": (
            "hook post-tool --project codextest",
            "Edit|Write|apply_patch|MultiEdit|NotebookEdit",
        ),
        "PreCompact": ("hook pre-compact --project codextest", ""),
        "Stop": ("hook stop --project codextest", ""),
        "SessionEnd": ("hook session-end --project codextest", ""),
    }
    for ev, (cmd_sub, matcher) in expected_events.items():
        assert ev in hooks_map
        assert len(hooks_map[ev]) == 1
        entry = hooks_map[ev][0]
        assert entry["matcher"] == matcher
        handler = entry["hooks"][0]
        assert handler["type"] == "command"
        assert cmd_sub in handler["command"]
        expected_to = 10 if ev == "SessionEnd" else (20 if os.name == "nt" else 5)  # v0.7.3 E8
        assert handler["timeout"] == expected_to

    # Verify .codex/config.toml has [features] hooks = true and parses cleanly
    parsed_toml = tomllib.loads(config_toml.read_text(encoding="utf-8"))
    assert parsed_toml["features"]["hooks"] is True

    # detect_installed_hooks & doctor probe
    assert detect_installed_hooks(tmp_path)["codex"] is True
    doc = run_doctor(ws, tmp_path)
    assert doc["checks"]["hooks"]["codex"] is True
    assert any(p["target"] == "hook:.codex/hooks.json" and p["ok"] for p in doc["checks"]["executability"])

    # If .codex/hooks.json lacks exomind entries -> detect_installed_hooks returns False
    saved_hooks = hooks_json.read_text(encoding="utf-8")
    hooks_json.write_text(
        json.dumps({"hooks": {"Stop": [{"matcher": "", "hooks": [{"type": "command", "command": "echo user"}]}]}}),
        encoding="utf-8",
    )
    assert detect_installed_hooks(tmp_path)["codex"] is False

    # Restore and test uninstall removes AGENTS.md block and deletes .codex/hooks.json when empty
    hooks_json.write_text(saved_hooks, encoding="utf-8")
    assert detect_installed_hooks(tmp_path)["codex"] is True
    un = uninstall_agent_hooks(tmp_path, agent="codex")
    assert not agents_md.exists()
    assert not hooks_json.exists()
    assert detect_installed_hooks(tmp_path)["codex"] is False
    assert any(Path(item["file"]).resolve() == hooks_json and item["status"] == "removed" for item in un["removed"])


def test_codex_preserves_existing_hooks_toml_sections_and_handles_corrupt_json(tmp_path: Path) -> None:
    _init_ws(tmp_path)

    # Pre-populate .codex/hooks.json with user hook and .codex/config.toml with [features] + [mcp_servers.other]
    codex_dir = tmp_path / ".codex"
    codex_dir.mkdir(parents=True, exist_ok=True)
    hooks_json = codex_dir / "hooks.json"
    hooks_json.write_text(
        json.dumps(
            {
                "customMeta": "keep-me",
                "hooks": {
                    "Stop": [{"matcher": "", "hooks": [{"type": "command", "command": "echo user-stop"}]}],
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    config_toml = codex_dir / "config.toml"
    config_toml.write_text(
        'model = "gpt-5"\n\n'
        "[features]\n"
        "unified_exec = true\n"
        "hooks = false # was disabled\n\n"
        "[mcp_servers.other]\n"
        'command = "other-mcp"\n',
        encoding="utf-8",
    )

    install_agent_hooks(tmp_path, agent="codex", mcp=True)

    # Non-exomind hooks and top-level keys preserved
    hdata = json.loads(hooks_json.read_text(encoding="utf-8"))
    assert hdata["customMeta"] == "keep-me"
    stop_cmds = [h["command"] for e in hdata["hooks"]["Stop"] for h in e["hooks"]]
    assert "echo user-stop" in stop_cmds
    assert any("exomind hook stop" in c for c in stop_cmds)

    # TOML updated hooks = true while preserving unified_exec, mcp_servers.other, and mcp_servers.exomind
    toml_txt = config_toml.read_text(encoding="utf-8")
    parsed = tomllib.loads(toml_txt)
    assert parsed["model"] == "gpt-5"
    assert parsed["features"]["hooks"] is True
    assert parsed["features"]["unified_exec"] is True
    assert parsed["mcp_servers"]["other"]["command"] == "other-mcp"
    assert "exomind" in parsed["mcp_servers"]

    # Idempotent re-install does not duplicate hooks or sections
    install_agent_hooks(tmp_path, agent="codex", mcp=True)
    hdata2 = json.loads(hooks_json.read_text(encoding="utf-8"))
    assert len(hdata2["hooks"]["Stop"]) == 2
    assert config_toml.read_text(encoding="utf-8").count("[features]") == 1

    # Uninstall cleans only exomind entries from .codex/hooks.json, preserving user-stop
    uninstall_agent_hooks(tmp_path, agent="codex")
    assert hooks_json.exists()
    hdata_after = json.loads(hooks_json.read_text(encoding="utf-8"))
    assert hdata_after["customMeta"] == "keep-me"
    assert hdata_after["hooks"]["Stop"] == [{"matcher": "", "hooks": [{"type": "command", "command": "echo user-stop"}]}]

    # Corrupt .claude/settings.json and .codex/hooks.json must not crash install
    claude_settings = tmp_path / ".claude" / "settings.json"
    claude_settings.parent.mkdir(parents=True, exist_ok=True)
    claude_settings.write_text("{corrupt json", encoding="utf-8")
    hooks_json.write_text("[]", encoding="utf-8")
    install_agent_hooks(tmp_path, agent="claude")
    install_agent_hooks(tmp_path, agent="codex")
    assert "hooks" in json.loads(claude_settings.read_text(encoding="utf-8"))
    assert "hooks" in json.loads(hooks_json.read_text(encoding="utf-8"))


def test_codex_config_toml_crlf_update_no_duplicate_keys(tmp_path: Path) -> None:
    _init_ws(tmp_path)
    config_toml = tmp_path / ".codex" / "config.toml"
    config_toml.parent.mkdir(parents=True, exist_ok=True)
    config_toml.write_bytes(b"[features]\r\nhooks = false\r\nunified_exec = true\r\n")

    install_agent_hooks(tmp_path, agent="codex")

    raw_bytes = config_toml.read_bytes()
    parsed = tomllib.loads(raw_bytes.decode("utf-8"))
    assert parsed["features"]["hooks"] is True
    assert parsed["features"]["unified_exec"] is True
    assert raw_bytes.decode("utf-8").count("hooks =") == 1
    assert b"\r\n" in raw_bytes

