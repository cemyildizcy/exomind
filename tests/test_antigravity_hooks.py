"""Tests for native Antigravity lifecycle hooks (.agents/hooks.json + --format antigravity)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

from exomind.cli import main as exomind_cli_main
from exomind.doctor import run_doctor
from exomind.hooks import (
    antigravity_sessions_path,
    detect_installed_hooks,
    install_agent_hooks,
    read_antigravity_sessions,
    read_session_touched,
    record_antigravity_session,
    uninstall_agent_hooks,
)
from exomind.onboarding import load_active_workspace


def _init_ws(tmp_path: Path, *, project: str = "AgTest", lang: str = "en") -> Path:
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
            "Always keep tests deterministic",
            "--no-obsidian",
        ],
        output_fn=lambda _: None,
    )
    assert rc == 0
    ws = load_active_workspace(tmp_path)
    assert ws is not None
    return ws.workspace_dir


def test_install_antigravity_hooks_schema_and_key_preservation(tmp_path: Path) -> None:
    _init_ws(tmp_path)
    hooks_path = tmp_path / ".agents" / "hooks.json"
    hooks_path.parent.mkdir(parents=True, exist_ok=True)
    hooks_path.write_text(
        json.dumps(
            {
                "custom-guard": {
                    "PreInvocation": [{"type": "command", "command": "echo hi", "timeout": 3}]
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    res = install_agent_hooks(tmp_path, agent="antigravity", project_slug="agtest")
    installed_files = {Path(item["file"]).resolve() for item in res["installed"]}
    skill_path = (tmp_path / ".agents" / "skills" / "exomind" / "SKILL.md").resolve()
    assert skill_path in installed_files
    assert hooks_path.resolve() in installed_files
    assert skill_path.exists()
    assert hooks_path.exists()

    data = json.loads(hooks_path.read_text(encoding="utf-8"))
    # Preserves unrelated top-level keys
    assert "custom-guard" in data
    assert data["custom-guard"]["PreInvocation"][0]["command"] == "echo hi"

    expected_timeout = 20 if os.name == "nt" else 5
    exo = data["exomind"]
    # SessionStart + PreInvocation: flat arrays (no matcher/hooks wrapper)
    assert isinstance(exo["SessionStart"], list) and len(exo["SessionStart"]) == 1
    ss = exo["SessionStart"][0]
    assert "matcher" not in ss and "hooks" not in ss
    assert ss["type"] == "command"
    assert "hook session-start --project agtest --harness antigravity" in ss["command"]
    assert ss["timeout"] == expected_timeout

    assert isinstance(exo["PreInvocation"], list) and len(exo["PreInvocation"]) == 1
    pre = exo["PreInvocation"][0]
    assert "matcher" not in pre and "hooks" not in pre
    assert pre["type"] == "command"
    assert "hook pre-invocation --project agtest --harness antigravity" in pre["command"]
    assert pre["timeout"] == expected_timeout

    # PostToolUse: grouped array with matcher + hooks
    assert isinstance(exo["PostToolUse"], list) and len(exo["PostToolUse"]) == 1
    ptu = exo["PostToolUse"][0]
    assert ptu["matcher"] == "^(?:write_to_file|replace_file_content|multi_replace_file_content|edit_file|write_file|code_action)$"
    assert isinstance(ptu["hooks"], list) and len(ptu["hooks"]) == 1
    assert ptu["hooks"][0]["type"] == "command"
    assert "hook post-tool --project agtest --harness antigravity" in ptu["hooks"][0]["command"]
    assert ptu["hooks"][0]["timeout"] == expected_timeout

    # Stop: flat array (no matcher/hooks wrapper)
    assert isinstance(exo["Stop"], list) and len(exo["Stop"]) == 1
    stp = exo["Stop"][0]
    assert "matcher" not in stp and "hooks" not in stp
    assert stp["type"] == "command"
    assert "hook stop --project agtest --harness antigravity" in stp["command"]
    assert stp["timeout"] == expected_timeout


def test_session_start_antigravity_dedup_and_edge_cases(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    _init_ws(ws_root)
    ws = load_active_workspace(ws_root)
    assert ws is not None

    # 1. First call with conversationId (0-indexed invocationNum=0) -> injects systemMessage
    out1: list[str] = []
    rc1 = exomind_cli_main(
        ["hook", "session-start", "--format", "antigravity", "--dir", str(ws_root)],
        output_fn=out1.append,
        stdin_text=json.dumps({"conversationId": "conv-1", "invocationNum": 0}),
    )
    assert rc1 == 0
    payload1 = json.loads(out1[-1])
    assert "injectSteps" in payload1
    assert len(payload1["injectSteps"]) == 1
    msg = payload1["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "Always keep tests deterministic" in msg
    assert "conv-1" in read_antigravity_sessions(ws)

    # 2. Mid-turn call with invocationNum != 0 -> fast-exits with {}
    out2: list[str] = []
    rc2 = exomind_cli_main(
        ["hook", "session-start", "--format", "antigravity", "--dir", str(ws_root)],
        output_fn=out2.append,
        stdin_text=json.dumps({"conversationId": "conv-1", "invocationNum": 1}),
    )
    assert rc2 == 0
    assert json.loads(out2[-1]) == {}

    # 3. New conversationId (invocationNum=0) -> injects again
    out3: list[str] = []
    rc3 = exomind_cli_main(
        ["hook", "session-start", "--format", "antigravity", "--dir", str(ws_root)],
        output_fn=out3.append,
        stdin_text=json.dumps({"conversationId": "conv-2", "invocationNum": 0}),
    )
    assert rc3 == 0
    payload3 = json.loads(out3[-1])
    assert "injectSteps" in payload3
    assert "Always keep tests deterministic" in payload3["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert set(read_antigravity_sessions(ws)) >= {"conv-1", "conv-2"}

    # 4. Absent conversationId + invocationNum != 0 -> returns {}
    out4: list[str] = []
    rc4 = exomind_cli_main(
        ["hook", "session-start", "--format", "antigravity", "--dir", str(ws_root)],
        output_fn=out4.append,
        stdin_text=json.dumps({"invocationNum": 1}),
    )
    assert rc4 == 0
    assert json.loads(out4[-1]) == {}

    # 5. Absent conversationId + invocationNum == 0 (or empty/invalid stdin) -> injects
    out5: list[str] = []
    rc5 = exomind_cli_main(
        ["hook", "session-start", "--format", "antigravity", "--dir", str(ws_root)],
        output_fn=out5.append,
        stdin_text="{broken json",
    )
    assert rc5 == 0
    assert "injectSteps" in json.loads(out5[-1])

    # 6. workspacePaths fallback works when --dir is omitted
    out6: list[str] = []
    rc6 = exomind_cli_main(
        ["hook", "session-start", "--format", "antigravity"],
        output_fn=out6.append,
        stdin_text=json.dumps({"conversationId": "conv-wspath", "workspacePaths": [str(ws_root)]}),
    )
    assert rc6 == 0
    assert "injectSteps" in json.loads(out6[-1])

    # 7. Bounded to last 100 conversationIds
    for idx in range(110):
        record_antigravity_session(ws, f"bulk-{idx}")
    sessions = read_antigravity_sessions(ws)
    assert len(sessions) == 100
    assert sessions[0] == "bulk-10"
    assert sessions[-1] == "bulk-109"

    # 8. Fail-open on read-only / unwritable .antigravity_sessions.json
    with patch.object(Path, "write_text", side_effect=PermissionError("read-only")):
        out8: list[str] = []
        rc8 = exomind_cli_main(
            ["hook", "session-start", "--format", "antigravity", "--dir", str(ws_root)],
            output_fn=out8.append,
            stdin_text=json.dumps({"conversationId": "conv-ro"}),
        )
        assert rc8 == 0
        assert "injectSteps" in json.loads(out8[-1])

    # 9. Missing workspace fails open with {}
    empty_dir = tmp_path / "no_exomind"
    empty_dir.mkdir()
    out9: list[str] = []
    rc9 = exomind_cli_main(
        ["hook", "session-start", "--format", "antigravity", "--dir", str(empty_dir)],
        output_fn=out9.append,
        stdin_text="",
    )
    assert rc9 == 0
    assert json.loads(out9[-1]) == {}


def test_post_tool_and_stop_antigravity_format(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    _init_ws(ws_root)
    ws = load_active_workspace(ws_root)
    assert ws is not None

    # post-tool records touched file and outputs {}
    out_pt: list[str] = []
    rc_pt = exomind_cli_main(
        ["hook", "post-tool", "--format", "antigravity", "--dir", str(ws_root)],
        output_fn=out_pt.append,
        stdin_text=json.dumps(
            {
                "conversationId": "conv-pt",
                "toolName": "write_to_file",
                "toolInput": {"TargetFile": str(ws_root / "src" / "app.py")},
            }
        ),
    )
    assert rc_pt == 0
    assert json.loads(out_pt[-1]) == {}
    assert read_session_touched(ws)["files"] == ["src/app.py"]

    # First stop after edit without receipt emits one-shot continue reminder, second emits stop; never writes Last-Session.md
    before_ls = ws.last_session_path.read_text(encoding="utf-8")
    out_st1: list[str] = []
    rc_st1 = exomind_cli_main(
        ["hook", "stop", "--format", "antigravity", "--dir", str(ws_root)],
        output_fn=out_st1.append,
        stdin_text=json.dumps({"conversationId": "conv-pt"}),
    )
    assert rc_st1 == 0
    stop_res1 = json.loads(out_st1[-1])
    assert stop_res1["decision"] == "continue"
    assert "src/app.py" in stop_res1["reason"]

    out_st2: list[str] = []
    rc_st2 = exomind_cli_main(
        ["hook", "stop", "--format", "antigravity", "--dir", str(ws_root)],
        output_fn=out_st2.append,
        stdin_text=json.dumps({"conversationId": "conv-pt"}),
    )
    assert rc_st2 == 0
    assert json.loads(out_st2[-1]) == {"decision": "stop"}
    assert ws.last_session_path.read_text(encoding="utf-8") == before_ls

    # Missing workspace still returns fail-open JSON for post-tool and stop
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    out_empty_pt: list[str] = []
    assert (
        exomind_cli_main(
            ["hook", "post-tool", "--format", "antigravity", "--dir", str(empty_dir)],
            output_fn=out_empty_pt.append,
            stdin_text="not json",
        )
        == 0
    )
    assert json.loads(out_empty_pt[-1]) == {}

    out_empty_st: list[str] = []
    assert (
        exomind_cli_main(
            ["hook", "stop", "--format", "antigravity", "--dir", str(empty_dir)],
            output_fn=out_empty_st.append,
            stdin_text="not json",
        )
        == 0
    )
    assert json.loads(out_empty_st[-1]) == {"decision": "stop"}


def test_antigravity_hooks_status_doctor_and_uninstall(tmp_path: Path) -> None:
    _init_ws(tmp_path)
    ws = load_active_workspace(tmp_path)
    assert ws is not None

    # Before install -> False
    assert detect_installed_hooks(tmp_path)["antigravity"] is False

    # Install -> True
    install_agent_hooks(tmp_path, agent="antigravity")
    assert detect_installed_hooks(tmp_path)["antigravity"] is True

    # Doctor detects antigravity hook and executability probe passes
    doc = run_doctor(ws, tmp_path)
    assert doc["checks"]["hooks"]["antigravity"] is True
    assert any(p["target"] == "hook:.agents/hooks.json" and p["ok"] for p in doc["checks"]["executability"])

    # If hooks.json lacks "exomind" -> detect_installed_hooks returns False
    hooks_path = tmp_path / ".agents" / "hooks.json"
    saved = hooks_path.read_text(encoding="utf-8")
    hooks_path.write_text(json.dumps({"other": {"Stop": []}}, indent=2) + "\n", encoding="utf-8")
    assert detect_installed_hooks(tmp_path)["antigravity"] is False

    # Restore and uninstall with unrelated key -> preserves unrelated key, removes SKILL.md
    hooks_obj = json.loads(saved)
    hooks_obj["unrelated"] = {"PreInvocation": []}
    hooks_path.write_text(json.dumps(hooks_obj, indent=2) + "\n", encoding="utf-8")
    un1 = uninstall_agent_hooks(tmp_path, agent="antigravity")
    assert not (tmp_path / ".agents" / "skills" / "exomind" / "SKILL.md").exists()
    assert hooks_path.exists()
    remaining = json.loads(hooks_path.read_text(encoding="utf-8"))
    assert "exomind" not in remaining
    assert "unrelated" in remaining
    assert any(item["status"] == "cleaned" for item in un1["removed"])
    assert detect_installed_hooks(tmp_path)["antigravity"] is False

    # Re-install without unrelated keys, then uninstall -> deletes hooks.json completely
    hooks_path.unlink()
    install_agent_hooks(tmp_path, agent="antigravity")
    assert detect_installed_hooks(tmp_path)["antigravity"] is True
    un2 = uninstall_agent_hooks(tmp_path, agent="antigravity")
    assert not hooks_path.exists()
    assert not (tmp_path / ".agents" / "skills" / "exomind" / "SKILL.md").exists()
    assert any(item["file"] == str(hooks_path) and item["status"] == "removed" for item in un2["removed"])
    assert detect_installed_hooks(tmp_path)["antigravity"] is False
    assert antigravity_sessions_path(ws) == ws.workspace_dir / ".antigravity_sessions.json"


def test_antigravity_null_cwd_and_corrupt_workspace_fail_open(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    _init_ws(ws_root)

    # 1. {"cwd": null} must fall through to workspacePaths instead of Path("None")
    out_null_cwd: list[str] = []
    rc = exomind_cli_main(
        ["hook", "session-start", "--format", "antigravity"],
        output_fn=out_null_cwd.append,
        stdin_text=json.dumps(
            {
                "conversationId": "conv-null-cwd",
                "cwd": None,
                "workspacePaths": [str(ws_root)],
            }
        ),
    )
    assert rc == 0
    payload = json.loads(out_null_cwd[-1])
    assert "injectSteps" in payload
    assert "Always keep tests deterministic" in payload["injectSteps"][0]["systemMessage"]["systemMessage"]

    # 2. Corrupt active.json / profile.yaml / memory.sqlite fails open in --format antigravity
    corrupt_root = tmp_path / "corrupt_ws"
    corrupt_root.mkdir()
    _init_ws(corrupt_root)
    (corrupt_root / ".exomind" / "active.json").write_text("{corrupt json", encoding="utf-8")

    for action, expected in (
        ("session-start", {}),
        ("post-tool", {}),
        ("stop", {"decision": "stop"}),
    ):
        out_c: list[str] = []
        rc_c = exomind_cli_main(
            ["hook", action, "--format", "antigravity", "--dir", str(corrupt_root)],
            output_fn=out_c.append,
            stdin_text=json.dumps({"conversationId": "conv-corrupt"}),
        )
        assert rc_c == 0
        assert json.loads(out_c[-1]) == expected

    # Also test corrupt profile.yaml when active.json is valid
    corrupt_prof_root = tmp_path / "corrupt_prof"
    corrupt_prof_root.mkdir()
    ws_dir = _init_ws(corrupt_prof_root)
    (ws_dir / "profile.yaml").write_text(":::invalid: [yaml", encoding="utf-8")
    for action, expected in (
        ("session-start", {}),
        ("post-tool", {}),
        ("stop", {"decision": "stop"}),
    ):
        out_p: list[str] = []
        rc_p = exomind_cli_main(
            ["hook", action, "--format", "antigravity", "--dir", str(corrupt_prof_root)],
            output_fn=out_p.append,
            stdin_text=json.dumps({"conversationId": "conv-corrupt-prof"}),
        )
        assert rc_p == 0
        assert json.loads(out_p[-1]) == expected

