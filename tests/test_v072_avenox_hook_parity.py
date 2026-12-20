"""v0.7.2 AvenoxBeyin v3.29.0 8-pillar hook parity + global bridge test suite."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from exomind.bridge import (
    global_gemini_md_path,
    global_hook_path,
    global_opencode_plugin_path,
    global_opencode_settings_path,
    inspect_global_bridge,
    install_bridge,
    is_vault_or_local_exomind,
    refused_project_root,
    run_bridge_event,
    uninstall_bridge,
)
from exomind.cli import main as cli_main
from exomind.continuity import upsert_last_session_card, upsert_thread
from exomind.doctor import run_doctor
from exomind.hooks import (
    _hermes_plugin_files,
    consume_antigravity_notice,
    detect_antigravity_latest_checkpoint_step,
    install_agent_hooks,
    is_antigravity_nonhuman_turn,
    is_continuity_query,
    is_optout_prompt,
    is_reference_only_prompt,
    is_topicless_prompt,
    parse_hook_stdin,
    queue_antigravity_notice,
    read_recent_missing_receipts_count,
    read_session_state,
    run_post_tool,
    run_session_end,
    run_session_start,
    run_stop,
    run_user_prompt,
    sanitize_hook_output,
    strip_voice_note,
)
from exomind.onboarding import ExoMindProfile, init_exomind_workspace, load_active_workspace
from exomind.shell_edits import antigravity_arg, detect_shell_markdown_edit


@pytest.fixture(autouse=True)
def _no_update_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXOMIND_NO_UPDATE_CHECK", "1")
    monkeypatch.delenv("EXOMIND_NO_RECEIPT_REMINDER", raising=False)
    monkeypatch.delenv("EXOMIND_RECEIPT_REMINDER", raising=False)


def _ws(root: Path, *, lang: str = "tr", project: str = "CemYildiz"):
    return init_exomind_workspace(
        root,
        ExoMindProfile(language=lang, user_name="Cem", project_name=project),
    )


# ---------------------------------------------------------------------------
# Pillar 1: Strict prompt gating, continuity routing, topicless/deictic, overlap
# ---------------------------------------------------------------------------


def test_pillar1_session_start_empty_query_skips_random_recall(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    ws.remember("Rover motor driver uses CAN bus at 500 kbps.", force_semantic=True)
    ws.remember("Dil Sinavlari IELTS speaking rubric note.", force_semantic=True)
    res = run_session_start(ws, budget=1000)
    assert res["recalled_count"] == 0
    assert "Top MCDM-Recalled Memory" not in res["context_block"]
    assert "500 kbps" not in res["context_block"]


def test_pillar1_continuity_and_topicless_regression_limiti_fulledim(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    ws.remember("Rover otonom surus CAN bus motor limitleri 24V.", force_semantic=True)
    ws.remember("Dil Sinavlari YDS kelime calismasi devam plani.", force_semantic=True)
    (tmp_path / "Rover.md").write_text("# Rover\n\nMotor akim limiti ve devam plani.\n", encoding="utf-8")
    (tmp_path / "Dil-Sinavlari.md").write_text("# Dil Sinavlari\n\nCalisma devam plani.\n", encoding="utf-8")
    upsert_last_session_card(ws, "ExoMind v0.7.2 hook parity plani hazirlandi.", tag="parity", session_id="s-cont-1")
    upsert_thread(ws, "ExoMind Hook Parity", "8 pillar uygulanıyor", status="open")

    # Exact regression: "kaldıgın yerden devam et limiti fulledim" -> continuity-routed, 0 random cards/vault notes!
    assert is_continuity_query("kaldıgın yerden devam et limiti fulledim") is True
    assert is_continuity_query("nerede kaldık?") is True
    assert is_continuity_query("where did we leave off?") is True
    assert is_continuity_query("kargo nerede kaldı?") is False
    assert is_continuity_query("kaldıkları otel hangisi?") is False

    res = run_user_prompt(ws, prompt="kaldıgın yerden devam et limiti fulledim", stdin_payload={"session_id": "s-c"})
    assert res["recalled_count"] == 0
    assert res.get("continuity_routed") is True
    assert "Latest Session Handoff" in res["context_block"]
    assert "Active Threads" in res["context_block"]
    assert "Rover" not in res["context_block"]
    assert "Dil-Sinavlari" not in res["context_block"]

    # Pure topicless / meta-control prompt -> 0 cards, 0 vault notes
    assert is_topicless_prompt("tamam kanka simdi devam et limiti fulledim") is True
    res_t = run_user_prompt(ws, prompt="tamam kanka simdi devam et limiti fulledim", stdin_payload={"session_id": "s-c"})
    assert res_t["triggered"] is False
    assert res_t["recalled_count"] == 0

    # Deictic reference-only vs acronyms/literal nouns
    assert is_reference_only_prompt("bunu yap") is True
    assert is_reference_only_prompt("şuna bak") is True
    assert is_reference_only_prompt("onu biraz aç") is True
    assert is_reference_only_prompt("bunu da uygula") is True
    assert is_reference_only_prompt("ONU cihazini kontrol et") is False
    assert is_reference_only_prompt("Sunu hazirla") is False

    res_ref = run_user_prompt(ws, prompt="bunu da uygula", stdin_payload={"session_id": "s-c"})
    assert res_ref["recalled_count"] == 0
    assert res_ref.get("abstain_reason") == "reference_only"


def test_pillar1_lexical_overlap_identifiers_optout_voice_and_sanitize(tmp_path: Path) -> None:
    ws = _ws(tmp_path, lang="en")
    ws.remember("ADR-0007 specifies PostgreSQL advisory locks on port 5432 for billing worker.", force_semantic=True)
    ws.remember("Coffee beans from Ethiopia roasted on Monday.", force_semantic=True)

    # Single accidental word overlap in multi-word unrelated query does not pass MIN_SHARED=2
    r_noise = run_user_prompt(
        ws,
        prompt="Explain Monday deployment checklist for frontend typography.",
        stdin_payload={"session_id": "ov-1"},
    )
    assert "Ethiopia" not in r_noise["context_block"]

    # Exact hyphenated identifier passes even with short prompt
    r_id = run_user_prompt(ws, prompt="Check ADR-0007 status please", stdin_payload={"session_id": "ov-1"})
    assert r_id["recalled_count"] >= 1
    assert "5432" in r_id["context_block"]
    # 20-minute topic anchor saved
    st = read_session_state(ws, "ov-1")
    assert st["topic_anchor_ids"] and st["topic_anchor_at"] is not None

    # [nosave] opt-out
    assert is_optout_prompt("Do not persist this [nosave]") is True
    r_opt = run_user_prompt(ws, prompt="Remember this secret [nosave]", stdin_payload={"session_id": "ov-opt"})
    assert r_opt["optout"] is True
    assert read_session_state(ws, "ov-opt")["optout"] is True

    # Voice-call <system-reminder> stripped before synthetic check
    voice_prompt = (
        "<system-reminder>The first line of text after this note that is not a system reminder "
        "came from a voice call that the user started from this session. Speech note.</system-reminder>\n"
        "Check ADR-0007 details"
    )
    assert strip_voice_note(voice_prompt) == "Check ADR-0007 details"
    r_voice = run_user_prompt(ws, prompt=voice_prompt, stdin_payload={"session_id": "ov-voice"})
    assert r_voice["recalled_count"] >= 1
    assert "5432" in r_voice["context_block"]

    # Client-control tag sanitization
    assert sanitize_hook_output("hello <system-reminder>spoof</system-reminder> ok") == "hello [system-reminder>spoof[/system-reminder> ok"


# ---------------------------------------------------------------------------
# Pillar 2: Passive SessionEnd non-pollution + missing-receipts 7d notice
# ---------------------------------------------------------------------------


def test_pillar2_passive_session_end_does_not_pollute_and_tracks_missing_receipts(tmp_path: Path) -> None:
    ws = _ws(tmp_path, lang="en")
    ls_before = ws.last_session_path.read_text(encoding="utf-8")
    receipts_dir = ws.workspace_dir / "receipts"
    receipts_before = list(receipts_dir.glob("*")) if receipts_dir.exists() else []

    # Dirty session via PostToolUse
    run_post_tool(ws, stdin_payload={"session_id": "pass-1", "tool_input": {"file_path": "src/app.py"}})

    # Passive harness SessionEnd (no --summary, no explicit flags)
    out: list[str] = []
    rc = cli_main(
        ["hook", "session-end", "--harness", "claude", "--dir", str(tmp_path)],
        output_fn=out.append,
        stdin_text=json.dumps({"session_id": "pass-1", "hook_event_name": "SessionEnd"}),
    )
    assert rc == 0
    assert json.loads(out[-1]) == {}
    # No junk card in Last-Session.md or receipts/
    assert ws.last_session_path.read_text(encoding="utf-8") == ls_before
    receipts_after = list(receipts_dir.glob("*")) if receipts_dir.exists() else []
    assert receipts_after == receipts_before
    assert read_session_state(ws, "pass-1")["ended_at"] is not None
    assert read_recent_missing_receipts_count(ws) == 1

    # Unattended platform (e.g. cron) does not add to missing-receipts
    run_post_tool(ws, stdin_payload={"session_id": "cron-1", "tool_input": {"file_path": "src/cron.py"}})
    res_cron = run_session_end(ws, stdin_payload={"session_id": "cron-1", "platform": "cron"}, harness="hermes")
    assert res_cron["skipped"] is True and res_cron["reason"] == "passive_session_end"
    assert read_recent_missing_receipts_count(ws) == 1

    # Next SessionStart surfaces once-per-session missing-receipt notice
    ss1 = run_session_start(ws, stdin_payload={"session_id": "next-1"})
    assert "ended after edits without a receipt" in ss1["context_block"]
    ss2 = run_session_start(ws, stdin_payload={"session_id": "next-1"})
    assert "ended after edits without a receipt" not in ss2["context_block"]


# ---------------------------------------------------------------------------
# Pillar 3: Antigravity deferred notices, step-indexed nonhuman & checkpoint, own card
# ---------------------------------------------------------------------------


def test_pillar3_antigravity_deferred_notice_fast_exit_step_index_and_own_card(tmp_path: Path) -> None:
    ws = _ws(tmp_path, lang="en")
    ws.remember("Always use pathlib in python files.", force_rule=True, paths="src/**/*.py")

    # 1. PostToolUse queues path-scoped rule into antigravity-notices/ and returns {}
    out_pt: list[str] = []
    assert (
        cli_main(
            ["hook", "post-tool", "--harness", "antigravity", "--dir", str(tmp_path)],
            output_fn=out_pt.append,
            stdin_text=json.dumps({"conversationId": "ag-n1", "tool_input": {"file_path": "src/main.py"}}),
        )
        == 0
    )
    assert json.loads(out_pt[-1]) == {}

    # 2. Mid-turn PreInvocation (invocationNum=1) consumes and delivers the queued notice!
    out_mid: list[str] = []
    assert (
        cli_main(
            ["hook", "pre-invocation", "--harness", "antigravity", "--dir", str(tmp_path)],
            output_fn=out_mid.append,
            stdin_text=json.dumps({"conversationId": "ag-n1", "invocationNum": 1, "lastUserInput": "hi"}),
        )
        == 0
    )
    msg_mid = json.loads(out_mid[-1])["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "Always use pathlib in python files." in msg_mid

    # 3. Subsequent mid-turn PreInvocation with no notice fast-exits BEFORE load_active_workspace!
    with patch("exomind.onboarding.load_active_workspace", side_effect=AssertionError("must fast-exit")):
        out_fast: list[str] = []
        assert (
            cli_main(
                ["hook", "pre-invocation", "--harness", "antigravity", "--dir", str(tmp_path)],
                output_fn=out_fast.append,
                stdin_text=json.dumps({"conversationId": "ag-n1", "invocationNum": 2, "lastUserInput": "hi"}),
            )
            == 0
        )
        assert json.loads(out_fast[-1]) == {}

    # 4. Step-indexed nonhuman turn & checkpoint step_index
    tr_path = tmp_path / "ag_steps.jsonl"
    tr_path.write_text(
        "\n".join(
            [
                json.dumps({"step_index": 0, "type": "CORTEX_STEP_TYPE_USER_INPUT"}),
                json.dumps({"step_index": 1, "type": "CORTEX_STEP_TYPE_PLANNER_RESPONSE"}),
                json.dumps({"step_index": 2, "type": "CORTEX_STEP_TYPE_CHECKPOINT", "source": "SYSTEM"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert is_antigravity_nonhuman_turn(
        {"initialNumSteps": 2, "lastUserInput": "ok", "transcriptPath": str(tr_path)},
        event="PreInvocation",
    ) is True
    assert detect_antigravity_latest_checkpoint_step({"transcriptPath": str(tr_path)}) == 2

    # 5. Post-compaction own handoff card recovery
    upsert_last_session_card(ws, "My own session work step 42", tag="mine", session_id="ownsess1111")
    upsert_last_session_card(ws, "Other parallel session work", tag="other", session_id="othersess22")
    ss_cmp = run_session_start(ws, stdin_payload={"session_id": "ownsess1111", "source": "compact"})
    assert "This session's own handoff card" in ss_cmp["context_block"]
    assert "My own session work step 42" in ss_cmp["context_block"]


# ---------------------------------------------------------------------------
# Pillar 4: Shell edit detection at Stop + receipt closes gate + deferred context mode
# ---------------------------------------------------------------------------


def test_pillar4_shell_edit_detection_receipt_close_and_deferred_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _ws(tmp_path, lang="en")
    note = tmp_path / "docs" / "notes.md"
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text("# Notes\nupdated via shell\n", encoding="utf-8")
    now = time.time()
    os.utime(note, (now, now))
    t_start = datetime.fromtimestamp(now - 1.0, tz=timezone.utc).isoformat()
    t_end = datetime.fromtimestamp(now + 1.0, tz=timezone.utc).isoformat()

    # Claude JSONL transcript with Bash write
    tr_claude = tmp_path / "claude_tr.jsonl"
    tr_claude.write_text(
        "\n".join(
            [
                json.dumps({"type": "user", "timestamp": t_start, "message": {"content": "update docs"}}),
                json.dumps(
                    {
                        "type": "assistant",
                        "timestamp": t_start,
                        "cwd": str(tmp_path),
                        "message": {
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": "tu_1",
                                    "name": "Bash",
                                    "input": {"command": 'echo hi >> "docs/notes.md"'},
                                }
                            ]
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "user",
                        "timestamp": t_end,
                        "message": {"content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "ok"}]},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    hit = detect_shell_markdown_edit({"transcript_path": str(tr_claude), "cwd": str(tmp_path)}, ws, harness="claude")
    assert hit is not None and "docs/notes.md" in hit["files"]

    # Antigravity JSON-quoted + truncated arg decoding
    assert antigravity_arg('"echo x >> docs/notes.md"') == "echo x >> docs/notes.md"
    assert antigravity_arg('"echo x >> docs/notes.md tail<truncated 120 bytes>', prefix=True) == "echo x >> docs/notes.md "

    # Stop triggers via shell edit detection and includes --session-id
    stop_res = run_stop(
        ws,
        stdin_payload={"session_id": "sh-1", "transcript_path": str(tr_claude), "cwd": str(tmp_path)},
        harness="claude",
    )
    assert stop_res["decision"] == "block"
    assert "--session-id sh-1" in stop_res["gate_reason"]

    # `exomind receipt` closes the Stop gate
    assert (
        cli_main(
            ["receipt", "--dir", str(tmp_path), "--session-id", "sh-1", "--summary", "Updated docs/notes.md"],
            output_fn=lambda _: None,
        )
        == 0
    )
    assert read_session_state(ws, "sh-1")["dirty_since"] is None

    # Deferred context mode (`EXOMIND_RECEIPT_REMINDER=context`) on Claude
    monkeypatch.setenv("EXOMIND_RECEIPT_REMINDER", "context")
    run_post_tool(ws, stdin_payload={"session_id": "def-1", "tool_input": {"file_path": "docs/notes.md"}})
    st_def = run_stop(ws, stdin_payload={"session_id": "def-1"}, harness="claude")
    assert st_def["decision"] == "allow"
    up_def = run_user_prompt(ws, prompt="ok", stdin_payload={"session_id": "def-1"})
    assert up_def["triggered"] is True
    assert "Reminder from the previous turn:" in up_def["context_block"]


# ---------------------------------------------------------------------------
# Pillar 5: Project-scoped rules ([kapsam: <proje>] + project Kurallar.md)
# ---------------------------------------------------------------------------


def test_pillar5_project_scoped_rules_and_kurallar_md(tmp_path: Path) -> None:
    ws = _ws(tmp_path, lang="tr")
    ws.remember("Genel kural: her zaman UTF-8 kullan.", force_rule=True)
    ws.remember("[kapsam: Rover] Motor hiz limitini 1.5 m/s altinda tut.", force_rule=True)
    ws.remember("[kapsam: Mimmico] Reklam kancasini ilk 2 saniyede ver.", force_rule=True)
    rover_dir = tmp_path / "🏰 300-Projects" / "Rover"
    rover_dir.mkdir(parents=True, exist_ok=True)
    (rover_dir / "Kurallar.md").write_text("# Rover Kurallari\n- CAN bus 500 kbps sabit.\n", encoding="utf-8")

    # SessionStart without Rover context filters out both Rover and Mimmico scoped rules
    ss_gen = run_session_start(ws, stdin_payload={"session_id": "p5-1"})
    assert "her zaman UTF-8" in ss_gen["context_block"]
    assert "Motor hiz limitini" not in ss_gen["context_block"]
    assert "Reklam kancasini" not in ss_gen["context_block"]

    # UserPromptSubmit naming Rover delivers [kapsam: Rover] + Kurallar.md once per session
    up1 = run_user_prompt(ws, prompt="Rover CAN bus testini kontrol edelim", stdin_payload={"session_id": "p5-1"})
    assert "Motor hiz limitini" in up1["context_block"]
    assert "CAN bus 500 kbps sabit" in up1["context_block"]
    assert "Reklam kancasini" not in up1["context_block"]

    # Second prompt mentioning Rover does NOT re-deliver the same scoped rules
    up2 = run_user_prompt(ws, prompt="Rover sensor kalibrasyonu nasil?", stdin_payload={"session_id": "p5-1"})
    assert "Motor hiz limitini" not in up2["context_block"]


# ---------------------------------------------------------------------------
# Pillar 6 & 7: PostToolUse hygiene, OpenCode 2.x, Hermes, Windows timeouts, BOM
# ---------------------------------------------------------------------------


def test_pillar6_and_7_post_tool_hygiene_opencode2_hermes_and_bom(tmp_path: Path) -> None:
    ws = _ws(tmp_path, lang="en")
    for idx in range(7):
        upsert_last_session_card(ws, f"Session summary {idx} " + ("x" * 600), tag=f"t{idx}", session_id=f"s{idx:04d}")

    pt = run_post_tool(ws, stdin_payload={"session_id": "hyg-1", "tool_input": {"file_path": str(ws.last_session_path)}})
    assert pt["hygiene_notice"] and "Memory hygiene:" in pt["context_block"]

    # OpenCode receives PostToolUse additionalContext when non-empty, {} when empty
    out_oc: list[str] = []
    assert (
        cli_main(
            ["hook", "post-tool", "--harness", "opencode", "--dir", str(tmp_path)],
            output_fn=out_oc.append,
            stdin_text=json.dumps({"session_id": "hyg-oc", "tool_input": {"file_path": str(ws.last_session_path)}}),
        )
        == 0
    )
    assert "Memory hygiene:" in json.loads(out_oc[-1])["hookSpecificOutput"]["additionalContext"]

    # UTF-8 BOM stdin tolerance
    assert parse_hook_stdin('\ufeff{"session_id": "bom-1"}') == {"session_id": "bom-1"}

    # OpenCode 1.x + 2.x plugin syntax & no literal session.idle
    install_agent_hooks(tmp_path, agent="all")
    oc_js = (tmp_path / ".opencode" / "plugins" / "exomind.js").read_text(encoding="utf-8")
    assert "async function setup(ctx)" in oc_js
    assert 'export default { id: "exomind", server: ExoMindPlugin, setup };' in oc_js
    assert "session.idle" not in oc_js
    node_bin = shutil.which("node")
    if node_bin is not None:
        proc = subprocess.run([node_bin, "--check", str(tmp_path / ".opencode" / "plugins" / "exomind.js")], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr

    # Hermes plugin carries platform + 15-turn reminder + Windows timeout
    _yaml, py_src = _hermes_plugin_files("cemyildiz")
    assert "REMINDER_EVERY = 15" in py_src
    assert 'HOOK_TIMEOUT = 20 if os.name == "nt" else 6' in py_src
    assert "UNATTENDED_PLATFORMS" in py_src


# ---------------------------------------------------------------------------
# Pillar 8: Global Lifecycle Bridge (install, backup, root guards, run, doctor, uninstall)
# ---------------------------------------------------------------------------


def test_pillar8_global_bridge_lifecycle_and_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    projects = fake_home / "Projects"
    vault = projects / "CemYildizOS"
    ext_repo = projects / "my-app"
    local_exo_repo = projects / "has-local-exomind"
    for d in (vault, ext_repo / ".git", local_exo_repo / ".exomind"):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))

    ws = _ws(vault, lang="en", project="MainVault")
    ws.remember("Always write deterministic unit tests.", force_rule=True)
    ws.remember("[kapsam: my-app] Keep REST endpoints backwards compatible.", force_rule=True)
    ws.remember("[kapsam: other-proj] Unrelated rule should stay hidden.", force_rule=True)
    upsert_thread(ws, "Private Vault Thread", "Must never leak into external repo bootstrap", status="open")

    # Root guard: refuse home & vault itself, ALLOW vault.parent (Projects/)!
    assert refused_project_root(fake_home, vault, home=fake_home) is not None
    assert refused_project_root(vault, vault, home=fake_home) is not None
    assert refused_project_root(projects, vault, home=fake_home) is None
    assert is_vault_or_local_exomind(vault, vault) is True
    assert is_vault_or_local_exomind(local_exo_repo, vault) is True
    assert is_vault_or_local_exomind(ext_repo, vault) is False

    # Pre-seed ~/.claude/settings.json with user keys (modelSettings) -> must be preserved + backed up
    claude_settings = global_hook_path("claude", home=fake_home)
    claude_settings.parent.mkdir(parents=True, exist_ok=True)
    claude_settings.write_text(json.dumps({"modelSettings": {"effort": "high"}}) + "\n", encoding="utf-8")

    inst = install_bridge(vault, [projects], agents=("all",), project_slug=ws.dialogue_id, home=fake_home)
    assert inst["status"] == "installed" and len(inst["installed"]) == 4
    # Backup created and user keys preserved
    assert (claude_settings.parent / "settings.json.bak").is_file()
    claude_data = json.loads(claude_settings.read_text(encoding="utf-8"))
    assert claude_data["modelSettings"] == {"effort": "high"}
    assert "SessionStart" in claude_data["hooks"]
    # GEMINI.md pointer has no vault path
    gemini_txt = global_gemini_md_path(home=fake_home).read_text(encoding="utf-8")
    assert "<!-- exomind-bridge:start -->" in gemini_txt
    assert str(vault) not in gemini_txt
    # OpenCode bridge plugin syntax check
    oc_bridge_js = global_opencode_plugin_path(home=fake_home)
    assert oc_bridge_js.is_file() and global_opencode_settings_path(home=fake_home).is_file()
    node_bin = shutil.which("node")
    if node_bin is not None:
        proc = subprocess.run([node_bin, "--check", str(oc_bridge_js)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr

    # Bridge stays silent inside vault and inside local-.exomind repo
    assert run_bridge_event(
        vault=vault, harness="claude", project_roots=[projects],
        raw_stdin=json.dumps({"hook_event_name": "SessionStart", "session_id": "s1", "cwd": str(vault)}),
    ) == "{}"
    assert run_bridge_event(
        vault=vault, harness="claude", project_roots=[projects],
        raw_stdin=json.dumps({"hook_event_name": "SessionStart", "session_id": "s1", "cwd": str(local_exo_repo)}),
    ) == "{}"

    # Antigravity fast-exit BEFORE workspace load
    with patch("exomind.onboarding.load_active_workspace", side_effect=AssertionError("must fast-exit")):
        assert run_bridge_event(
            vault=vault, harness="antigravity", project_roots=[projects], native_event="PreInvocation",
            raw_stdin=json.dumps({"conversationId": "c1", "invocationNum": 1, "workspacePaths": [str(ext_repo)]}),
        ) == "{}"
        assert run_bridge_event(
            vault=vault, harness="antigravity", project_roots=[projects], native_event="Stop",
            raw_stdin=json.dumps({"conversationId": "c1", "fullyIdle": False, "workspacePaths": [str(ext_repo)]}),
        ) == '{"decision":"stop"}'

    # Eligible external repo SessionStart -> bounded ExoMind Bridge bootstrap (no vault Threads leak!)
    out_start = json.loads(
        run_bridge_event(
            vault=vault, harness="claude", project_roots=[projects], project_slug=ws.dialogue_id,
            raw_stdin=json.dumps({"hook_event_name": "SessionStart", "session_id": "ext-1", "cwd": str(ext_repo)}),
        )
    )
    ctx = out_start["hookSpecificOutput"]["additionalContext"]
    assert "ExoMind Bridge" in ctx
    assert "Always write deterministic unit tests." in ctx
    assert "Keep REST endpoints backwards compatible." in ctx
    assert "Unrelated rule should stay hidden." not in ctx
    assert "Private Vault Thread" not in ctx

    # External PostToolUse + Stop -> one-shot block reminder
    run_bridge_event(
        vault=vault, harness="claude", project_roots=[projects], project_slug=ws.dialogue_id,
        raw_stdin=json.dumps({"hook_event_name": "PostToolUse", "session_id": "ext-1", "cwd": str(ext_repo)}),
    )
    out_stop1 = json.loads(
        run_bridge_event(
            vault=vault, harness="claude", project_roots=[projects], project_slug=ws.dialogue_id,
            raw_stdin=json.dumps({"hook_event_name": "Stop", "session_id": "ext-1", "cwd": str(ext_repo)}),
        )
    )
    assert out_stop1["decision"] == "block" and "ExoMind Bridge Stop Gate" in out_stop1["reason"]
    out_stop2 = json.loads(
        run_bridge_event(
            vault=vault, harness="claude", project_roots=[projects], project_slug=ws.dialogue_id,
            raw_stdin=json.dumps({"hook_event_name": "Stop", "session_id": "ext-1", "cwd": str(ext_repo)}),
        )
    )
    assert out_stop2 == {}

    # Doctor read-only health check reports global_bridge ok with 0 warnings
    st_bridge = inspect_global_bridge(vault=vault, home=fake_home)
    assert st_bridge["status"] == "ok"
    doc = run_doctor(ws, vault)
    assert "global_bridge" in doc["checks"]

    # Clean uninstall preserves user keys
    un = uninstall_bridge(agents=("all",), home=fake_home)
    assert un["status"] == "uninstalled"
    claude_after = json.loads(claude_settings.read_text(encoding="utf-8"))
    assert claude_after["modelSettings"] == {"effort": "high"}
    assert "hooks" not in claude_after
    assert inspect_global_bridge(vault=vault, home=fake_home)["status"] == "absent"
