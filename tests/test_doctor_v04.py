"""Tests for upgraded ExoMind v0.4.0 deep doctor probes, conflict-marker protection, and safe --fix."""

from __future__ import annotations

import json
from pathlib import Path

from exomind.cli import main as cli_main
from exomind.doctor import RULES_OPENING_BUDGET_CAP, run_doctor
from exomind.onboarding import set_profile_value
from exomind.hooks import install_agent_hooks
from exomind.onboarding import ExoMindProfile, init_exomind_workspace
from exomind.updater import migration_lock_path, read_version_state, write_version_state


def _init_ws(tmp_path: Path):
    profile = ExoMindProfile(
        language="en",
        user_name="Alex",
        project_name="DoctorApp",
        rules=["Always use PostgreSQL in production."],
    )
    return init_exomind_workspace(tmp_path, profile)


def test_doctor_live_mcp_and_hook_executability_probes_pass_and_fail(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    install_agent_hooks(tmp_path, agent="claude", mcp=True)

    rep = run_doctor(ws, tmp_path, fix=False)
    assert rep["status"] == "healthy"
    probes = rep["checks"]["executability"]
    targets = {p["target"]: p for p in probes}
    assert "mcp:.mcp.json" in targets
    assert targets["mcp:.mcp.json"]["ok"] is True
    assert "hook:.claude/settings.json" in targets
    assert targets["hook:.claude/settings.json"]["ok"] is True

    # Break .mcp.json executable path -> probe fails, doctor --fix re-wires it safely
    (tmp_path / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"exomind": {"command": "/bad/missing/python", "args": ["-m", "exomind", "mcp"]}}}),
        encoding="utf-8",
    )
    rep_broken = run_doctor(ws, tmp_path, fix=False)
    assert rep_broken["status"] == "fail"
    assert any(not p["ok"] and p["target"] == "mcp:.mcp.json" for p in rep_broken["checks"]["executability"])

    rep_fixed = run_doctor(ws, tmp_path, fix=True)
    assert rep_fixed["status"] == "healthy"
    assert all(p["ok"] for p in rep_fixed["checks"]["executability"])


def test_doctor_detects_schema_drift_and_migration_in_progress(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    state = read_version_state(tmp_path)
    state["schema_version"] = 1
    write_version_state(tmp_path, state)

    rep_drift = run_doctor(ws, tmp_path)
    assert rep_drift["status"] == "warnings"
    assert rep_drift["checks"]["version"]["up_to_date"] is False
    assert any("schema v1" in w for w in rep_drift["warnings"])

    state["migration_in_progress"] = True
    write_version_state(tmp_path, state)
    rep_mig = run_doctor(ws, tmp_path)
    assert rep_mig["status"] == "fail"
    assert rep_mig["checks"]["version"]["migration_in_progress"] is True
    assert any("rollback" in r for r in rep_mig["recommendations"])


def test_doctor_detects_conflict_markers_and_refuses_to_overwrite_on_fix(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    conflict_content = (
        "# Invariant Rules\n\n"
        "<<<<<<< HEAD\n"
        "- Always use PostgreSQL in production.\n"
        "=======\n"
        "- Always use MySQL in production.\n"
        ">>>>>>> feature\n"
    )
    ws.rules_path.write_text(conflict_content, encoding="utf-8")

    rep = run_doctor(ws, tmp_path, fix=False)
    assert rep["status"] == "fail"
    markers = rep["checks"]["locks_and_corruption"]["conflict_markers"]
    assert len(markers) == 1
    assert markers[0]["marker"] == "<<<<<<<"

    # --fix MUST NOT overwrite the file containing Git conflict markers
    rep_fix = run_doctor(ws, tmp_path, fix=True)
    assert ws.rules_path.read_text(encoding="utf-8") == conflict_content
    assert rep_fix["status"] == "fail"


def test_doctor_cleans_stale_migration_lock_on_fix(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    lpath = migration_lock_path(tmp_path)
    lpath.write_text(
        json.dumps({"pid": 99999999, "started_at_utc": "2020-01-01T00:00:00Z"}),
        encoding="utf-8",
    )

    rep = run_doctor(ws, tmp_path, fix=False)
    assert rep["status"] == "fail"
    assert rep["checks"]["locks_and_corruption"]["migration_lock"]["stale"] is True

    rep_fixed = run_doctor(ws, tmp_path, fix=True)
    assert not lpath.exists()
    assert rep_fixed["status"] == "healthy"


def test_doctor_rule_lane_unlimited_by_default_and_warns_when_configured_lane_clips(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    # Add verbose rules exceeding the legacy 250-token cap
    for i in range(18):
        ws.remember(
            f"Rule {i}: Always validate incoming webhook signatures, enforce strict schema typing, "
            f"log structured telemetry with correlation IDs, and reject malformed payloads immediately.",
            force_rule=True,
        )

    # v0.7.0: product rule lane is unlimited by default -> every rule is injected in full, no clipping
    rep = run_doctor(ws, tmp_path)
    hyg = rep["checks"]["hygiene"]
    assert RULES_OPENING_BUDGET_CAP is None
    assert hyg["rules_budget_cap"] is None
    assert hyg["rules_tokens"] > 250
    assert hyg["rules_clipped"] is False
    assert hyg["rules_shown_in_full"] == hyg["rules_total"] >= 18
    assert not any("Rule lane" in w for w in rep["warnings"])

    # An explicitly configured lane that is too small is reported (with the overflow count)
    set_profile_value(ws.profile, "rule_lane_tokens", 250)
    rep = run_doctor(ws, tmp_path)
    hyg = rep["checks"]["hygiene"]
    assert hyg["rules_budget_cap"] == 250
    assert hyg["rules_clipped"] is True
    assert any("Rule lane (<=250 tok" in w for w in rep["warnings"])

    # CLI doctor human output includes new fields
    out: list[str] = []
    rc = cli_main(["doctor", "--dir", str(tmp_path)], output_fn=out.append)
    assert rc == 0
    joined = "\n".join(out)
    assert "Schema/Version:" in joined
    assert "Live Probes:" in joined


def test_doctor_corrupt_json_yaml_and_multi_agent_probes(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    install_agent_hooks(tmp_path, agent="all", mcp=True)

    rep_all = run_doctor(ws, tmp_path)
    probe_targets = {p["target"] for p in rep_all["checks"]["executability"]}
    assert "mcp:.mcp.json" in probe_targets
    assert "mcp:.cursor/mcp.json" in probe_targets
    assert "mcp:.codex/config.toml" in probe_targets
    assert "hook:.claude/settings.json" in probe_targets
    assert "hook:.opencode/plugins/exomind.js" in probe_targets
    assert "hook:.hermes/exomind-hooks.yaml" in probe_targets
    assert all(p["ok"] for p in rep_all["checks"]["executability"])

    # Corrupt .mcp.json -> detected by locks_and_corruption
    (tmp_path / ".mcp.json").write_text("{not valid json", encoding="utf-8")
    rep_bad = run_doctor(ws, tmp_path)
    assert rep_bad["status"] == "fail"
    assert any(c["file"] == ".mcp.json" for c in rep_bad["checks"]["locks_and_corruption"]["corrupt_files"])

    # Missing version.json initialized by doctor --fix
    from exomind.updater import version_file_path

    (tmp_path / ".mcp.json").unlink()
    version_file_path(tmp_path).unlink()
    rep_init_ver = run_doctor(ws, tmp_path, fix=True)
    assert version_file_path(tmp_path).exists()
    assert rep_init_ver["checks"]["version"]["up_to_date"] is True

