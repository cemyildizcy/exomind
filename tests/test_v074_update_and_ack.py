"""v0.7.4: verified self-update (U1) and imperative-ack prompts never inject cards (U2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from exomind.cli import main as cli_main
from exomind.onboarding import ExoMindProfile, init_exomind_workspace
from exomind.updater import _build_upgrade_command, run_update


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXOMIND_NO_UPDATE_CHECK", raising=False)
    monkeypatch.delenv("EXOMIND_SESSION_ID", raising=False)


class _Proc:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _is_version_probe(cmd: list[str]) -> bool:
    joined = " ".join(cmd)
    return "importlib.metadata" in joined or cmd[-1:] == ["--version"]


def _which(available: set[str]):
    return lambda name: f"/bin/{name}" if name in available else None


def _update(tmp_path: Path, *, installed_after: list[str], upgrade_procs: list[_Proc], available=frozenset(), prefix="/plain/venv", no_migrate=False):
    if not (tmp_path / ".exomind").exists():
        init_exomind_workspace(tmp_path, ExoMindProfile(language="en", user_name="Dev", project_name="App"))
    body = json.dumps({"info": {"version": "0.9.9"}}).encode("utf-8")

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return None

        def read(self):
            return body

    calls: list[list[str]] = []
    probes = list(installed_after)
    ups = list(upgrade_procs)

    def _run(cmd, **kw):
        cmd = list(cmd)
        calls.append(cmd)
        if _is_version_probe(cmd):
            v = probes.pop(0) if len(probes) > 1 else probes[0]
            return _Proc(0, f"{v}\n")
        if "--migrate-only" in cmd:
            return _Proc(0, "migrated")
        return ups.pop(0) if len(ups) > 1 else ups[0]

    with (
        patch("urllib.request.urlopen", return_value=_Resp()),
        patch("exomind.updater.is_editable_install", return_value=False),
        patch("exomind.updater.shutil.which", side_effect=_which(set(available))),
        patch("exomind.updater.subprocess.run", side_effect=_run),
        patch.object(sys, "prefix", prefix),
    ):
        res = run_update(tmp_path, yes=True, no_migrate=no_migrate)
    return res, calls


def test_u1_pinned_argv_per_installer() -> None:
    assert _build_upgrade_command("pip", target="0.7.4") == [sys.executable, "-m", "pip", "install", "--upgrade", "exomind==0.7.4"]
    assert _build_upgrade_command("pip", target="0.7.4", refresh=True)[-2:] == ["exomind==0.7.4", "--no-cache-dir"]
    py_mm = f"{sys.version_info.major}.{sys.version_info.minor}"
    assert _build_upgrade_command("uv-tool", target="0.7.4") == ["uv", "tool", "install", "exomind==0.7.4", "--python", py_mm]
    assert "--refresh" in _build_upgrade_command("uv-tool", target="0.7.4", refresh=True)
    assert _build_upgrade_command("pipx", target="0.7.4") == ["pipx", "runpip", "exomind", "install", "--upgrade", "exomind==0.7.4"]
    assert "--no-cache-dir" in _build_upgrade_command("pipx", target="0.7.4", refresh=True)
    uvp = _build_upgrade_command("uv-pip", target="0.7.4", refresh=True)
    assert uvp[:3] == ["uv", "pip", "install"] and "exomind==0.7.4" in uvp and "--refresh" in uvp


def test_u1_exit_zero_but_old_version_fails_without_migration(tmp_path: Path) -> None:
    res, calls = _update(tmp_path, installed_after=["0.7.2"], upgrade_procs=[_Proc(0, "Requirement already satisfied")])
    assert res["status"] == "failed"
    assert res["package_upgraded"] is False
    assert "0.7.2" in res["error"] and "0.9.9" in res["error"]
    assert not any("Upgraded" in n for n in res["notes"])
    assert not any("--migrate-only" in c for c in calls)
    upgrades = [c for c in calls if not _is_version_probe(c)]
    assert len(upgrades) == 2  # pinned attempt + one cache-bypass retry
    assert upgrades[0][-1] == "exomind==0.9.9" and upgrades[1][-1] == "--no-cache-dir"


def test_u1_retry_with_cache_bypass_then_verified_success_and_migration(tmp_path: Path) -> None:
    res, calls = _update(
        tmp_path,
        installed_after=["0.7.2", "0.9.9"],
        upgrade_procs=[_Proc(0, "ok"), _Proc(0, "ok")],
    )
    assert res["status"] == "updated", res
    assert res["package_upgraded"] is True
    assert any("Upgraded exomind to 0.9.9" in n and "verified" in n for n in res["notes"])
    mig_idx = next(i for i, c in enumerate(calls) if "--migrate-only" in c)
    last_probe = max(i for i, c in enumerate(calls) if _is_version_probe(c))
    assert last_probe < mig_idx  # migration only after verification


def test_u1_stale_index_no_matching_distribution_retries_with_bypass(tmp_path: Path) -> None:
    stale = _Proc(1, "", "ERROR: No matching distribution found for exomind==0.9.9")
    res, calls = _update(tmp_path, installed_after=["0.9.9"], upgrade_procs=[stale, _Proc(0, "ok")], no_migrate=True)
    assert res["status"] == "updated" or res["package_upgraded"] is True
    assert [c for c in calls if not _is_version_probe(c)][1][-1] == "--no-cache-dir"


def test_u1_windows_locked_exe_gets_clear_message(tmp_path: Path) -> None:
    locked = _Proc(1, "", "ERROR: Could not install packages due to an OSError: [WinError 32] The process cannot access the file because it is being used by another process: 'C:\\Python312\\Scripts\\exomind.exe'")
    res, calls = _update(tmp_path, installed_after=["0.7.2"], upgrade_procs=[locked])
    assert res["status"] == "failed"
    assert "locked" in res["error"].lower() and "close" in res["error"].lower()
    assert not any("--migrate-only" in c for c in calls)


def test_u1_uv_tool_and_pipx_verify_with_running_interpreter(tmp_path: Path) -> None:
    res, calls = _update(tmp_path, installed_after=["0.9.9"], upgrade_procs=[_Proc(0)], available={"uv", "exomind"}, prefix="/x/uv/tools/exomind", no_migrate=True)
    assert res["package_upgraded"] is True, res
    assert calls[0][:4] == ["uv", "tool", "install", "exomind==0.9.9"]
    # gate (a): the probe uses THIS environment's interpreter, never `which exomind` (PATH may differ)
    assert calls[1][:2] == [sys.executable, "-c"] and "importlib.metadata" in calls[1][2]
    res2, calls2 = _update(tmp_path / "p", installed_after=["0.9.9"], upgrade_procs=[_Proc(0)], available={"pipx", "exomind"}, prefix="/x/pipx/venvs/exomind", no_migrate=True)
    assert res2["package_upgraded"] is True
    assert calls2[0] == ["pipx", "runpip", "exomind", "install", "--upgrade", "exomind==0.9.9"]


def test_gate_b1_no_installer_argv_ever_uses_force(tmp_path: Path) -> None:
    for inst in ("pip", "uv-pip", "uv-tool", "pipx"):
        for refresh in (False, True):
            assert "--force" not in _build_upgrade_command(inst, target="0.7.4", refresh=refresh), inst
    for prefix, avail in (("/x/uv/tools/exomind", {"uv"}), ("/x/pipx/venvs/exomind", {"pipx"}), ("/plain/venv", set())):
        _res, calls = _update(tmp_path / prefix.strip("/").replace("/", "_"), installed_after=["0.7.2"], upgrade_procs=[_Proc(0)], available=avail, prefix=prefix, no_migrate=True)
        assert not any("--force" in c for c in calls), calls


def test_gate_b1_uv_tool_receipt_keeps_extras_with_and_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "exomind", extras = ["nlp"] }, { name = "rich", specifier = ">=13" }]\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    cmd = _build_upgrade_command("uv-tool", target="0.7.4")
    assert cmd[3] == "exomind[nlp]==0.7.4"
    assert cmd[cmd.index("--with") + 1] == "rich>=13"
    assert cmd[cmd.index("--python") + 1] == f"{sys.version_info.major}.{sys.version_info.minor}"


def test_gate_b1b_subprocess_output_decoded_as_utf8(tmp_path: Path) -> None:
    seen: list[dict] = []
    real = _update

    def _capture(cmd, **kw):
        seen.append(kw)
        return _Proc(0, "0.9.9\n")

    init_exomind_workspace(tmp_path, ExoMindProfile(language="en", user_name="Dev", project_name="App"))
    from exomind.updater import _upgrade_and_verify

    with patch("exomind.updater.subprocess.run", side_effect=_capture):
        ok, *_ = _upgrade_and_verify("pip", "0.9.9")
    assert ok
    assert seen and all(k.get("encoding") == "utf-8" and k.get("errors") == "replace" for k in seen)
    del real
    from exomind.updater import _LOCKED_EXE_MARKERS

    assert "os error 5" in _LOCKED_EXE_MARKERS and "os error 32" in _LOCKED_EXE_MARKERS


def test_gate_b2_windows_launcher_schedules_detached_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXOMIND_UPDATE_DETACH", "1")
    popen_calls: list[list[str]] = []

    class _P:
        pid = 4242

    def _popen(cmd, **kw):
        popen_calls.append(list(cmd))
        return _P()

    with patch("exomind.updater.subprocess.Popen", side_effect=_popen), patch("exomind.updater._snapshot_current_wheel", return_value=None):
        res, calls = _update(tmp_path, installed_after=["0.7.2"], upgrade_procs=[_Proc(0)])
    assert res["status"] == "scheduled", res
    assert not any("pip" in c and "install" in c for c in calls), "no in-process upgrade while running from the exe"
    # helper runs on the BASE interpreter (uv/pipx may recreate the tool venv incl. its python.exe)
    assert popen_calls and popen_calls[0][1] == "-c"
    assert popen_calls[0][0] in (sys.executable, getattr(sys, "_base_executable", sys.executable))
    cfg = json.loads(popen_calls[0][3])
    assert cfg["python"] == sys.executable  # verification still targets the env being upgraded
    assert cfg["cmds"][0][-1] == "exomind==0.9.9" and cfg["cmds"][1][-1] == "--no-cache-dir"
    assert cfg["rollback"] and not any("--force" == a for c in cfg["cmds"] for a in c)
    assert cfg["target"] == "0.9.9" and cfg["parent_pid"] and cfg["migrate"] and "--migrate-only" in cfg["migrate"]
    assert any("Update scheduled" in n for n in res["notes"])
    compile(popen_calls[0][2], "helper", "exec")


def test_gate_b2_doctor_surfaces_failed_background_update(tmp_path: Path) -> None:
    from exomind.doctor import run_doctor
    from exomind.updater import read_last_update_log, update_log_path

    ws = init_exomind_workspace(tmp_path, ExoMindProfile(language="en", user_name="Dev", project_name="App"))
    update_log_path(tmp_path).write_text(
        json.dumps({"at": "2026-12-21T12:00:00", "event": "finished", "status": "failed", "version": "0.7.2", "error": "LOCKED: close your agents"}) + "\n",
        encoding="utf-8",
    )
    assert read_last_update_log(tmp_path)["status"] == "failed"
    rep_ = run_doctor(ws, tmp_path)
    assert any("Last background update failed" in w for w in rep_["warnings"])


def test_u1_cli_never_prints_upgraded_on_failed_verification(tmp_path: Path) -> None:
    init_exomind_workspace(tmp_path, ExoMindProfile(language="en", user_name="Dev", project_name="App"))
    fake = {"status": "failed", "error": "installed 0.7.2", "notes": [], "package_upgraded": False}
    with patch("exomind.updater.run_update", return_value={**fake, "current_version": "0.7.2", "latest_version": "0.9.9"}):
        out: list[str] = []
        cli_main(["update", "--yes", "--dir", str(tmp_path)], output_fn=out.append)
    assert not any("Upgraded" in o for o in out)


# ---------------------------------------------------------------------------
# U2: "Evet, düzelt" style acks with an imperative verb inject nothing
# ---------------------------------------------------------------------------

_U2_CARDS = (
    "HyperFrames + Three.js video köprüsü: sahne kareleri WebGL ile çizilip FFmpeg'e akıtılıyor; düzeltme gerekirse frame pacing ayarı.",
    "Veritabanı olarak SQLite seçildi; FTS5 indeksi ile hızlı arama yapılıyor.",
    "Rover motor sürücüsü CAN bus 500 kbps kullanıyor.",
)


@pytest.mark.parametrize("prompt", ["Evet, düzelt", "evet düzelt", "tamam yap", "olur devam", "evet, düzelt.", "tamam düzelt şunu", "ok fix it", "yes, do it"])
def test_u2_imperative_acks_inject_nothing(tmp_path: Path, prompt: str) -> None:
    from exomind.hooks import run_user_prompt

    ws = init_exomind_workspace(tmp_path, ExoMindProfile(language="tr", user_name="Cem", project_name="CemOS"))
    for c in _U2_CARDS:
        ws.remember(c, force_semantic=True)
    res = run_user_prompt(ws, prompt=prompt, stdin_payload={"session_id": "u2-" + str(abs(hash(prompt)))})
    assert res["recalled_count"] == 0, res["context_block"]
    assert "HyperFrames" not in res["context_block"]


def test_u2_ack_after_real_topic_reuses_only_fresh_anchor(tmp_path: Path) -> None:
    from exomind.hooks import read_session_state, run_pre_compact, run_user_prompt

    ws = init_exomind_workspace(tmp_path, ExoMindProfile(language="tr", user_name="Cem", project_name="CemOS"))
    for c in _U2_CARDS:
        ws.remember(c, force_semantic=True)
    first = run_user_prompt(ws, prompt="veritabanı seçimini hatırlıyor musun", stdin_payload={"session_id": "u2a"})
    assert "SQLite" in first["context_block"]
    run_pre_compact(ws, stdin_payload={"session_id": "u2a"})  # context reset -> anchor may resurface
    ack = run_user_prompt(ws, prompt="Evet, düzelt", stdin_payload={"session_id": "u2a"})
    assert "HyperFrames" not in ack["context_block"]
    assert ack["recalled_count"] == 0
    assert read_session_state(ws, "u2a")["topic_anchor_ids"], "an ack must not wipe the real topic's anchor"


def test_gate_c_gec_is_not_an_ack_word() -> None:
    from exomind.hooks import extract_substantive_topic_tokens

    assert "gec" in extract_substantive_topic_tokens("toplantıya geç kaldım")
    assert extract_substantive_topic_tokens("evet düzelt") == []
