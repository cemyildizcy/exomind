"""Tests for ExoMind v0.6.5 installer-aware self-updater and agent update protocol."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from exomind.hooks import install_agent_hooks
from exomind.onboarding import ExoMindProfile, init_exomind_workspace
from exomind.updater import (
    _build_migrate_command,
    _build_upgrade_command,
    detect_package_installer,
    run_update,
)


class _Proc:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _which(available: set[str]):
    return lambda name: f"/bin/{name}" if name in available else None


def test_detect_uv_tool_pipx_and_pip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "prefix", "/home/u/.local/share/uv/tools/exomind")
    with patch("exomind.updater.shutil.which", side_effect=_which({"uv"})):
        assert detect_package_installer() == "uv-tool"
        assert _build_upgrade_command() == ["uv", "tool", "upgrade", "exomind"]

    monkeypatch.setattr(sys, "prefix", "C:\\Users\\u\\pipx\\venvs\\exomind")
    with patch("exomind.updater.shutil.which", side_effect=_which({"pipx"})):
        assert detect_package_installer() == "pipx"
        assert _build_upgrade_command() == ["pipx", "upgrade", "exomind"]

    # uv path but uv missing from PATH -> pip
    monkeypatch.setattr(sys, "prefix", "/home/u/.local/share/uv/tools/exomind")
    with patch("exomind.updater.shutil.which", return_value=None):
        assert detect_package_installer() == "pip"
        assert _build_upgrade_command() == [sys.executable, "-m", "pip", "install", "--upgrade", "exomind"]


def test_migrate_command_prefers_shim_for_uv_and_pipx() -> None:
    root = Path("/tmp/ws")
    with patch("exomind.updater.shutil.which", return_value="/bin/exomind"):
        cmd = _build_migrate_command("uv-tool", root, "proj")
        # v0.7.4: never a PATH shim (could be another install) -> the upgraded env's own interpreter
        assert cmd[:3] == [sys.executable, "-m", "exomind"]
        assert "--migrate-only" in cmd and cmd[-2:] == ["--project", "proj"]
        assert _build_migrate_command("pip", root, None)[:3] == [sys.executable, "-m", "exomind"]
    with patch("exomind.updater.shutil.which", return_value=None):
        assert _build_migrate_command("pipx", root, None)[:3] == [sys.executable, "-m", "exomind"]


def _run_non_editable(tmp_path: Path, procs: list[_Proc], available: set[str], prefix: str):
    if not (tmp_path / ".exomind").exists():
        init_exomind_workspace(tmp_path, ExoMindProfile(language="en", user_name="Dev", project_name="App"))
    fake_body = json.dumps({"info": {"version": "99.0.0"}}).encode("utf-8")

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return None

        def read(self):
            return fake_body

    calls: list[list[str]] = []
    upgrade_calls: list[int] = []

    def _fake_run(cmd, **kw):
        cmd = list(cmd)
        joined = " ".join(cmd)
        if "importlib.metadata" in joined or cmd[-1:] == ["--version"]:
            return _Proc(0, "99.0.0\n")  # v0.7.4: post-upgrade fresh-process version verification
        calls.append(cmd)
        upgrade_calls.append(1)
        return procs[min(len(upgrade_calls) - 1, len(procs) - 1)]

    with (
        patch("urllib.request.urlopen", return_value=_Resp()),
        patch("exomind.updater.is_editable_install", return_value=False),
        patch("exomind.updater.shutil.which", side_effect=_which(available)),
        patch("exomind.updater.subprocess.run", side_effect=_fake_run),
        patch.object(sys, "prefix", prefix),
    ):
        res = run_update(tmp_path, yes=True, no_migrate=True)
    return res, calls


def test_run_update_uses_uv_tool_and_records_installer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXOMIND_NO_UPDATE_CHECK", raising=False)
    res, calls = _run_non_editable(tmp_path, [_Proc()], {"uv"}, "/x/uv/tools/exomind")
    assert res["installer"] == "uv-tool"
    assert res["package_upgraded"] is True
    # v0.7.4: pinned, in place (never --force), keeps the running interpreter
    assert calls == [["uv", "tool", "install", "exomind==99.0.0", "--python", f"{sys.version_info.major}.{sys.version_info.minor}"]]


def test_run_update_uses_pipx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXOMIND_NO_UPDATE_CHECK", raising=False)
    res, calls = _run_non_editable(tmp_path, [_Proc()], {"pipx"}, "/x/pipx/venvs/exomind")
    assert res["installer"] == "pipx"
    assert calls == [["pipx", "runpip", "exomind", "install", "--upgrade", "exomind==99.0.0"]]  # v0.7.4: pinned, in place


def test_run_update_pip_and_uv_pip_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXOMIND_NO_UPDATE_CHECK", raising=False)
    res, calls = _run_non_editable(tmp_path, [_Proc()], set(), "/plain/venv")
    assert res["installer"] == "pip"
    assert calls == [[sys.executable, "-m", "pip", "install", "--upgrade", "exomind==99.0.0"]]  # v0.7.4: pinned

    fail = _Proc(1, "", "/python: No module named pip")
    res2, calls2 = _run_non_editable(tmp_path, [fail, _Proc()], {"uv"}, "/plain/venv")
    assert res2["installer"] == "uv-pip"
    assert res2["package_upgraded"] is True
    assert calls2[1] == ["uv", "pip", "install", "--python", sys.executable, "--upgrade", "exomind==99.0.0"]

    # No uv available -> failure surfaces
    res3, calls3 = _run_non_editable(tmp_path, [fail], set(), "/plain/venv")
    assert res3["status"] == "failed"
    assert len(calls3) == 2  # v0.7.4: pinned attempt + one cache-bypass retry, then a clear failure


@pytest.mark.parametrize("lang", ["en", "tr"])
def test_protocol_templates_teach_update_and_rollback(tmp_path: Path, lang: str) -> None:
    init_exomind_workspace(tmp_path, ExoMindProfile(language=lang, user_name="Dev", project_name="App"))
    install_agent_hooks(tmp_path, agent="all", hermes_home=tmp_path / "hh")
    for rel in ("AGENTS.md", "CLAUDE.md", ".agents/skills/exomind/SKILL.md", ".cursor/rules/exomind.mdc"):
        txt = (tmp_path / rel).read_text(encoding="utf-8")
        assert "`exomind update --yes`" in txt, rel
        assert "`exomind rollback`" in txt, rel
        marker = "Updates & Rollback" if lang == "en" else "Güncelleme ve Geri Alma"
        assert marker in txt, rel
