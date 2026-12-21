"""v1.0.1: a migration without `exomind` on PATH must not write machine paths into configs synced by Git."""

from __future__ import annotations

from pathlib import Path

import pytest

import exomind.hooks as hooks
from exomind.hooks import install_agent_hooks
from exomind.onboarding import ExoMindProfile, init_exomind_workspace
from exomind.updater import migrate_workspace

FILES = (
    ".claude/settings.json",
    ".codex/hooks.json",
    ".codex/config.toml",
    ".agents/hooks.json",
    ".hermes/exomind-hooks.yaml",
    ".mcp.json",
    ".cursor/mcp.json",
)


def _install(root: Path, monkeypatch: pytest.MonkeyPatch, *, on_path: bool) -> None:
    init_exomind_workspace(root, ExoMindProfile(project_name="sync", project_slug="sync"))
    _set_path(monkeypatch, on_path)
    install_agent_hooks(root, agent="all", mcp=True, hermes_home=root / "hermes-home")


def _set_path(monkeypatch: pytest.MonkeyPatch, on_path: bool) -> None:
    monkeypatch.setattr(hooks.shutil, "which", lambda name, *a, **k: "/usr/bin/exomind" if on_path else None)


def _texts(root: Path) -> dict[str, str]:
    return {rel: (root / rel).read_text(encoding="utf-8") for rel in FILES}


@pytest.fixture(autouse=True)
def _home(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    home = str(tmp_path_factory.mktemp("home"))
    for var in ("HOME", "USERPROFILE", "HERMES_HOME"):
        monkeypatch.setenv(var, home)


def test_migration_keeps_portable_commands_when_exomind_is_not_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(tmp_path, monkeypatch, on_path=True)
    before = _texts(tmp_path)
    assert all("-m exomind" not in t and '"-m"' not in t for t in before.values())
    _set_path(monkeypatch, False)
    migrate_workspace(tmp_path)
    assert _texts(tmp_path) == before


def test_migration_still_refreshes_absolute_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install(tmp_path, monkeypatch, on_path=False)
    old = "/old/venv/bin/python"
    import json
    import sys

    current = json.dumps(json.loads((tmp_path / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]["exomind"]["command"])
    for rel in (".mcp.json", ".cursor/mcp.json", ".codex/config.toml"):
        p = tmp_path / rel
        p.write_text(p.read_text(encoding="utf-8").replace(current, json.dumps(old)), encoding="utf-8")
        assert old in p.read_text(encoding="utf-8")
    migrate_workspace(tmp_path)
    assert all(old not in t for t in _texts(tmp_path).values())
    assert Path(json.loads(current)).name == Path(sys.executable).name


def test_server_json_is_accepted_by_the_mcp_registry() -> None:
    """The registry rejects descriptions over 100 characters and checks the marker in the PyPI README."""
    import json

    from exomind import __version__

    root = Path(__file__).resolve().parent.parent
    server = json.loads((root / "server.json").read_text(encoding="utf-8"))
    assert 1 <= len(server["description"]) <= 100
    assert server["version"] == server["packages"][0]["version"] == __version__
    assert f"mcp-name: {server['name']}" in (root / "README.md").read_text(encoding="utf-8")
