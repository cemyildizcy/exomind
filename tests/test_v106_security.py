"""Regression tests for the v1.0.6 security fixes."""

import json
import os
import subprocess
import sys
from email.message import Message
from pathlib import Path
from types import SimpleNamespace

import pytest
import tiktoken

from exomind import doctor, hooks, server_http, tokenization, updater
from exomind.cli import main
from exomind.onboarding import ExoMindProfile, init_exomind_workspace


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    for variable in ("HOME", "USERPROFILE", "XDG_CONFIG_HOME", "APPDATA", "HERMES_HOME", "CODEX_HOME"):
        monkeypatch.setenv(variable, str(home))
    monkeypatch.setenv("EXOMIND_NO_UPDATE_CHECK", "1")


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    encoding = tiktoken.Encoding(
        "test_bytes", pat_str=r"(?s).",
        mergeable_ranks={bytes([byte]): byte for byte in range(256)}, special_tokens={},
    )
    monkeypatch.setattr(tokenization, "_get_tiktoken_encoding", lambda name: encoding)
    return init_exomind_workspace(tmp_path, ExoMindProfile(language="en", project_name="Security"))


def _write_mcp(root, command, args):
    (root / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"exomind": {"command": command, "args": args}}}),
        encoding="utf-8",
    )


@pytest.mark.parametrize("case", ["arbitrary", "python-c", "extra", "other-python", "local", "path-local", "cwd-local", "hook-extra"])
def test_doctor_does_not_launch_untrusted_config(tmp_path, monkeypatch, case):
    root = tmp_path / "project"
    root.mkdir()
    local = root / ("exomind.exe" if os.name == "nt" else "exomind")
    other = tmp_path / Path(sys.executable).name
    for path in (local, other):
        path.touch()
        path.chmod(0o755)
    if case == "hook-extra":
        command = f'"{sys.executable}" -m exomind hook session-start --harness claude extra'
        (root / ".claude").mkdir()
        (root / ".claude/settings.json").write_text(json.dumps({
            "hooks": {"SessionStart": [{"hooks": [{"command": command}]}]},
        }), encoding="utf-8")
    else:
        commands = {
            "arbitrary": (str(other.with_name("arbitrary")), ["mcp"]),
            "python-c": (sys.executable, ["-c", "pass"]),
            "extra": (sys.executable, ["-m", "exomind", "mcp", "--help"]),
            "other-python": (str(other), ["-m", "exomind", "mcp"]),
            "local": (str(local), ["mcp"]),
            "path-local": ("exomind", ["mcp"]),
            "cwd-local": ("exomind", ["mcp"]),
        }
        other.with_name("arbitrary").touch()
        _write_mcp(root, *commands[case])
    monkeypatch.setenv("PATH", str(root) if case != "cwd-local" else str(tmp_path))
    monkeypatch.chdir(root)
    launches = []
    monkeypatch.setattr(doctor.subprocess, "run", lambda *a, **kw: launches.append(a))

    result, = doctor._probe_executability(root)

    assert not launches
    assert not result["ok"]
    assert "not executed" in result["error"].lower()


@pytest.mark.parametrize("portable", [True, False])
def test_doctor_probes_installed_forms_safely(tmp_path, monkeypatch, portable):
    root = tmp_path / "project with [spaces]"
    root.mkdir()
    (root / "exomind").mkdir()
    (root / "exomind/__init__.py").touch()
    monkeypatch.chdir(root)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir))
    if portable:
        launcher = bin_dir / ("exomind.exe" if os.name == "nt" else "exomind")
        launcher.touch()
        launcher.chmod(0o755)
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir()
    hooks.install_agent_hooks(root, agent="all", mcp=True, project_slug="probe", hermes_home=hermes_home)
    launches = []

    def run(argv, **kwargs):
        launches.append((argv, kwargs))
        if "input" in kwargs:
            return subprocess.CompletedProcess(argv, 0, '\n'.join([
                json.dumps({"id": 1, "result": {"serverInfo": {"name": "exomind"}}}),
                json.dumps({"id": 2, "result": {}}),
            ]), "")
        return subprocess.CompletedProcess(argv, 0, "exomind", "")

    monkeypatch.setattr(doctor.subprocess, "run", run)
    results = doctor._probe_executability(root)

    assert {r["target"] for r in results} == {
        "mcp:.mcp.json", "mcp:.cursor/mcp.json", "mcp:.codex/config.toml",
        "hook:.claude/settings.json", "hook:.codex/hooks.json", "hook:.agents/hooks.json",
        "hook:.hermes/exomind-hooks.yaml", "hook:.opencode/plugins/exomind.js",
    }
    assert all(r["ok"] for r in results)
    assert all(Path(options["cwd"]) != root for _, options in launches)
    assert all(Path(argv[0]) == Path(sys.executable) for argv, _ in launches)


def test_doctor_accepts_its_own_project_virtualenv(tmp_path, monkeypatch):
    venv = tmp_path / ".venv"
    executable = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    executable.parent.mkdir(parents=True)
    executable.touch()
    executable.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(executable))
    monkeypatch.setattr(sys, "prefix", str(venv))
    _write_mcp(tmp_path, str(executable), ["-m", "exomind", "mcp"])

    assert doctor._probe_args(hooks.inspect_configured_hook_and_mcp_commands(tmp_path)[0], tmp_path.resolve()) == [
        "mcp", "--dir", str(tmp_path.resolve()),
    ]


@pytest.fixture
def request_status(monkeypatch):
    def request(method, path, headers, *, token="", public_url=None, origins=()):
        handler = object.__new__(server_http._ExoMindHTTPHandler)
        handler.path = path
        handler.headers = Message()
        for key, value in headers.items():
            handler.headers[key] = value
        if token:
            handler.headers["Authorization"] = f"Bearer {token}"
        handler.server = SimpleNamespace(
            server_address=("127.0.0.1", 8765), owner_token=token, public_url=public_url,
            cors_origins=origins, read_only=False,
            mcp_server=SimpleNamespace(handle_message=lambda data: {}),
        )
        statuses = []
        monkeypatch.setattr(handler, "_check_rate_limit", lambda: True)
        monkeypatch.setattr(handler, "_read_body_capped", lambda: b"{}")
        monkeypatch.setattr(handler, "_send_json", lambda status, *a, **kw: statuses.append(status))
        monkeypatch.setattr(handler, "_invoke_tool_rest", lambda *a: statuses.append(200))
        getattr(handler, f"do_{method}")()
        return statuses.pop()

    return request


@pytest.mark.parametrize(("method", "path"), [
    ("GET", "/mcp"), ("GET", "/v1/status"), ("GET", "/v1/context"),
    ("GET", "/v1/threads"), ("POST", "/mcp"), ("POST", "/v1/recall"),
    ("POST", "/v1/remember"), ("POST", "/v1/threads/close"), ("POST", "/v1/session-end"),
])
def test_tokenless_http_checks_host_and_origin(request_status, method, path):
    headers = {"Content-Type": "application/json", "Host": "localhost:8765"}
    for host in ("example.test:8765", "localhost", "localhost:8000", "localhost:8765/path", "name@localhost:8765"):
        assert request_status(method, path, {**headers, "Host": host}) == 403
    for origin in ("https://example.test", "null", "http://localhost:8000"):
        assert request_status(method, path, {**headers, "Origin": origin}) == 403


@pytest.mark.parametrize("path", ["/mcp", "/v1/recall", "/v1/remember", "/v1/threads/close", "/v1/session-end", "/oauth/register"])
@pytest.mark.parametrize("token", ["", "owner-token"])
def test_json_posts_require_application_json(request_status, path, token):
    headers = {"Host": "localhost:8765"}
    for content_type in ({}, {"Content-Type": "text/plain"}, {"Content-Type": "application/jsonp"}):
        assert request_status("POST", path, {**headers, **content_type}, token=token) == 415


def test_http_keeps_loopback_and_proxy_clients_working(request_status):
    for host in ("localhost:8765", "127.0.0.1:8765", "[::1]:8765"):
        headers = {"Host": host}
        assert request_status("GET", "/v1/status", headers) == 200
        assert request_status("GET", "/v1/status", {**headers, "Origin": f"http://{host}"}) == 200
        assert request_status(
            "GET", "/v1/status", {**headers, "Origin": "https://allowed.test"},
            origins=("https://allowed.test",),
        ) == 200
    assert request_status(
        "POST", "/v1/recall",
        {"Host": "proxy.test", "Origin": "https://proxy.test", "Content-Type": "Application/JSON; charset=utf-8"},
        token="owner-token", public_url="https://proxy.test",
    ) == 200


def test_oauth_token_accepts_json_and_forms(request_status):
    headers = {"Host": "localhost:8765"}
    for content_type in ("application/json", "application/x-www-form-urlencoded"):
        # An empty body reaches OAuth validation.
        assert request_status("POST", "/oauth/token", {**headers, "Content-Type": content_type}) == 400
    assert request_status("POST", "/oauth/token", {**headers, "Content-Type": "text/application/json"}) == 415


def _symlink(path, target):
    try:
        path.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"File symlinks unavailable: {exc}")


@pytest.mark.parametrize("case", [
    "source-traversal", "source-absolute", "target-traversal", "target-absolute",
    "drive", "unc", "unmanaged", "sanctuary", "source-link", "target-link", "sanctuary-link",
])
def test_rollback_rejects_bad_entry_before_restoring(tmp_path, monkeypatch, case):
    root = tmp_path / "project"
    root.mkdir()
    good = root / "CLAUDE.md"
    good.write_text("backup", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.write_text("backup", encoding="utf-8")
    snap = updater.create_backup_snapshot(root, from_package_version="1.0.0", from_schema_version=1)
    good.write_text("current", encoding="utf-8")
    manifest = snap["manifest"]
    snapshot = Path(snap["path"])
    bad = {**manifest["files"][0], "original_relpath": "AGENTS.md"}
    if case == "source-traversal":
        bad["backup_relpath"] = os.path.relpath(outside, snapshot)
    elif case == "source-absolute":
        bad["backup_relpath"] = str(outside)
    elif case == "source-link":
        _symlink(snapshot / "alias", outside)
        bad["backup_relpath"] = "alias"
    elif case in ("target-link", "sanctuary-link"):
        target = outside
        if case == "sanctuary-link":
            target = root / ".exomind/demo/Core.md"
            target.parent.mkdir()
            target.write_text("sanctuary", encoding="utf-8")
        _symlink(root / "AGENTS.md", target)
    else:
        bad["original_relpath"] = {
            "target-traversal": "../outside", "target-absolute": str(outside),
            "drive": "C:outside", "unc": r"\\server\share\outside",
            "unmanaged": "unmanaged.md", "sanctuary": "./.exomind/./demo/Core.md",
        }[case]
    manifest["files"].append(bad)
    Path(snap["manifest_path"]).write_text(json.dumps(manifest), encoding="utf-8")
    copies = []
    monkeypatch.setattr(Path, "mkdir", lambda *args, **kwargs: None)
    monkeypatch.setattr(updater.shutil, "copy2", lambda *args: copies.append(args))

    with pytest.raises((ValueError, RuntimeError), match="Refusing"):
        updater.run_rollback(root)
    assert not copies
    assert good.read_text(encoding="utf-8") == "current"


def test_rollback_restores_genuine_snapshot(tmp_path):
    profile = tmp_path / ".exomind/demo/profile.yaml"
    profile.parent.mkdir(parents=True)
    profile.write_text("old", encoding="utf-8")
    updater.create_backup_snapshot(tmp_path, from_package_version="1.0.0", from_schema_version=1)
    profile.write_text("new", encoding="utf-8")

    assert updater.run_rollback(tmp_path)["restored_files"] == [".exomind/demo/profile.yaml"]
    assert profile.read_text(encoding="utf-8") == "old"


@pytest.mark.parametrize("capture", ["assistant", "transcript", "decisions", "payload-summary"])
def test_session_end_redacts_passive_text_before_writing(tmp_path, workspace, capture):
    ws = workspace
    secret = "ghp_" + "aB8c" * 9
    prefix = "I implemented the database migration and verified the rollback. "
    at_boundary = prefix.ljust(215, "x") + " " + secret
    payload = {"session_id": "capture"}
    harness = "claude"
    if capture == "assistant":
        payload["last_assistant_message"] = at_boundary
    elif capture == "payload-summary":
        payload["summary"] = f"Completed the migration with {secret}"
    else:
        transcript = tmp_path / "transcript.json"
        reply = "We decided to deploy the database migration after the integration checks pass. We chose " + secret
        if capture == "transcript":
            harness = "default"
            reply = at_boundary
        transcript.write_text(json.dumps([
            {"role": "user", "content": "Please review the database migration plan"},
            {"role": "assistant", "content": reply},
        ]), encoding="utf-8")
        payload["transcript_path"] = str(transcript)
    result = hooks.run_session_end(ws, stdin_payload=payload, harness=harness)

    assert not result.get("skipped")
    documents = [
        ws.last_session_path, *ws.workspace_dir.glob("daily/*.md"),
        *ws.workspace_dir.glob("receipts/*.md"), ws.threads_path,
    ]
    combined = "\n".join(path.read_text(encoding="utf-8") for path in documents)
    assert "ghp_" not in combined
    assert "[REDACTED]" in combined
    if capture == "decisions":
        assert "We chose [REDACTED]" in result["receipt"]["decisions"]


def test_session_end_preserves_explicit_summary(workspace):
    summary = "Explicit handoff ghp_" + "aB8c" * 9
    hooks.run_session_end(workspace, summary=summary, session_id="explicit")
    assert summary in workspace.last_session_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(("agent", "relative", "field", "other_file"), [
    ("cursor", ".cursor/mcp.json", "mcpServers", ".mcp.json"),
    ("claude", ".claude/settings.json", "hooks", "CLAUDE.md"),
    ("codex", ".codex/hooks.json", "hooks", "AGENTS.md"),
    ("antigravity", ".agents/hooks.json", "exomind", ".agents/skills/exomind/SKILL.md"),
])
@pytest.mark.parametrize("kind", ["invalid-json", "invalid-encoding", "wrong-type", "wrong-field"])
def test_config_install_preserves_invalid_file(tmp_path, agent, relative, field, other_file, kind):
    raw = {
        "invalid-json": b"{", "invalid-encoding": b"\xff", "wrong-type": b"[]",
        "wrong-field": json.dumps({field: []}).encode(),
    }[kind]
    path = tmp_path / relative
    path.parent.mkdir()
    path.write_bytes(raw)
    if agent == "cursor":
        with pytest.raises(ValueError, match="mcp.json"):
            hooks.install_mcp_config(tmp_path, targets=("cursor", "codex"))
    else:
        output = []
        assert main(["hooks", "install", "--agent", agent, "--dir", str(tmp_path)], output_fn=output.append) == 2
        assert str(path) in "\n".join(output)
    assert path.read_bytes() == raw
    assert not (tmp_path / other_file).exists()


def test_mcp_install_preserves_bom_config_entries(tmp_path):
    path = tmp_path / ".mcp.json"
    other = {"command": "other-server", "args": ["serve"]}
    path.write_text(json.dumps({"mcpServers": {"other": other}, "extra": True}), encoding="utf-8-sig")
    hooks.install_mcp_config(tmp_path)

    installed = json.loads(path.read_text(encoding="utf-8-sig"))
    assert installed["mcpServers"]["other"] == other
    assert installed["extra"] is True
    assert "exomind" in installed["mcpServers"]
