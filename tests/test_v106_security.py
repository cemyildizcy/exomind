"""Regression tests for the v1.0.6 security fixes."""

import json
import os
import re
import subprocess
import sys
import time
import tomllib
from email.message import Message
from pathlib import Path
from types import SimpleNamespace

import pytest
import tiktoken

from exomind import doctor, hooks, jev, locking, portable, server_http, tokenization, updater
from exomind.cli import main
from exomind.onboarding import ExoMindProfile, init_exomind_workspace, load_active_workspace


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    for variable in ("HOME", "USERPROFILE", "XDG_CONFIG_HOME", "APPDATA", "HERMES_HOME", "CODEX_HOME"):
        monkeypatch.setenv(variable, str(home))
    monkeypatch.setenv("EXOMIND_NO_UPDATE_CHECK", "1")
    monkeypatch.setenv("EXOMIND_JEV_ENABLED", "0")
    monkeypatch.delenv("EXOMIND_EXPORT_PATH", raising=False)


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


def _symlink(path, target, *, directory=False):
    try:
        path.symlink_to(target, target_is_directory=directory)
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


def test_jev_from_profile_uses_only_external_absolute_path(workspace, monkeypatch, tmp_path):
    # The workspace fixture supplies an offline tokenizer.
    trusted_bin = tmp_path / "tools"
    project = tmp_path / "project"
    project.mkdir()
    (project / "bin").mkdir()
    ws = init_exomind_workspace(project, ExoMindProfile(project_name="Jev"))
    ws.profile_path.write_text("project_name: Jev\njev:\n  enabled: true\n", encoding="utf-8")
    ws = load_active_workspace(project)
    trusted_bin.mkdir()
    name = "jev.exe" if os.name == "nt" else "jev"
    for folder in (project, project / "bin", trusted_bin):
        launcher = folder / name
        launcher.touch()
        launcher.chmod(0o755)
    monkeypatch.delenv("EXOMIND_JEV_ENABLED", raising=False)
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", os.pathsep.join(("", ".", "bin", str(project), str(project / "bin"))))
    launches = []

    def run(argv, **kwargs):
        launches.append((argv, kwargs["cwd"]))
        return subprocess.CompletedProcess(argv, 0, '{"key":{"present":true},"jev":{"reachable":true}}', "")

    monkeypatch.setattr(jev.subprocess, "run", run)
    assert ws.status()["jev"]["reason"] == "jev_not_installed"
    assert not launches
    monkeypatch.setenv("PATH", os.pathsep.join((os.environ["PATH"], str(trusted_bin))))
    assert ws.status()["jev"]["reachable"] is True
    assert launches == [([str((trusted_bin / name).resolve()), "doctor"], trusted_bin.resolve())]


@pytest.mark.parametrize("install", ["hooks", "mcp"])
@pytest.mark.parametrize("raw", [b"\xef\xbb\xbf[features]\nhooks =\n", b"\xff"])
def test_invalid_codex_toml_prevents_config_writes(tmp_path, install, raw):
    path = tmp_path / ".codex/config.toml"
    path.parent.mkdir()
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="config.toml.*invalid TOML"):
        if install == "hooks":
            hooks.install_agent_hooks(tmp_path, agent="codex", mcp=True)
        else:
            hooks.install_mcp_config(tmp_path, targets=("cursor", "codex"))
    assert path.read_bytes() == raw
    assert not any((tmp_path / target).exists() for target in (
        ".codex/hooks.json", "AGENTS.md", ".cursor/mcp.json", ".mcp.json",
    ))


def test_codex_install_accepts_bom_and_preserves_unmarked_mcp(tmp_path):
    path = tmp_path / ".codex/config.toml"
    path.parent.mkdir()
    path.write_text(
        '[features]\nhooks = false\nunified_exec = true\n'
        '[mcp_servers.exomind]\ncommand = "user-launcher"\nargs = ["mcp"]\n',
        encoding="utf-8-sig",
    )
    for _ in range(2):
        hooks.install_agent_hooks(tmp_path, agent="codex", mcp=True)
    installed = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    assert installed["features"] == {"hooks": True, "unified_exec": True}
    assert installed["mcp_servers"] == {"exomind": {"command": "user-launcher", "args": ["mcp"]}}


@pytest.mark.parametrize("assignment", [
    "GITHUB_TOKEN: literalvalue",
    "JWT_SECRET=plainvalue",
    "openaiApiKey=value1:with:colons",
    "SUPABASE_SERVICE_ROLE_KEY=opaquevalue",
    "customPrivateKey='some opaque value'",
    r'\"SPECIAL_PASSWORD\": \"spaced:value 123\"',
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.someSignature",
    "xapp-1-A1234567890-1234567890",
    "-----BEGIN PGP PRIVATE KEY BLOCK-----\n\nopaque content\n-----END PGP PRIVATE KEY BLOCK-----",
])
def test_redacts_new_secret_formats(assignment):
    result, count = portable.redact_secrets(assignment)
    assert count == 1 and "[REDACTED]" in result and assignment not in result
    assert portable.redact_secrets(result) == (result, 0)
    prose = "token: the word\npassword reset flow\npassword: required field"
    assert portable.redact_secrets(prose) == (prose, 0)


def test_extended_redaction_is_linear():
    for hostile in ("custom_secret-" * 16000, r'\"customSecret\": ' * 12000,
                    "-----BEGIN PGP PRIVATE KEY BLOCK-----" * 5500):
        start = time.perf_counter()
        portable.redact_secrets(hostile)
        assert time.perf_counter() - start < 5


@pytest.mark.parametrize("harness", [None, "codex"])
def test_session_end_timeout_exit_status_and_pending_file(workspace, capsys, monkeypatch, harness):
    monkeypatch.setattr(locking, "_timeout_s", 0)
    monkeypatch.setattr(locking, "_try_lock", lambda _: False)
    argv = ["hook", "session-end", "--dir", str(workspace.project_root), "--summary", "Keep the handoff"]
    if harness:
        argv.extend(("--harness", harness))
    out = []
    result = main(argv, output_fn=out.append, stdin_text="{}")
    assert (result == 0) == bool(harness)
    if harness:
        assert list(map(json.loads, out)) == [{}]
    pending, = (workspace.workspace_dir / "session-state/pending").glob("*.json")
    assert json.loads(pending.read_text(encoding="utf-8"))["summary"] == "Keep the handoff"
    assert str(pending.resolve()) in capsys.readouterr().err


@pytest.mark.parametrize("failure", [
    {"exit_code": 1}, {"tool_response": {"exitCode": "1"}}, {"tool_response": {"success": False}},
    {"tool_response": {"interrupted": True}}, {"hook_event_name": "PostToolUseFailure"},
    {"tool_response": "Process exited with code 1\nMemory is busy."},
])
def test_failed_shell_command_does_not_mark_receipt(workspace, failure):
    payload = {
        "session_id": "receipt", "tool_name": "Bash",
        "tool_input": {"command": "exomind hook session-end --summary 'Work done'"},
    }
    hooks.run_post_tool(workspace, stdin_payload={**payload, **failure})
    assert hooks.read_session_state(workspace, "receipt").get("last_receipt_at") is None
    hooks.run_post_tool(workspace, stdin_payload={**payload, "tool_response": {"exitCode": 0}})
    assert hooks.read_session_state(workspace, "receipt")["last_receipt_at"] is not None


def test_reconcile_skips_lock_when_unchanged_and_rechecks_after_wait(workspace, monkeypatch):
    doctor.reconcile_markdown_if_changed(workspace)
    key = f"md_reconcile_sig:{workspace.dialogue_id}"
    calls = []

    class ConcurrentReconcile:
        def __init__(self, path):
            calls.append(path)

        def __enter__(self):
            workspace.sqlite_store.set_meta({key: doctor._markdown_state_signature(workspace)})

        def __exit__(self, *exc):
            pass

    monkeypatch.setattr(doctor, "vault_lock", ConcurrentReconcile)
    assert doctor.reconcile_markdown_if_changed(workspace) is None
    assert calls == []
    with workspace.rules_path.open("a", encoding="utf-8") as stream:
        stream.write("\n")
    assert doctor.reconcile_markdown_if_changed(workspace) is None
    assert calls == [workspace.workspace_dir]


@pytest.mark.parametrize("launcher_kind", ["symlink", "shim", "legacy-opencode"])
def test_doctor_probes_off_path_launcher_workspace_alias_and_hook_flags(tmp_path, monkeypatch, launcher_kind):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    scripts = tmp_path / "installation"
    scripts.mkdir()
    python = scripts / ("python.exe" if os.name == "nt" else "python")
    python.touch()
    monkeypatch.setattr(sys, "executable", str(python))
    name = "exomind.exe" if os.name == "nt" else "exomind"
    installed = scripts / name
    installed.touch()
    installed.chmod(0o755)
    if launcher_kind == "legacy-opencode":
        plugin = root / ".opencode/plugins/exomind.js"
        plugin.parent.mkdir(parents=True)
        plugin.write_text('const EXOMIND_BIN = process.env.EXOMIND_BIN || "exomind";\n', encoding="utf-8")
    else:
        bin_dir = Path.home() / ".local/bin"
        bin_dir.mkdir(parents=True)
        launcher = bin_dir / name
        if launcher_kind == "symlink":
            _symlink(launcher, installed)
        else:
            launcher.touch()
            launcher.chmod(0o755)
        alias = tmp_path / "workspace alias"
        _symlink(alias, root, directory=True)
        _write_mcp(root, str(launcher), ["mcp", "--project", "demo", "--dir", str(alias)])
        config = root / ".codex/hooks.json"
        config.parent.mkdir()
        command = f'"{launcher}" hook session-start --harness opencode --json --dir "{alias}" --budget 200 --project demo'
        config.write_text(json.dumps({"hooks": {"SessionStart": [{"hooks": [{"command": command}]}]}}), encoding="utf-8")

    launches = []

    def run(argv, **kwargs):
        launches.append(argv)
        stdout = "exomind"
        if "input" in kwargs:
            stdout = '{"id":1,"result":{"serverInfo":{"name":"exomind"}}}\n{"id":2,"result":{}}'
        return subprocess.CompletedProcess(argv, 0, stdout, "")

    monkeypatch.setattr(doctor.subprocess, "run", run)
    results = doctor._probe_executability(root)
    assert len(results) == (1 if launcher_kind == "legacy-opencode" else 2)
    assert all(result["ok"] for result in results)
    assert all(argv[:4] == [str(python), "-P", "-m", "exomind"] for argv in launches)


@pytest.mark.parametrize("escape", [False, True])
def test_rollback_shared_vault_checks_resolved_destinations(tmp_path, escape):
    root = tmp_path / "project"
    shared = tmp_path / "shared"
    root.mkdir()
    shared.mkdir()
    _symlink(root / ".exomind", shared, directory=True)
    profile = shared / "demo/profile.yaml"
    profile.parent.mkdir()
    profile.write_text("before", encoding="utf-8")
    updater.create_backup_snapshot(root, from_package_version="1.0.0", from_schema_version=1)
    profile.write_text("after", encoding="utf-8")
    if escape:
        external = tmp_path / "profile.yaml"
        external.write_text("untouched", encoding="utf-8")
        profile.unlink()
        _symlink(profile, external)
        with pytest.raises(ValueError, match="Refusing"):
            updater.run_rollback(root)
        assert external.read_text(encoding="utf-8") == "untouched"
    else:
        assert updater.run_rollback(root)["restored_files"] == [".exomind/demo/profile.yaml"]
        assert profile.read_text(encoding="utf-8") == "before"


def test_tokenless_http_accepts_origin_aliases_wildcard_and_json_media(request_status):
    headers = {"Host": "localhost:8765", "Origin": "HTTP://[::1]:8765"}
    for media_type in ("application/json-rpc", "Application/Vnd.Exomind+JSON; charset=utf-8"):
        assert request_status("POST", "/v1/recall", {**headers, "Content-Type": media_type}) == 200
    for media_type in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data"):
        assert request_status("POST", "/v1/recall", {**headers, "Content-Type": media_type}) == 415
    assert request_status("GET", "/v1/status", {**headers, "Origin": "https://external.test"}, origins=("*",)) == 200
    assert request_status("GET", "/v1/status", {**headers, "Origin": "null"}, origins=("*",)) == 403
    assert request_status("GET", "/v1/status", {**headers, "Host": "external.test:8765"}, origins=("*",)) == 403
    assert request_status("GET", "/v1/status", {**headers, "Origin": "HTTPS://ALLOWED.TEST"},
                          origins=("https://allowed.test",)) == 200


@pytest.mark.parametrize(("agent", "relative", "field"), [
    ("claude", ".claude/settings.json", "hooks"), ("codex", ".codex/hooks.json", "hooks"),
    ("antigravity", ".agents/hooks.json", "exomind"),
])
def test_hook_install_accepts_null_and_preserves_unmanaged_events(tmp_path, agent, relative, field):
    path = tmp_path / relative
    path.parent.mkdir()
    unmanaged = {"FutureEvent": {"custom": True}}
    for events in (None, unmanaged):
        path.write_text(json.dumps({field: events}), encoding="utf-8")
        hooks.install_agent_hooks(tmp_path, agent=agent)
        installed = json.loads(path.read_text(encoding="utf-8"))[field]
        assert installed["SessionStart"]
        if events:
            assert installed["FutureEvent"] == unmanaged["FutureEvent"]


def test_workspace_loads_active_json_with_bom(workspace):
    active = workspace.workspace_dir.parent / "active.json"
    active.write_text(json.dumps({"active_project": workspace.dialogue_id}), encoding="utf-8-sig")
    assert load_active_workspace(workspace.project_root, connect_db=False).dialogue_id == workspace.dialogue_id


@pytest.mark.parametrize("command", [["sync"], ["doctor", "--fix"]])
def test_cli_prints_refused_auto_export(workspace, command):
    workspace.profile.export_path = ".codex/context.md"
    workspace._save_profile()
    out = []
    main([*command, "--dir", str(workspace.project_root)], output_fn=out.append)
    assert "Refused profile export_path" in "\n".join(out)
    assert not (workspace.project_root / ".codex/context.md").exists()


@pytest.mark.parametrize("text", [
    "password: correcthorsebatterystaple",
    "password=p@ss;w0rd123456",
    "password=abc,def123456",
    "token: abcdefghijklmnopqrstuvwx",
    "secret: AbCdEfGhIjKlMnOpQrStUv",
])
def test_whole_secret_value_is_redacted(text):
    result, _ = portable.redact_secrets(text)
    assert re.sub(r"\s", "", result) == re.split("[:=]", text)[0] + text[len(re.split("[:=]", text)[0])] + "[REDACTED]"


@pytest.mark.parametrize("code", [
    "token = getToken()",
    "if token == expected:",
    "Token::Identifier",
    "self.token = token",
    "self.token = self.session.access_token",
    "csrfToken: string;",
    'secret_key = os.environ["SECRET_KEY"]',
    "max_token=4096",
    "next_token = previous_page_token_value",
    "GITHUB_TOKEN=${{ secrets.GITHUB_TOKEN }}",
    "API_KEY=$OPENAI_API_KEY",
])
def test_ordinary_code_is_not_redacted(code):
    assert portable.redact_secrets(code) == (code, 0)


@pytest.mark.parametrize("raw", [
    "features = { unified_exec = true }\n", "features.unified_exec = true\n", "mcp_servers = {}\n",
])
def test_codex_toml_that_cannot_be_edited_stops_before_any_write(tmp_path, raw):
    path = tmp_path / ".codex/config.toml"
    path.parent.mkdir()
    path.write_bytes(raw.encode())
    with pytest.raises(ValueError, match="by hand"):
        hooks.install_agent_hooks(tmp_path, agent="codex", mcp=True)
    assert path.read_bytes() == raw.encode()
    assert not (tmp_path / "AGENTS.md").exists() and not (tmp_path / ".codex/hooks.json").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows launcher lookup")
def test_jev_ignores_the_extensionless_npm_script_on_windows(tmp_path, monkeypatch):
    from exomind.jev import _find_jev

    tools = tmp_path / "npm"
    tools.mkdir()
    (tools / "jev").write_text("#!/bin/sh\n")
    (tools / "jev.cmd").write_text("@exit /b 0\r\n")
    monkeypatch.setenv("PATH", str(tools))
    found = _find_jev(tmp_path / "project")
    assert found is not None and found.name.lower() == "jev.cmd"
