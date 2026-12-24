from __future__ import annotations

import errno
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from exomind import importer, locking, portable, vault_index
from exomind.cli import main
from exomind.mcp_server import ExoMindMCPServer
from exomind.onboarding import ExoMindProfile, ExoMindWorkspace, init_exomind_workspace, load_active_workspace
from exomind.storage.markdown_cards import MarkdownCardStore


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path, monkeypatch):
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path / "home"))
    monkeypatch.delenv("EXOMIND_EXPORT_PATH", raising=False)
    monkeypatch.setattr(locking, "_wait_budget_s", None)
    monkeypatch.setattr("exomind.tokenization._get_tiktoken_encoding", lambda _: SimpleNamespace(
        encode=lambda text, **kwargs: list(map(ord, text)),
        decode=lambda ids: "".join(map(chr, ids)),
    ))


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "repo"
    workspace_dir = root / ".exomind" / "Project"
    workspace_dir.mkdir(parents=True)
    (workspace_dir / "profile.yaml").write_text("project_name: Project\n", encoding="utf-8")
    (workspace_dir.parent / "active.json").write_text('{"active_project": "Project"}', encoding="utf-8")
    return ExoMindWorkspace(workspace_dir, ExoMindProfile(project_name="Project"), connect_db=False)


def link(path, target, *, directory=False):
    try:
        path.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Cannot create symlink: {exc}")


@pytest.mark.parametrize("target", [
    "../outside.md", "notes.txt", "existing.md", ".git/notes.md", ".CLAUDE/settings.json",
    ".codex/settings.json", ".cursor/notes.md", ".agents/notes.md", ".opencode/notes.md",
    ".github/copilot-instructions.md", ".vscode/settings.json", "docs/AGENTS.md", "CLAUDE.md",
    "Gemini.md", ".mcp.json", ".exomind/Project/Rules.md", ".exomind/Project/cards/card.md",
    ".exomind/Project/session-state/pending/request.json", ".exomind/active.json",
    ".exomind/backups/snapshot/manifest.json", "nested/.exomind/Another/Rules.md",
    "notes./bundle.md", "notes /bundle.md", "bundle.md ", "bundle.md.",
])
def test_profile_export_refuses_protected_target(workspace, monkeypatch, target):
    (workspace.project_root / "existing.md").mkdir()
    workspace.profile.export_path = target
    monkeypatch.setattr(portable, "export_context_bundle", lambda *a, **kw: pytest.fail("Refused target was used"))
    result = portable.maybe_auto_export(workspace)
    assert result["exported"] is False
    assert "EXOMIND_EXPORT_PATH" in result["error"]


def test_export_profile_mobile_and_unrestricted_environment(workspace, monkeypatch, tmp_path):
    mobile = workspace.workspace_dir / "mobile" / "context.json"
    workspace.profile.export_path = mobile.relative_to(workspace.project_root).as_posix()
    assert portable.resolve_export_path(workspace) == mobile
    outside = tmp_path / "outside.txt"
    monkeypatch.setenv("EXOMIND_EXPORT_PATH", str(outside))
    assert portable.resolve_export_path(workspace) == outside


def test_profile_export_refuses_symlink_target(workspace, tmp_path):
    outside = tmp_path / "outside.md"
    outside.touch()
    link(workspace.project_root / "bundle.md", outside)
    workspace.profile.export_path = "bundle.md"
    with pytest.raises(ValueError, match="EXOMIND_EXPORT_PATH"):
        portable.resolve_export_path(workspace)


@pytest.mark.parametrize("slug", ["..", ".", "../Other", "nested/Child", "nested\\Child", "C:Other", 123])
def test_active_workspace_refuses_invalid_component(workspace, slug):
    root = workspace.project_root
    exomind = workspace.workspace_dir.parent
    for directory in [root, exomind, root / "Other", exomind / "nested" / "Child", exomind / "123"]:
        directory.mkdir(exist_ok=True, parents=True)
        (directory / "profile.yaml").touch()
    (exomind / "active.json").write_text(json.dumps({"active_project": slug}), encoding="utf-8")
    assert load_active_workspace(root, connect_db=False) is None
    if isinstance(slug, str):
        assert load_active_workspace(root, project_slug=slug, connect_db=False) is None


@pytest.mark.parametrize("raw", ["[", "[]"])
def test_malformed_active_workspace_is_not_initialized(workspace, raw):
    (workspace.workspace_dir.parent / "active.json").write_text(raw, encoding="utf-8")
    assert load_active_workspace(workspace.project_root, connect_db=False) is None


def test_active_workspace_keeps_existing_component_names(workspace):
    slug = "Équipe A.v2"
    workspace.workspace_dir.rename(workspace.workspace_dir.with_name(slug))
    (workspace.workspace_dir.parent / "active.json").write_text(json.dumps({"active_project": slug}), encoding="utf-8")
    loaded = load_active_workspace(workspace.project_root, connect_db=False)
    assert loaded.workspace_dir.name == slug


def test_workspace_refuses_link_to_external_directory(workspace, tmp_path):
    outside = tmp_path / "Outside"
    outside.mkdir()
    (outside / "profile.yaml").touch()
    link(workspace.workspace_dir.with_name("Linked"), outside, directory=True)
    assert load_active_workspace(workspace.project_root, project_slug="Linked", connect_db=False) is None


def test_workspace_init_refuses_traversal(tmp_path):
    profile = ExoMindProfile(project_name="Outside", project_slug="../Outside")
    with pytest.raises(ValueError, match="project"):
        init_exomind_workspace(tmp_path, profile)
    assert not (tmp_path / "Outside").exists()


@pytest.mark.parametrize("dialogue_id", [".", ".."])
def test_card_dialogue_has_own_folder(tmp_path, dialogue_id):
    store = MarkdownCardStore(tmp_path / "cards")
    folder = store._card_path(dialogue_id, "one").resolve().parent
    assert folder.parent == store.cards_dir.resolve()


def test_os_lock_timeout_rolls_back_and_allows_reentry(tmp_path, monkeypatch):
    lock = locking.vault_lock(tmp_path, timeout=0)
    with monkeypatch.context() as patch:
        patch.setattr(locking, "_try_lock", lambda fh: False)
        with pytest.raises(TimeoutError) as error:
            with lock:
                pytest.fail("Entered without the OS lock")
    assert type(error.value).__name__ == "VaultLockTimeout"
    assert lock._state.depth == 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        def probe():
            with locking.vault_lock(tmp_path, timeout=0) as acquired:
                with locking.vault_lock(tmp_path, timeout=0):
                    assert acquired._state.fh is not None
        pool.submit(probe).result(timeout=5)


def test_thread_lock_timeout_does_not_enter(tmp_path):
    def probe():
        with pytest.raises(TimeoutError):
            with locking.vault_lock(tmp_path, timeout=0):
                pytest.fail("Entered while another thread held the lock")

    with locking.vault_lock(tmp_path), ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(probe).result(timeout=5)


def test_lock_opens_on_unsupported_filesystem(tmp_path, monkeypatch):
    def unsupported(fh):
        raise OSError(errno.ENOSYS, "unsupported")

    monkeypatch.setattr(locking, "_try_lock", unsupported)
    with locking.vault_lock(tmp_path, timeout=0) as lock:
        assert lock._state.fh is None
    assert lock._state.depth == 0


def test_cli_and_mcp_report_vault_busy(workspace, monkeypatch):
    monkeypatch.setattr(locking, "_timeout_s", 0)
    monkeypatch.setattr(locking, "_try_lock", lambda fh: False)
    out = []
    assert main(["remember", "Keep the workspace offline", "--dir", str(workspace.project_root)], output_fn=out.append) != 0
    assert "memory is busy, nothing was written, try again" in out[-1].lower()
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "exomind_remember", "arguments": {"text": "Keep the workspace offline"},
    }}
    result = ExoMindMCPServer(base_dir=workspace.project_root).handle_message(request)["result"]
    assert result["isError"] is True
    assert "memory is busy" in result["content"][0]["text"].lower()
    assert not workspace.markdown_store.list_card_paths()


def test_busy_session_end_retains_redacted_requests(workspace, monkeypatch, capsys):
    monkeypatch.setattr(locking, "_timeout_s", 0)
    monkeypatch.setattr(locking, "_try_lock", lambda fh: False)
    secret = "abcdefghijklmnop0123"
    argv = ["hook", "session-end", "--harness", "codex", "--dir", str(workspace.project_root),
            "--summary", f"Keep this handoff. Bearer {secret} <private>private note</private>"]
    for _ in range(2):
        out = []
        assert main(argv, output_fn=out.append, stdin_text=json.dumps({"session_id": "mine", "api_key": secret})) == 0
        assert list(map(json.loads, out)) == [{}]
    pending = list((workspace.workspace_dir / "session-state" / "pending").glob("*.json"))
    assert len(pending) == 2
    for path in pending:
        raw = path.read_text(encoding="utf-8")
        assert "Keep this handoff" in raw and "[REDACTED]" in raw
        assert secret not in raw and "private note" not in raw
        assert json.loads(raw)["stdin_payload"]["session_id"] == "mine"
    stderr = capsys.readouterr().err
    assert "pending" in stderr and "automatic replay" in stderr


def test_cli_hook_restores_previous_lock_wait_budget(workspace, monkeypatch):
    monkeypatch.setattr(locking, "_wait_budget_s", 13.5)
    root = workspace.project_root / "uninitialized"
    # Keep the hook independent of workspace setup and unrelated session-start work.
    monkeypatch.setattr("exomind.onboarding.load_active_workspace", lambda *a, **kw: None)
    assert main(["hook", "session-start", "--harness", "codex", "--dir", str(root)],
                output_fn=lambda _: None, stdin_text="{}") == 0
    assert locking._wait_budget_s == 13.5


def test_vault_discovery_accepts_only_links_within_each_scan_root(workspace, tmp_path):
    outside = tmp_path / "outside.md"
    outside.touch()
    (workspace.project_root / "inside.txt").touch()
    link(workspace.project_root / "inside.md", workspace.project_root / "inside.txt")
    link(workspace.project_root / "outside.md", outside)
    workspace.knowledge_dir.mkdir()
    link(workspace.knowledge_dir / "outside.md", workspace.project_root / "inside.txt")
    assert vault_index.discover_vault_markdown_files(workspace.project_root, workspace.workspace_dir) == [
        workspace.project_root / "inside.md",
    ]


def test_vault_sync_rechecks_resolution_and_removes_refused_entry(workspace, tmp_path, monkeypatch):
    note = workspace.project_root / "note.md"
    note.write_text("# Previously indexed", encoding="utf-8")
    assert vault_index.sync_vault_docs(workspace)["added"] == 1
    resolve = Path.resolve
    monkeypatch.setattr(type(note), "resolve", lambda self, *a, **kw:
                        tmp_path / "outside.md" if self == note else resolve(self, *a, **kw))
    assert vault_index.discover_vault_markdown_files(workspace.project_root, workspace.workspace_dir) == []
    monkeypatch.setattr(vault_index, "discover_vault_markdown_files", lambda *a: [note])
    assert vault_index.sync_vault_docs(workspace)["removed"] == 1


def test_import_discovery_accepts_only_in_root_symlinks(workspace, tmp_path):
    root = workspace.project_root
    outside = tmp_path / "outside.md"
    inside = root / "inside.md"
    outside.touch()
    inside.touch()
    link(root / "AGENTS.md", outside)
    link(root / "CLAUDE.md", inside)
    assert importer.discover_instruction_files(root) == [root / "CLAUDE.md"]


@pytest.mark.parametrize("explicit", [False, True])
def test_import_rechecks_path_before_reading(workspace, tmp_path, monkeypatch, explicit):
    note = workspace.project_root / "AGENTS.md"
    note.write_text("- Never send data outside of this workspace.\n", encoding="utf-8")
    resolve = Path.resolve
    redirected = False

    def simulate_resolution(self, *args, **kwargs):
        if self == note and redirected:
            return tmp_path / "outside.md"
        return resolve(self, *args, **kwargs)

    def list_cards(**kwargs):
        nonlocal redirected
        redirected = True
        return []

    monkeypatch.setattr(type(note), "resolve", simulate_resolution)
    monkeypatch.setattr(workspace, "list_cards", list_cards)
    monkeypatch.setattr(importer, "TiktokenCounter", lambda: SimpleNamespace(count_tokens=len))
    result = importer.import_existing_rules(workspace, files=[note] if explicit else None, dry_run=True)
    assert result["files_scanned"] == []


def test_import_accepts_file_the_user_named_outside_the_project(workspace, tmp_path):
    outside = tmp_path / "global-rules.md"
    outside.write_text("- Always run the tests before a release.\n", encoding="utf-8")
    result = importer.import_existing_rules(workspace, files=[outside], dry_run=True)
    assert result["files_scanned"] == ["global-rules.md"]
    assert result["missing_files"] == []


def test_import_refuses_escape_through_lexical_base_alias(workspace, tmp_path):
    root = workspace.project_root
    alias = tmp_path / "repo-alias"
    outside = tmp_path / "outside.md"
    outside.write_text("- Keep this external file out of the import.\n", encoding="utf-8")
    link(alias, root, directory=True)
    link(root / "AGENTS.md", outside)
    requested = alias / "AGENTS.md"
    result = importer.import_existing_rules(workspace, base_dir=alias, files=[requested], dry_run=True)
    assert result["files_scanned"] == []
    assert result["missing_files"] == [str(requested)]


@pytest.mark.parametrize("shared", [False, True])
def test_knowledge_folder_links_must_stay_in_project_or_shared_vault(tmp_path, shared):
    root = tmp_path / "repo"
    root.mkdir()
    if shared:
        vault = tmp_path / "vault"
        vault.mkdir()
        link(root / ".exomind", vault, directory=True)
    workspace_dir = root / ".exomind/Project"
    workspace_dir.mkdir(parents=True)
    inside = root / "docs"
    outside = tmp_path / "outside"
    for directory in (inside, outside):
        directory.mkdir()
        (directory / "note.md").write_text("# A project note", encoding="utf-8")
    knowledge = workspace_dir / "knowledge"
    link(knowledge, outside, directory=True)
    assert knowledge / "note.md" not in vault_index.discover_vault_markdown_files(root, workspace_dir)
    knowledge.unlink()
    link(knowledge, inside, directory=True)
    assert knowledge / "note.md" in vault_index.discover_vault_markdown_files(root, workspace_dir)


@pytest.mark.parametrize("attribute", [
    "core_path", "rules_path", "goals_path", "threads_path", "last_session_path", "journal_path",
    "dashboard_path", "profile_path",
])
def test_workspace_path_guard_allows_internal_and_refuses_external_files(workspace, tmp_path, attribute):
    path = getattr(workspace, attribute)
    inside = workspace.project_root / "inside.md"
    outside = tmp_path / "outside.md"
    for target in (inside, outside):
        target.write_text("project_name: Linked\n", encoding="utf-8")
    if path.exists():
        path.unlink()
    link(path, inside)
    assert getattr(workspace, attribute).read_text(encoding="utf-8") == "project_name: Linked\n"
    path.unlink()
    link(path, outside)
    with pytest.raises(ValueError, match="Refusing workspace path"):
        getattr(workspace, attribute).read_text(encoding="utf-8")
    if attribute == "profile_path":
        assert load_active_workspace(workspace.project_root, connect_db=False) is None


def test_sync_skips_external_card_and_keeps_internal_card_link(workspace, tmp_path):
    card = workspace.remember("Use the project configuration for every deployment.", force_semantic=True)
    path, = workspace.markdown_store.list_card_paths(workspace.dialogue_id)
    inside = workspace.project_root / "inside.md"
    outside = tmp_path / "outside.md"
    inside.write_bytes(path.read_bytes())
    outside.write_bytes(path.read_bytes())
    path.unlink()
    link(path, inside)
    external_link = path.with_name("external.md")
    link(external_link, outside)
    assert workspace.markdown_store.list_card_paths(workspace.dialogue_id) == [path]
    with pytest.raises(ValueError, match="Refusing card path"):
        workspace.markdown_store.load_path(external_link)
    from exomind.doctor import sync_workspace

    sync_workspace(workspace)
    assert workspace.markdown_store.load_path(path).card_id == card.card_id


def test_nested_lock_survives_unstable_realpath_of_the_lock_file(tmp_path, monkeypatch):
    # Windows: realpath of a file other processes are opening sometimes keeps the \\?\ prefix.
    real, calls = os.path.realpath, []

    def unstable(path, **kwargs):
        resolved = real(path, **kwargs)
        if str(path).endswith("vault.lock"):
            calls.append(path)
            return "\\\\?\\" + resolved if len(calls) % 2 else resolved
        return resolved

    monkeypatch.setattr(locking.os.path, "realpath", unstable)
    with locking.vault_lock(tmp_path, timeout=1):
        with locking.vault_lock(tmp_path, timeout=0.2):
            pass
