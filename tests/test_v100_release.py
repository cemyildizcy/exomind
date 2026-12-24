"""v1.0.0: parallel agents never lose each other's writes, damaged index is explained, remote output is redacted."""

from __future__ import annotations

import multiprocessing as mp
import os
import threading
import time
from pathlib import Path

import pytest

from exomind.cli import main
from exomind import locking
from exomind.doctor import reconcile_markdown_if_changed, sync_workspace
from exomind.locking import vault_lock, write_text_atomic
from exomind.mcp_server import ExoMindMCPServer
from exomind.onboarding import ExoMindProfile, ExoMindWorkspace, init_exomind_workspace, load_active_workspace
from exomind.portable import redact_secrets

N = 6


def _worker(root: str, i: int, barrier) -> None:
    from exomind.hooks import run_session_end

    ws = load_active_workspace(root)
    barrier.wait(30)
    run_session_end(
        ws,
        summary=f"Finished job {i} on module{i}",
        threads=[f"Topic{i}: state {i}"],
        rules=[f"Service{i} must listen on port {4000 + i}."],
        session_id=f"sess-{i}",
    )


def _holder(root: str, ready) -> None:
    with vault_lock(root):
        ready.set()
        time.sleep(60)


def initialize_workspace(root: Path, project_name: str) -> ExoMindWorkspace:
    return init_exomind_workspace(root, ExoMindProfile(project_name=project_name, project_slug=project_name))


def test_parallel_processes_keep_every_handoff_thread_and_rule(tmp_path: Path) -> None:
    ws = initialize_workspace(tmp_path, project_name="par")
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(N)
    procs = [ctx.Process(target=_worker, args=(str(tmp_path), i, barrier)) for i in range(N)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(90)
    assert [p.exitcode for p in procs] == [0] * N

    last = ws.last_session_path.read_text(encoding="utf-8")
    last += "".join(p.read_text(encoding="utf-8") for p in ws.archive_dir.glob("Last-Session-*.md"))
    threads = ws.threads_path.read_text(encoding="utf-8")
    rules = ws.rules_path.read_text(encoding="utf-8")
    for i in range(N):
        assert f"Finished job {i} on" in last
        assert f"### Topic{i}" in threads
        assert f"Service{i} must" in rules
    assert len(list(ws.receipts_dir.glob("*.md"))) == N
    assert not list(ws.workspace_dir.rglob("*.tmp"))


def test_lock_is_reentrant_excludes_threads_and_survives_a_killed_holder(tmp_path: Path) -> None:
    order: list[str] = []
    with vault_lock(tmp_path):
        with vault_lock(tmp_path):
            pass
        t = threading.Thread(target=lambda: vault_lock(tmp_path).__enter__().__exit__() or order.append("thread"))
        t.start()
        time.sleep(0.15)
        order.append("main")
    t.join(10)
    assert order == ["main", "thread"]

    ctx = mp.get_context("spawn")
    ready = ctx.Event()
    p = ctx.Process(target=_holder, args=(str(tmp_path), ready))
    p.start()
    assert ready.wait(30)
    start = time.monotonic()
    with pytest.raises(locking.VaultLockTimeout), vault_lock(tmp_path, timeout=0.3):
        pytest.fail("Entered while another process held the lock")
    assert time.monotonic() - start < 5
    p.kill()
    p.join(10)
    with vault_lock(tmp_path, timeout=10) as lk:  # the kernel released the dead holder's lock
        assert lk._state.fh is not None


def test_atomic_write_keeps_symlink_and_cleans_up(tmp_path: Path) -> None:
    real = tmp_path / "real.md"
    real.write_text("old", encoding="utf-8")
    link = tmp_path / "link.md"
    try:
        os.symlink(real, link)
    except OSError:
        link = real
    write_text_atomic(link, "yeni içerik\n")
    assert real.read_text(encoding="utf-8") == "yeni içerik\n"
    assert link == real or link.is_symlink()
    assert not list(tmp_path.glob("*.tmp"))


def test_damaged_index_is_explained_and_repaired(tmp_path: Path) -> None:
    ws = initialize_workspace(tmp_path, project_name="dmg")
    ws.remember("The staging server listens on port 4005.")
    for suffix in ("-wal", "-shm"):
        Path(str(ws.sqlite_path) + suffix).unlink(missing_ok=True)
    ws.sqlite_path.write_bytes(b"garbage" * 500)

    out: list[str] = []
    assert main(["recall", "staging port", "--dir", str(tmp_path)], output_fn=out.append) == 2
    assert "exomind doctor --fix" in out[0] and "safe" in out[0]

    main(["doctor", "--fix", "--dir", str(tmp_path)], output_fn=lambda _s: None)
    out.clear()
    assert main(["recall", "staging port", "--dir", str(tmp_path)], output_fn=out.append) == 0
    assert "4005" in "\n".join(out)


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("exomind_recall", {"query": "deploy key staging"}),
        ("exomind_list", {}),
        ("exomind_context", {"redact": False}),
    ],
)
def test_remote_tools_always_redact_secrets(tmp_path: Path, tool: str, args: dict) -> None:
    ws = initialize_workspace(tmp_path, project_name="sec")
    secret = "sk-abcdefghijklmnopqrstuvwxyz123456"
    ws.remember(f"Deploy key for staging is {secret} for now.")
    remote = str(ExoMindMCPServer(tmp_path, remote_mode=True)._call_tool(tool, args))
    assert "staging" in remote and secret not in remote
    if tool != "exomind_context":
        assert secret in str(ExoMindMCPServer(tmp_path)._call_tool(tool, args))


@pytest.mark.parametrize(
    "secret",
    [
        "sk_" + "live_" + "a1B2" * 6,
        "AKIA" + "ABCD1234" * 2,
        "glpat-" + "x1Y2" * 5,
        "hf_" + "Ab12" * 9,
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEabc\n-----END RSA PRIVATE KEY-----",
    ],
)
def test_more_secret_formats_are_redacted(secret: str) -> None:
    out, n = redact_secrets(f"before {secret} after")
    assert n == 1 and out == "before [REDACTED] after"


def test_connection_url_password_is_redacted_and_plain_text_is_kept() -> None:
    assert redact_secrets("postgres://app:hunter2@db:5432/x")[0] == "postgres://app:[REDACTED]@db:5432/x"
    assert redact_secrets("redis://:hunter2@db")[0] == "redis://:[REDACTED]@db"
    assert redact_secrets("postgres://u:p@ss@db")[0] == "postgres://u:[REDACTED]@db"
    for text in (
        "http://localhost:3000,me@x.com",
        "sk-learn-pipeline-components-guide",
        "a -----BEGIN PRIVATE KEY----- header marks a secret file, so never commit it",
        "password: required field",
    ):
        assert redact_secrets(text) == (text, 0)
    plain = "See https://www.exomind.tr:443/docs, sk_learn_pipeline and card_app_t1_b0259274"
    assert redact_secrets(plain) == (plain, 0)


@pytest.mark.parametrize("name", ["STRIPE_API_KEY", "AWS_SECRET_ACCESS_KEY", "client_secret", "password"])
def test_prefixed_assignments_are_redacted(name: str) -> None:
    out, _n = redact_secrets(f"{name}=Zx9aZx9aZx9aZx9a end")
    assert "Zx9a" not in out and out.endswith("end")
    assert "P@ss" not in redact_secrets('"password": "P@ssw0rd!"')[0]


def test_damaged_pages_are_explained_too(tmp_path: Path) -> None:
    ws = initialize_workspace(tmp_path, project_name="pages")
    for i in range(30):
        ws.remember(f"Fact {i}: host{i} listens on port {4000 + i}.")
    import sqlite3

    with sqlite3.connect(ws.sqlite_path) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    data = bytearray(ws.sqlite_path.read_bytes())
    data[4096:] = b"\xff" * (len(data) - 4096)
    ws.sqlite_path.write_bytes(bytes(data))
    for suffix in ("-wal", "-shm"):
        Path(str(ws.sqlite_path) + suffix).unlink(missing_ok=True)
    out: list[str] = []
    assert main(["recall", "host3 port", "--dir", str(tmp_path)], output_fn=out.append) == 2
    assert "exomind doctor --fix" in out[-1]


def test_hook_waits_share_one_budget(tmp_path: Path) -> None:
    ctx = mp.get_context("spawn")
    ready = ctx.Event()
    p = ctx.Process(target=_holder, args=(str(tmp_path), ready))
    p.start()
    try:
        assert ready.wait(30)
        locking.set_total_wait_budget(0.5)
        start = time.monotonic()
        for _ in range(6):
            with pytest.raises(locking.VaultLockTimeout), vault_lock(tmp_path):
                pytest.fail("Entered while another process held the lock")
        assert time.monotonic() - start < 2
    finally:
        locking.set_total_wait_budget(None)
        p.kill()
        p.join(10)


def _is_free(workspace_dir: Path) -> bool:
    got: list[bool] = []

    def probe() -> None:
        try:
            with vault_lock(workspace_dir, timeout=0.05):
                got.append(True)
        except locking.VaultLockTimeout:
            got.append(False)

    t = threading.Thread(target=probe)
    t.start()
    t.join()
    return got[0]


def test_reconcile_holds_the_lock_and_note_indexing_does_not(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import exomind.doctor as doctor
    import exomind.vault_index as vault_index

    ws = initialize_workspace(tmp_path, project_name="scope")
    ws.remember("Always run the tests.", force_rule=True)
    free: dict[str, bool] = {}
    real_cards, real_docs = doctor._sync_cards_from_markdown, vault_index.sync_vault_docs
    monkeypatch.setattr(
        doctor,
        "_sync_cards_from_markdown",
        lambda w: (free.__setitem__("cards", _is_free(w.workspace_dir)), real_cards(w))[1],
    )
    monkeypatch.setattr(
        vault_index,
        "sync_vault_docs",
        lambda w: (free.__setitem__("docs", _is_free(w.workspace_dir)), real_docs(w))[1],
    )
    assert reconcile_markdown_if_changed(ws) is not None
    assert free.pop("cards") is False
    sync_workspace(ws)
    assert free == {"cards": False, "docs": True}


def test_recall_never_revives_a_card_forgotten_meanwhile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import exomind.pipeline as pipeline

    ws = initialize_workspace(tmp_path, project_name="race")
    gone = ws.remember("The staging server listens on port 4005.")
    kept = ws.remember("The staging server runs Debian.")
    real = pipeline.create_offline_pipeline
    monkeypatch.setattr(
        pipeline, "create_offline_pipeline", lambda **kw: (ws.forget_card(gone.card_id), real(**kw))[1]
    )
    ws.recall("staging server port")
    assert [c.card_id for c in ws.list_cards()] == [kept.card_id]
    assert ws.sqlite_store.get_card(kept.card_id).retrieval_count > 0


def test_atomic_write_read_only_target_leaves_no_temp_file(tmp_path: Path) -> None:
    target = tmp_path / "ro.md"
    target.write_text("old", encoding="utf-8")
    os.chmod(target, 0o444)
    try:
        write_text_atomic(target, "new")
    except PermissionError:
        pass
    os.chmod(target, 0o644)
    assert [p.name for p in tmp_path.iterdir()] == ["ro.md"]


@pytest.mark.parametrize("promoted_by_old_version", [False, True])
def test_card_recalled_twice_stays_one_card_and_can_be_forgotten(
    tmp_path: Path, promoted_by_old_version: bool
) -> None:
    ws = initialize_workspace(tmp_path, project_name="twice")
    card = ws.remember("bought a new laptop yesterday")
    assert card.tier.value == "episodic"
    for _ in range(3):
        ws.recall("new laptop")
        sync_workspace(ws)
    if promoted_by_old_version:
        row = ws.sqlite_store.get_card(card.card_id)
        row.tier = type(row.tier).SEMANTIC
        ws.sqlite_store.upsert_card(row)
        sync_workspace(ws)
        ws.sqlite_store.upsert_card(row)
    assert len(list(ws.cards_dir.rglob("*.md"))) == 1
    assert ws.sqlite_store.get_card(card.card_id).retrieval_count >= 3
    ws.forget_card(card.card_id)
    sync_workspace(ws)
    assert ws.list_cards() == []


def test_redaction_is_linear_on_hostile_input() -> None:
    for chunk in ("sk-", "a://b:", "password=", "-----BEGIN PRIVATE KEY-----", "secret_"):
        start = time.perf_counter()
        redact_secrets(chunk * (200_000 // len(chunk)))
        assert time.perf_counter() - start < 5, chunk


def test_edited_note_is_not_indexed_twice(tmp_path: Path) -> None:
    from exomind.vault_index import search_vault_docs, sync_vault_docs

    ws = initialize_workspace(tmp_path, project_name="notes")
    note = tmp_path / "zeplin.md"
    for i, body in enumerate(("zeplin rezervasyonu salı", "zeplin rezervasyonu cuma günü sabah")):
        note.write_text(f"# Zeplin\n\n{body}\n", encoding="utf-8")
        os.utime(note, (1_700_000_000 + i, 1_700_000_000 + i))
        sync_vault_docs(ws)
    hits = [h for h in search_vault_docs(ws, "zeplin rezervasyonu") if h.path.endswith("zeplin.md")]
    assert len(hits) == 1 and "cuma" in hits[0].snippet
