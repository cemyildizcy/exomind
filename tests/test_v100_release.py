"""v1.0.0: parallel agents never lose each other's writes, damaged index is explained, remote output is redacted."""

from __future__ import annotations

import multiprocessing as mp
import os
import threading
import time
from pathlib import Path

import pytest

from exomind.cli import main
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
    with vault_lock(tmp_path, timeout=0.3) as lk:  # busy: goes on without the lock instead of hanging
        assert lk._state.fh is None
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
    plain = "See https://www.exomind.tr:443/docs, sk_learn_pipeline and card_app_t1_b0259274"
    assert redact_secrets(plain) == (plain, 0)
