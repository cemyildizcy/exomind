"""Cross-process vault write lock and atomic text writes.

Several agents (Claude Code, Codex, the MCP server, hooks, the CLI) write one vault at the same time. The
Markdown files are updated by read-modify-write, so without a lock the last writer silently dropped the
others' handoffs and threads. The lock is an OS file lock: the kernel releases it when a process dies, so a
crash can never leave a stale lock behind.
"""

from __future__ import annotations

import errno
import functools
import os
import secrets
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

DEFAULT_LOCK_TIMEOUT_S = 30.0
# Lifecycle hooks are killed by the harness after 5-20s and take the lock several times, so this is the
# budget for ALL waits of the hook process together.
HOOK_LOCK_TIMEOUT_S = 3.0

_timeout_s = DEFAULT_LOCK_TIMEOUT_S
_wait_budget_s: float | None = None
_registry_guard = threading.Lock()
_registry: dict[str, "_LockState"] = {}


class _LockState:
    def __init__(self) -> None:
        self.rlock = threading.RLock()
        self.depth = 0
        self.fh: Any = None


class VaultLockTimeout(TimeoutError):
    """Raised when another writer holds the vault lock past the wait budget."""

    def __init__(self, message: str = "Memory is busy, nothing was written, try again.") -> None:
        super().__init__(message)


def set_total_wait_budget(seconds: float | None) -> float | None:
    """Set the total vault lock wait limit and return the previous budget."""
    global _wait_budget_s
    previous = _wait_budget_s
    _wait_budget_s = None if seconds is None else max(0.0, float(seconds))
    return previous


def _spend_wait_budget(seconds: float) -> None:
    global _wait_budget_s
    if _wait_budget_s is not None:
        _wait_budget_s = max(0.0, _wait_budget_s - seconds)


if os.name == "nt":
    import msvcrt

    def _try_lock(fh: Any) -> bool:
        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                return False
            raise

    def _unlock(fh: Any) -> None:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(fh: Any) -> bool:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                return False
            raise

    def _unlock(fh: Any) -> None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class vault_lock:
    """Re-entrant (per thread) exclusive lock on one workspace, shared by all processes on this machine."""

    def __init__(self, workspace_dir: Path | str, *, timeout: float | None = None) -> None:
        self.path = Path(workspace_dir) / "session-state" / "vault.lock"
        self.timeout = timeout
        # Not the lock file itself: on Windows its realpath varies while other processes open it.
        key = os.path.normcase(os.path.realpath(workspace_dir))
        with _registry_guard:
            self._state = _registry.setdefault(key, _LockState())
        self._entered = 0

    def __enter__(self) -> "vault_lock":
        start = time.monotonic()
        try:
            return self._acquire()
        finally:
            _spend_wait_budget(time.monotonic() - start)

    def _acquire(self) -> "vault_lock":
        wait = _timeout_s if self.timeout is None else self.timeout
        if _wait_budget_s is not None:
            wait = min(wait, _wait_budget_s)
        deadline = time.monotonic() + wait
        st = self._state
        if not st.rlock.acquire(timeout=wait):
            raise VaultLockTimeout()
        try:
            if st.depth == 0:
                st.fh = self._acquire_file(deadline)
        except BaseException:
            st.rlock.release()
            raise
        self._entered += 1
        st.depth += 1
        return self

    def _acquire_file(self, deadline: float) -> Any:
        fh: Any = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fh = open(self.path, "a+b")
            while not _try_lock(fh):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise VaultLockTimeout()
                time.sleep(min(0.01, remaining))
            held, fh = fh, None
            return held
        except VaultLockTimeout:
            raise
        except OSError:  # e.g. a filesystem without lock support: go on unlocked
            return None
        finally:
            if fh is not None:
                fh.close()

    def __exit__(self, *exc: Any) -> None:
        if not self._entered:
            return
        self._entered -= 1
        st = self._state
        st.depth -= 1
        try:
            if st.depth == 0 and st.fh is not None:
                fh, st.fh = st.fh, None
                try:
                    _unlock(fh)
                except OSError:
                    pass
                finally:
                    fh.close()
        finally:
            st.rlock.release()


def vault_locked(fn: F) -> F:
    """Run ``fn(ws, ...)`` (or a workspace method) while holding the lock of ``ws``."""

    @functools.wraps(fn)
    def wrapper(ws: Any, *args: Any, **kwargs: Any) -> Any:
        with vault_lock(ws.workspace_dir):
            return fn(ws, *args, **kwargs)

    return wrapper  # type: ignore[return-value]


def write_text_atomic(path: Path | str, text: str) -> None:
    """Replace ``path`` in one step so a reader or a crash never sees a half-written file.

    Newline translation, file mode and symlinks behave exactly like ``Path.write_text``. When the file cannot
    be replaced because another program holds it open (Windows), it is written in place instead.
    """
    target = Path(os.path.realpath(path))
    tmp = target.with_name(f".{secrets.token_hex(4)}.tmp")  # short: Windows paths may be near 260 characters
    try:
        try:
            fh = open(tmp, "w", encoding="utf-8")
        except OSError:
            target.write_text(text, encoding="utf-8")
            return
        with fh:
            fh.write(text)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        if target.exists():
            try:
                shutil.copymode(target, tmp)
            except OSError:
                pass
        for attempt in range(8):
            try:
                os.replace(tmp, target)
                return
            except PermissionError:
                time.sleep(0.015 * (attempt + 1))
        target.write_text(text, encoding="utf-8")
    finally:
        try:
            if tmp.exists():
                os.chmod(tmp, 0o600)  # copied from a read-only target: Windows cannot delete it otherwise
                tmp.unlink()
        except OSError:
            pass
