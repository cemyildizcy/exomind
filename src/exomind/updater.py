"""Self-update, schema migration, pre-migration SHA-256 snapshots, and safe rollback for ExoMind."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Sequence

import yaml

from exomind import __version__
from exomind.vault_index import resolve_workspace_path

CURRENT_SCHEMA_VERSION: int = 2
PYPI_URL: str = "https://pypi.org/pypi/exomind/json"
DEFAULT_TTL_HOURS: int = 24
PYPI_TIMEOUT_SECONDS: float = 2.0
MAX_BACKUP_SNAPSHOTS: int = 10

_MARKER_START = "<!-- exomind:hooks:start -->"
_MARKER_END = "<!-- exomind:hooks:end -->"

_MANAGED_AGENT_RELPATHS: tuple[str, ...] = (
    ".claude/settings.json",
    "CLAUDE.md",
    "AGENTS.md",
    ".cursor/rules/exomind.mdc",
    ".cursor/mcp.json",
    ".mcp.json",
    ".codex/hooks.json",
    ".codex/config.toml",
    ".opencode/plugins/exomind.js",
    ".hermes/exomind-hooks.yaml",
    ".agents/hooks.json",
    ".agents/skills/exomind/SKILL.md",
)

_SANCTUARY_FILENAMES: frozenset[str] = frozenset(
    {
        "Core.md",
        "Rules.md",
        "Goals.md",
        "Last-Session.md",
        "Threads.md",
        "Journal.md",
        "memory.sqlite",
        "memory.sqlite-wal",
        "memory.sqlite-shm",
    }
)
_SANCTUARY_DIR_PARTS: frozenset[str] = frozenset(
    {"cards", "daily", "knowledge", "receipts", "archive"}
)

_SEMVER_RE = re.compile(
    r"^\s*v?(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:[-.]?(a|alpha|b|beta|rc|dev|post)(\d*))?.*$",
    re.IGNORECASE,
)


def _utc_now(now_dt: datetime | None = None) -> datetime:
    return now_dt if now_dt is not None else datetime.now(timezone.utc)


def _utc_iso(now_dt: datetime | None = None) -> str:
    return _utc_now(now_dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc_iso(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        cleaned = ts.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _parse_semver(version: str) -> tuple[int, int, int, int, str]:
    """Pure-stdlib semver parser supporting pre-release suffixes (e.g., 0.4.0rc1 < 0.4.0)."""
    m = _SEMVER_RE.match(str(version or "").strip())
    if not m:
        return (0, 0, 0, 0, str(version or ""))
    major = int(m.group(1) or 0)
    minor = int(m.group(2) or 0)
    patch = int(m.group(3) or 0)
    pre_tag = (m.group(4) or "").lower()
    pre_num = m.group(5) or ""
    if not pre_tag:
        pre_rank = 1
        pre_suffix = ""
    elif pre_tag == "post":
        pre_rank = 2
        pre_suffix = f"post{pre_num.zfill(4)}"
    else:
        pre_rank = 0
        pre_suffix = f"{pre_tag}{pre_num.zfill(4)}"
    return (major, minor, patch, pre_rank, pre_suffix)


def compare_versions(v1: str, v2: str) -> int:
    """Return -1 if v1 < v2, 0 if equal, 1 if v1 > v2."""
    p1 = _parse_semver(v1)
    p2 = _parse_semver(v2)
    if p1 < p2:
        return -1
    if p1 > p2:
        return 1
    return 0


def is_update_check_disabled() -> bool:
    """Return True if user opted out via EXOMIND_NO_UPDATE_CHECK=1."""
    val = os.environ.get("EXOMIND_NO_UPDATE_CHECK", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def version_file_path(project_root: Path | str) -> Path:
    return Path(project_root) / ".exomind" / "version.json"


def migration_lock_path(project_root: Path | str) -> Path:
    return Path(project_root) / ".exomind" / ".migration.lock"


def backups_dir_path(project_root: Path | str) -> Path:
    return Path(project_root) / ".exomind" / "backups"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_sanctuary_relpath(relpath: str) -> bool:
    """Return True if ``relpath`` refers to a protected user-authored memory file."""
    norm = relpath.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    norm = norm.lstrip("/")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return False
    if parts[0] != ".exomind":
        return False
    if len(parts) >= 3:
        if parts[-1] in _SANCTUARY_FILENAMES:
            return True
        if any(p in _SANCTUARY_DIR_PARTS for p in parts[2:]):
            return True
    return False


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if sys.platform == "win32":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong(0)
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return int(code.value) == STILL_ACTIVE
            return False
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def detect_installed_mcp_targets(project_root: Path | str) -> list[str]:
    """Return relative paths of MCP config files that contain an ExoMind server entry."""
    root = Path(project_root)
    targets: list[str] = []
    for rel in (".mcp.json", ".cursor/mcp.json"):
        p = root / rel
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict) and isinstance(data.get("mcpServers"), dict) and "exomind" in data["mcpServers"]:
                    targets.append(rel)
            except Exception:
                if '"exomind"' in p.read_text(encoding="utf-8", errors="replace"):
                    targets.append(rel)
    codex_toml = root / ".codex" / "config.toml"
    if codex_toml.exists():
        txt = codex_toml.read_text(encoding="utf-8", errors="replace")
        if "[mcp_servers.exomind]" in txt:
            targets.append(".codex/config.toml")
    return targets


def _default_version_state(
    *,
    schema_version: int = CURRENT_SCHEMA_VERSION,
    package_version: str = __version__,
    installed_agents: Sequence[str] = (),
    mcp_targets: Sequence[str] = (),
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    now_iso = _utc_iso(now_dt)
    return {
        "schema_version": schema_version,
        "package_version": package_version,
        "created_at_utc": now_iso,
        "migrated_at_utc": now_iso,
        "migration_in_progress": False,
        "last_backup_id": None,
        "installed_agents": list(installed_agents),
        "mcp_targets": list(mcp_targets),
        "update_check": {
            "latest_version": None,
            "checked_at_utc": None,
            "ttl_hours": DEFAULT_TTL_HOURS,
            "dismissed_version": None,
            "last_error": None,
        },
    }


def read_version_state(project_root: Path | str) -> dict[str, Any]:
    """Read `.exomind/version.json`, or infer v0.3.x legacy state (schema_version=1) if absent."""
    vpath = version_file_path(project_root)
    if not vpath.exists():
        state = _default_version_state(schema_version=1, package_version="0.3.x")
        state["created_at_utc"] = None
        state["migrated_at_utc"] = None
        state["legacy_inferred"] = True
        return state
    data = json.loads(vpath.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid version.json format at {vpath}: expected JSON object.")
    data.setdefault("schema_version", 1)
    data.setdefault("package_version", "0.3.x")
    data.setdefault("migration_in_progress", False)
    data.setdefault("last_backup_id", None)
    data.setdefault("installed_agents", [])
    data.setdefault("mcp_targets", [])
    uc = data.setdefault("update_check", {})
    if not isinstance(uc, dict):
        uc = {}
        data["update_check"] = uc
    uc.setdefault("latest_version", None)
    uc.setdefault("checked_at_utc", None)
    uc.setdefault("ttl_hours", DEFAULT_TTL_HOURS)
    uc.setdefault("dismissed_version", None)
    uc.setdefault("last_error", None)
    return data


def write_version_state(project_root: Path | str, state: dict[str, Any]) -> Path:
    """Atomically write `.exomind/version.json` (stripping transient helper keys)."""
    vpath = version_file_path(project_root)
    vpath.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in state.items() if k != "legacy_inferred"}
    vpath.write_text(json.dumps(clean, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return vpath


def init_version_state(
    project_root: Path | str,
    *,
    installed_agents: Sequence[str] = (),
    mcp_targets: Sequence[str] = (),
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Initialize `.exomind/version.json` with CURRENT_SCHEMA_VERSION and current package version."""
    state = _default_version_state(
        schema_version=CURRENT_SCHEMA_VERSION,
        package_version=__version__,
        installed_agents=installed_agents,
        mcp_targets=mcp_targets,
        now_dt=now_dt,
    )
    write_version_state(project_root, state)
    return state


def get_cached_update_status(project_root: Path | str) -> dict[str, Any]:
    """Strictly local disk read of `.exomind/version.json` — ZERO network I/O, < 1ms."""
    if is_update_check_disabled():
        return {
            "status": "disabled",
            "current_version": __version__,
            "latest_version": None,
            "dismissed_version": None,
            "notice": None,
        }

    vpath = version_file_path(project_root)
    if not vpath.exists():
        return {
            "status": "unknown",
            "current_version": __version__,
            "latest_version": None,
            "dismissed_version": None,
            "notice": None,
        }

    try:
        state = read_version_state(project_root)
    except Exception:
        return {
            "status": "unknown",
            "current_version": __version__,
            "latest_version": None,
            "dismissed_version": None,
            "notice": None,
        }

    uc = state.get("update_check", {}) if isinstance(state.get("update_check"), dict) else {}
    latest = uc.get("latest_version")
    dismissed = uc.get("dismissed_version")

    if not latest or not isinstance(latest, str):
        return {
            "status": "unknown",
            "current_version": __version__,
            "latest_version": None,
            "dismissed_version": dismissed,
            "notice": None,
        }

    cmp_res = compare_versions(latest, __version__)
    if cmp_res > 0:
        if dismissed and str(dismissed).strip() == latest.strip():
            return {
                "status": "dismissed",
                "current_version": __version__,
                "latest_version": latest,
                "dismissed_version": dismissed,
                "notice": None,
            }
        notice = (
            f"Update available: exomind {__version__} -> {latest} — "
            f"run `exomind update` (or `exomind update --dismiss {latest}`)."
        )
        return {
            "status": "available",
            "current_version": __version__,
            "latest_version": latest,
            "dismissed_version": dismissed,
            "notice": notice,
        }
    if cmp_res == 0:
        return {
            "status": "up_to_date",
            "current_version": __version__,
            "latest_version": latest,
            "dismissed_version": dismissed,
            "notice": None,
        }
    return {
        "status": "ahead",
        "current_version": __version__,
        "latest_version": latest,
        "dismissed_version": dismissed,
        "notice": None,
    }


def check_pypi_update(
    project_root: Path | str,
    *,
    force: bool = False,
    timeout: float = PYPI_TIMEOUT_SECONDS,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Check PyPI for a newer exomind version with 24h TTL caching and offline safety."""
    if is_update_check_disabled():
        return {
            "status": "disabled",
            "current_version": __version__,
            "latest_version": None,
            "cached": False,
            "error": None,
        }

    dt = _utc_now(now_dt)
    root = Path(project_root)
    exomind_dir = root / ".exomind"
    state: dict[str, Any] | None = None
    if version_file_path(root).exists():
        try:
            state = read_version_state(root)
        except Exception:
            state = None

    if not force and state is not None:
        uc = state.get("update_check", {})
        latest = uc.get("latest_version")
        checked_dt = _parse_utc_iso(uc.get("checked_at_utc"))
        ttl_hours = int(uc.get("ttl_hours") or DEFAULT_TTL_HOURS)
        # a cached 'latest' older than the running package is stale by definition (we just upgraded)
        fresh_enough = bool(latest) and compare_versions(str(latest), __version__) >= 0
        if fresh_enough and checked_dt is not None and (dt - checked_dt) < timedelta(hours=ttl_hours):
            cached_res = get_cached_update_status(root)
            cached_res["cached"] = True
            cached_res["error"] = None
            return cached_res

    try:
        req = urllib.request.Request(
            PYPI_URL,
            headers={"User-Agent": f"exomind/{__version__}", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        latest_version = str(payload["info"]["version"]).strip()
        if not latest_version:
            raise ValueError("Empty version string returned from PyPI.")
    except Exception as exc:
        if exomind_dir.is_dir():
            try:
                cur_state = state if state is not None else read_version_state(root)
                cur_state.setdefault("update_check", {})
                cur_state["update_check"]["last_error"] = str(exc)
                if version_file_path(root).exists():
                    write_version_state(root, cur_state)
            except Exception:
                pass
        # offline: fall back to the last known answer (explicit `exomind update` now always forces a fetch)
        if state is not None and (state.get("update_check") or {}).get("latest_version"):
            try:
                cached_res = get_cached_update_status(root)
                if cached_res.get("status") == "available":  # never claim "up to date" while offline
                    cached_res["cached"] = True
                    cached_res["error"] = str(exc)
                    return cached_res
            except Exception:
                pass
        return {
            "status": "unavailable",
            "current_version": __version__,
            "latest_version": None,
            "cached": False,
            "error": str(exc),
        }

    dismissed: str | None = None
    if exomind_dir.is_dir():
        try:
            cur_state = state if state is not None else read_version_state(root)
            uc = cur_state.setdefault("update_check", {})
            uc["latest_version"] = latest_version
            uc["checked_at_utc"] = _utc_iso(dt)
            uc.setdefault("ttl_hours", DEFAULT_TTL_HOURS)
            uc["last_error"] = None
            dismissed = uc.get("dismissed_version")
            write_version_state(root, cur_state)
        except Exception:
            pass

    cmp_res = compare_versions(latest_version, __version__)
    if cmp_res > 0:
        if dismissed and str(dismissed).strip() == latest_version:
            status = "dismissed"
            notice = None
        else:
            status = "available"
            notice = (
                f"Update available: exomind {__version__} -> {latest_version} — "
                f"run `exomind update` (or `exomind update --dismiss {latest_version}`)."
            )
    elif cmp_res == 0:
        status = "up_to_date"
        notice = None
    else:
        status = "ahead"
        notice = None

    return {
        "status": status,
        "current_version": __version__,
        "latest_version": latest_version,
        "dismissed_version": dismissed,
        "notice": notice,
        "cached": False,
        "error": None,
    }


def dismiss_update_version(project_root: Path | str, version: str) -> dict[str, Any]:
    """Record ``dismissed_version`` in `.exomind/version.json` to suppress passive session-start notices."""
    clean_ver = version.strip()
    if not clean_ver:
        raise ValueError("Dismiss version cannot be empty.")
    root = Path(project_root)
    state = read_version_state(root)
    if state.get("legacy_inferred"):
        state["schema_version"] = CURRENT_SCHEMA_VERSION
        state["package_version"] = __version__
        state["created_at_utc"] = _utc_iso()
        state["migrated_at_utc"] = _utc_iso()
    state.setdefault("update_check", {})
    state["update_check"]["dismissed_version"] = clean_ver
    vpath = write_version_state(root, state)
    return {"dismissed_version": clean_ver, "version_file": str(vpath)}


def is_editable_install() -> bool:
    """Detect whether exomind is installed in editable / local source-checkout mode."""
    try:
        dist = importlib.metadata.distribution("exomind")
        raw = dist.read_text("direct_url.json")
        if raw:
            info = json.loads(raw)
            dir_info = info.get("dir_info")
            if isinstance(dir_info, dict) and dir_info.get("editable") is True:
                return True
    except Exception:
        pass

    pkg_root = Path(__file__).resolve().parents[2]
    pyproject = pkg_root / "pyproject.toml"
    if pyproject.exists():
        try:
            text = pyproject.read_text(encoding="utf-8", errors="replace")
            if 'name = "exomind"' in text:
                return True
        except Exception:
            pass
    return False


def detect_package_installer() -> str:
    """Return ``"uv-tool"``, ``"pipx"``, or ``"pip"`` based on the active interpreter prefix."""
    prefix = str(sys.prefix).replace("\\", "/").lower()
    env_dir = Path(sys.prefix)
    # v0.7.4: detect by the installer's own receipt, not by path. The Windows default uv tool dir is
    # %APPDATA%\uv\data\tools (no "/uv/tools/"), and UV_TOOL_DIR / PIPX_HOME can point anywhere; such installs
    # were treated as pip, and the update ran `python -m pip` in a pip-less env and failed.
    if ((env_dir / "uv-receipt.toml").is_file() or "/uv/tools/" in prefix or "/uv/data/tools/" in prefix) and shutil.which("uv"):
        return "uv-tool"
    if ((env_dir / "pipx_metadata.json").is_file() or "/pipx/venvs/" in prefix) and shutil.which("pipx"):
        return "pipx"
    if not _env_has_pip() and shutil.which("uv"):
        return "uv-pip"
    return "pip"


def _env_has_pip() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("pip") is not None
    except Exception:
        return True


_SUBPROCESS_TEXT = {"capture_output": True, "text": True, "encoding": "utf-8", "errors": "replace", "check": False}


def _uv_tool_receipt() -> dict[str, Any]:
    """Read ``uv-receipt.toml`` of the running uv tool env (extras / --with requirements), best effort."""
    try:
        import tomllib

        path = Path(sys.prefix) / "uv-receipt.toml"
        if path.is_file():
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            tool = data.get("tool")
            return tool if isinstance(tool, dict) else {}
    except Exception:
        pass
    return {}


def _uv_tool_install_command(target: str, refresh: bool, *, reinstall: bool = False) -> list[str]:
    """In-place pinned upgrade of the uv tool env: ``uv pip install --python <tool env python> exomind[extras]==X``.

    v0.7.4 E2E (real Windows, MCP server running): ``uv tool install exomind==X`` -- with or without
    ``--force`` -- sees a changed requirement and RECREATES the tool env. The running MCP server holds the env's
    ``Scripts\\python.exe``, so uv removed ``Lib\\site-packages``, failed on the locked Scripts dir (os error 5),
    and exomind was gone. ``uv pip install`` into the existing env replaces only the package (like pip), never
    the env or its interpreter, and leaves ``uv-receipt.toml`` unpinned so a later ``uv tool upgrade`` works.
    The receipt's extras are kept; ``--with`` packages stay installed because the env is not rebuilt.
    """
    rec = _uv_tool_receipt()
    extras: list[str] = []
    for req in rec.get("requirements") or []:
        if isinstance(req, dict) and str(req.get("name") or "").strip() == "exomind":
            extras = [str(e) for e in (req.get("extras") or []) if str(e).strip()]
    spec = f"exomind[{','.join(extras)}]=={target}" if extras else f"exomind=={target}"
    cmd = ["uv", "pip", "install", "--python", sys.executable, "--upgrade", spec]
    if reinstall:
        cmd.extend(["--reinstall-package", "exomind"])
    if refresh:
        cmd.append("--refresh")
    return cmd


def _build_upgrade_command(
    installer: str | None = None, *, target: str | None = None, refresh: bool = False
) -> list[str]:
    """Build the package upgrade argv for the detected installer.

    v0.7.4 (U1): with ``target`` the install is PINNED (``exomind==<target>``) so a stale index / CDN cache
    can no longer resolve the old version and exit 0 as a silent no-op; ``refresh`` adds the installer's
    cache bypass for the single retry. No installer path ever uses ``--force`` (gate B1).
    """
    kind = installer or detect_package_installer()
    spec = f"exomind=={target}" if target else "exomind"
    if kind == "uv-tool":
        if not target:
            return ["uv", "tool", "upgrade", "exomind"]
        return _uv_tool_install_command(target, refresh)
    if kind == "pipx":
        if not target:
            return ["pipx", "upgrade", "exomind"]
        # in-place pinned upgrade inside the pipx venv (no venv rebuild)
        return ["pipx", "runpip", "exomind", "install", "--upgrade", spec, *(["--no-cache-dir"] if refresh else [])]
    if kind == "uv-pip":
        return _build_uv_pip_fallback_command(target=target, refresh=refresh)
    return [sys.executable, "-m", "pip", "install", "--upgrade", spec, *(["--no-cache-dir"] if refresh else [])]


def _build_uv_pip_fallback_command(*, target: str | None = None, refresh: bool = False) -> list[str]:
    spec = f"exomind=={target}" if target else "exomind"
    return ["uv", "pip", "install", "--python", sys.executable, "--upgrade", spec, *(["--refresh"] if refresh else [])]


_VERSION_IN_TEXT_RE = re.compile(r"(\d+\.\d+\.\d+(?:[.\-+]?[0-9A-Za-z.]+)?)")
_LOCKED_EXE_MARKERS = (
    "winerror 32",
    "winerror 5",
    "os error 32",
    "os error 5",
    "being used by another process",
    "access is denied",
    "permissionerror",
    "erişim engellendi",
    "başka bir işlem tarafından kullanıldığından",
)
_STALE_INDEX_MARKERS = ("no matching distribution", "could not find a version", "no solution found", "not found in the package registry")
_VERSION_PROBE_CODE = "import importlib.metadata as m; print(m.version('exomind'))"


def _probe_installed_version(installer: str = "pip") -> str | None:
    """Installed exomind version as seen by a FRESH process of THIS environment's interpreter.

    (gate a: ``shutil.which("exomind")`` could find another install earlier on PATH; the running tool/venv
    interpreter is always the environment that was just upgraded.)
    """
    try:
        proc = subprocess.run([sys.executable, "-c", _VERSION_PROBE_CODE], timeout=60, **_SUBPROCESS_TEXT)
    except Exception:
        return None
    m = _VERSION_IN_TEXT_RE.search(f"{proc.stdout or ''}")
    return m.group(1) if m else None


_LOCKED_HELP = (
    "the exomind executable is locked by a running process (an MCP server or an agent hook of an open "
    "Claude/Codex/Antigravity session). Close your agents, then run `exomind update --yes` again."
)


def _upgrade_and_verify(installer: str, target: str) -> tuple[bool, str, str, str | None]:
    """Run the pinned upgrade, verify in a fresh process, retry once with cache bypass.

    Returns ``(ok, installer_used, error, installed_version)``.
    """
    used = installer
    installed: str | None = None
    last_err = ""
    for refresh in (False, True):
        proc = subprocess.run(_build_upgrade_command(used, target=target, refresh=refresh), **_SUBPROCESS_TEXT)
        out = f"{proc.stderr or ''}{proc.stdout or ''}"
        if proc.returncode != 0 and used == "pip" and "No module named pip" in out and shutil.which("uv"):
            used = "uv-pip"
            proc = subprocess.run(_build_uv_pip_fallback_command(target=target, refresh=refresh), **_SUBPROCESS_TEXT)
            out = f"{proc.stderr or ''}{proc.stdout or ''}"
        if proc.returncode != 0:
            low = out.lower()
            if any(mk in low for mk in _LOCKED_EXE_MARKERS):
                return False, used, f"Upgrade failed: {_LOCKED_HELP} Details: " + out.strip()[-400:], None
            last_err = out.strip() or f"{used} exited {proc.returncode}"
            if not refresh and any(mk in low for mk in _STALE_INDEX_MARKERS):
                continue  # stale index: retry once with cache bypass
            if refresh:
                return False, used, last_err, None
            continue
        installed = _probe_installed_version(used)
        if installed is not None and compare_versions(installed, target) == 0:
            return True, used, "", installed
        last_err = (
            f"The installer exited successfully but the installed exomind version is {installed or 'unknown'} "
            f"(expected {target}); a stale package index/cache is the usual cause."
        )
    return False, used, last_err + " Retry later or run the pinned install manually.", installed


# ---------------------------------------------------------------------------
# Windows: never replace the package from inside the venv's own exomind.exe (gate B2)
# ---------------------------------------------------------------------------

UPDATE_LOG_NAME = "update.log"


def _running_from_launcher_exe() -> bool:
    """True when this process is the venv/Scripts ``exomind(.exe)`` console launcher (not ``python -m``)."""
    try:
        argv0 = Path(sys.argv[0]) if sys.argv and sys.argv[0] else None
    except Exception:
        return False
    if argv0 is None:
        return False
    return argv0.stem.lower() == "exomind" and argv0.suffix.lower() in ("", ".exe")


def _must_detach_upgrade(installer: str) -> bool:
    forced = os.environ.get("EXOMIND_UPDATE_DETACH", "").strip()
    if forced == "1":
        return True
    if forced == "0":
        return False
    # Windows: pip replaces Scripts\exomind.exe and uv/pipx may rebuild the env (deleting site-packages and the
    # running python) -> never do that from inside the process that is running from that very env.
    return os.name == "nt" and _running_from_launcher_exe()


def update_log_path(project_root: Path | str) -> Path:
    return Path(project_root) / ".exomind" / UPDATE_LOG_NAME


def read_last_update_log(project_root: Path | str) -> dict[str, Any] | None:
    """Last JSON line of ``.exomind/update.log`` (background update result), or ``None``."""
    path = update_log_path(project_root)
    try:
        lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    except OSError:
        return None
    for ln in reversed(lines):
        try:
            obj = json.loads(ln)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("event") == "finished":
            return obj
    return None


# Stdlib-only helper run by the BASE interpreter after the parent exomind.exe has exited. It must not import
# exomind (the package is being replaced underneath it).
_DETACHED_HELPER = r"""
import json, os, subprocess, sys, time
cfg = json.loads(sys.argv[1])
log_path = cfg["log"]
def log(event, **kw):
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **kw}
    try:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass
import re
NO_WINDOW = 0x08000000 if os.name == "nt" else 0
def run(cmd, timeout=900, stdout_only=False):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                           creationflags=NO_WINDOW)
        return p.returncode, (p.stdout or "") if stdout_only else (p.stdout or "") + (p.stderr or "")
    except Exception as exc:
        return 99, str(exc)
def installed():
    # stdout only: a warning on stderr must never be mistaken for the version (-> false failure + rollback)
    rc, out = run([cfg["python"], "-c", "import importlib.metadata as m; print(m.version('exomind'))"], 120, True)
    m = re.search(r"(\d+\.\d+\.\d+(?:[.\-+]?[0-9A-Za-z.]+)?)", out or "")
    return m.group(1) if rc == 0 and m else None
def wait_parent(pid, timeout_s=120):
    if os.name == "nt":
        try:
            import ctypes
            k = ctypes.windll.kernel32
            h = k.OpenProcess(0x00100000, False, int(pid))
            if h:
                k.WaitForSingleObject(h, int(timeout_s * 1000))
                k.CloseHandle(h)
        except Exception:
            time.sleep(3)
    else:
        end = time.time() + timeout_s
        while time.time() < end:
            try:
                os.kill(int(pid), 0)
            except OSError:
                break
            time.sleep(0.2)
    time.sleep(0.5)
def exe_locked(path):
    if not path or not os.path.exists(path):
        return False
    probe = path + ".exomind-lockprobe"
    try:
        os.replace(path, probe)
        os.replace(probe, path)
        return False
    except OSError:
        return True
LOCK_MARKERS = __LOCK_MARKERS__
log("started", target=cfg["target"], current=cfg["current"], pid=os.getpid())
wait_parent(cfg["parent_pid"])
for attempt in range(10):
    if not exe_locked(cfg.get("exe")):
        break
    time.sleep(1.0)
else:
    log("finished", status="failed", version=installed(), error="LOCKED: " + __LOCKED_HELP__)
    sys.exit(2)
ok = False
err = ""
for cmd in cfg["cmds"]:
    rc, out = run(cmd)
    log("install", cmd=cmd, rc=rc, tail=out[-600:])
    if rc == 0 and installed() == cfg["target"]:
        ok = True
        break
    err = out[-600:]
    if any(m in out.lower() for m in LOCK_MARKERS):
        err = "LOCKED: " + __LOCKED_HELP__ + " | " + err
        break
if not ok:
    now = installed()
    if now != cfg["current"] and cfg.get("rollback"):
        # never leave the install broken: put the previous version back
        for rb in cfg["rollback"]:
            rc, out = run(rb)
            log("rollback", cmd=rb, rc=rc, tail=out[-400:], version=installed())
            if installed() == cfg["current"]:
                break
    log("finished", status="failed", version=installed(), expected=cfg["target"], error=err or "version mismatch")
    sys.exit(1)
if cfg.get("migrate"):
    rc, out = run(cfg["migrate"])
    log("migrate", rc=rc, tail=out[-600:])
    if rc != 0:
        log("finished", status="failed", version=installed(), error="migration failed: " + out[-400:])
        sys.exit(1)
log("finished", status="updated", version=installed(), expected=cfg["target"])
"""


def _snapshot_current_wheel(root: Path) -> str | None:
    """Best effort: keep a wheel of the running version so a failed background upgrade can roll back even
    when that version is no longer (or never was) on the index. Returns the wheel dir or ``None``."""
    wheel_dir = root / ".exomind" / "update-rollback"
    try:
        wheel_dir.mkdir(parents=True, exist_ok=True)
        if any(wheel_dir.glob(f"exomind-{__version__}-*.whl")):
            return str(wheel_dir)
        # uv tool envs have no pip: download with the base interpreter's pip instead
        pip_python = sys.executable if _env_has_pip() else str(getattr(sys, "_base_executable", "") or sys.executable)
        proc = subprocess.run(
            [pip_python, "-m", "pip", "download", "--no-deps", "--disable-pip-version-check",
             f"exomind=={__version__}", "-d", str(wheel_dir)],
            timeout=120,
            **_SUBPROCESS_TEXT,
        )
        return str(wheel_dir) if proc.returncode == 0 else None
    except Exception:
        return None


def schedule_detached_upgrade(
    root: Path, target: str, *, migrate_cmd: list[str] | None, installer: str = "pip"
) -> dict[str, Any]:
    """Spawn the stdlib helper (base interpreter) that upgrades AFTER this exomind.exe exits."""
    log_path = update_log_path(root)
    wheel_dir = _snapshot_current_wheel(root)
    cmds = [_build_upgrade_command(installer, target=target, refresh=r) for r in (False, True)]
    rollback = _build_rollback_commands(installer, wheel_dir)
    cfg = {
        "python": sys.executable,  # the env being upgraded (verification runs a FRESH process of it)
        "target": target,
        "current": __version__,
        "parent_pid": os.getpid(),
        "log": str(log_path),
        "exe": str(Path(sys.argv[0]).with_suffix(".exe")) if sys.argv and sys.argv[0] else "",
        "migrate": migrate_cmd,
        "cmds": cmds,
        "rollback": rollback,
        "installer": installer,
    }
    code = _DETACHED_HELPER.replace("__LOCK_MARKERS__", repr(_LOCKED_EXE_MARKERS)).replace(
        "__LOCKED_HELP__", repr(_LOCKED_HELP)
    )
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "cwd": str(root),
    }
    if os.name == "nt":
        kwargs["creationflags"] = 0x00000008 | 0x00000200 | 0x08000000  # DETACHED | NEW_GROUP | NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    # Run the helper on the BASE interpreter: uv/pipx may delete and recreate the tool venv (incl. its python)
    helper_python = str(getattr(sys, "_base_executable", "") or sys.executable)
    if not Path(helper_python).exists():
        helper_python = sys.executable
    proc = subprocess.Popen([helper_python, "-I", "-c", code, json.dumps(cfg)], **kwargs)
    return {"helper_pid": proc.pid, "log": str(log_path)}


def _build_rollback_commands(installer: str, wheel_dir: str | None) -> list[list[str]]:
    """Commands that put the RUNNING version back if the background upgrade could not be verified."""
    cur = __version__
    links = ["--find-links", wheel_dir] if wheel_dir else []
    if installer == "uv-tool":
        links_uv = ["--find-links", wheel_dir] if wheel_dir else []
        return [
            _uv_tool_install_command(cur, False) + links_uv,
            _uv_tool_install_command(cur, False, reinstall=True) + links_uv,
        ]
    if installer == "pipx":
        return [["pipx", "runpip", "exomind", "install", "--force-reinstall", "--no-deps", f"exomind=={cur}", *links]]
    if installer == "uv-pip":
        return [["uv", "pip", "install", "--python", sys.executable, "--reinstall", "--no-deps", f"exomind=={cur}", *links]]
    return [[sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--force-reinstall", "--no-deps",
             f"exomind=={cur}", *links]]

def _build_migrate_command(installer: str, root: Path, project_slug: str | None) -> list[str]:
    """Build the post-upgrade ``--migrate-only`` argv.

    v0.7.4: always the upgraded environment's own interpreter (``python -m exomind``). A PATH lookup of the
    ``exomind`` shim can resolve a DIFFERENT installation earlier on PATH (gate a).
    """
    base: list[str] = [sys.executable, "-m", "exomind"]
    cmd = [*base, "update", "--yes", "--migrate-only", "--dir", str(root)]
    if project_slug:
        cmd.extend(["--project", project_slug])
    return cmd


def create_backup_snapshot(
    project_root: Path | str,
    *,
    from_package_version: str,
    from_schema_version: int,
    to_package_version: str = __version__,
    to_schema_version: int = CURRENT_SCHEMA_VERSION,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Create a SHA-256 verified pre-migration snapshot of managed configs and ExoMind metadata only.

    HARD INVARIANT: Never copies or touches user-authored memory files (Core.md, Rules.md,
    Last-Session.md, Threads.md, Journal.md, cards/, daily/, knowledge/, receipts/, archive/, memory.sqlite).
    """
    root = Path(project_root)
    dt = _utc_now(now_dt)
    bdir = backups_dir_path(root)
    bdir.mkdir(parents=True, exist_ok=True)

    safe_ver = re.sub(r"[^A-Za-z0-9._-]+", "", from_package_version) or "unknown"
    base_id = f"{dt.strftime('%Y%m%d_%H%M%S')}_v{safe_ver}"
    backup_id = base_id
    suffix = 2
    while (bdir / backup_id).exists():
        backup_id = f"{base_id}-{suffix}"
        suffix += 1

    snap_dir = bdir / backup_id
    meta_dir = snap_dir / "exomind_meta"
    profiles_dir = meta_dir / "profiles"
    configs_dir = snap_dir / "agent_configs"
    snap_dir.mkdir(parents=True, exist_ok=True)

    files_manifest: list[dict[str, Any]] = []

    def _copy_verified(src: Path, dst: Path, orig_rel: str, backup_rel: str) -> None:
        if _is_sanctuary_relpath(orig_rel):
            raise RuntimeError(f"Sanctuary invariant violation: refusing to back up {orig_rel}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_hash = _sha256_file(src)
        shutil.copy2(src, dst)
        dst_hash = _sha256_file(dst)
        if src_hash != dst_hash:
            raise RuntimeError(f"Backup SHA-256 verification failed for {orig_rel}")
        files_manifest.append(
            {
                "original_relpath": orig_rel,
                "backup_relpath": backup_rel,
                "sha256": src_hash,
                "existed": True,
            }
        )

    # 1. ExoMind metadata files
    exomind_root = root / ".exomind"
    for meta_name in ("version.json", "active.json"):
        src = resolve_workspace_path(exomind_root / meta_name, root)
        if src is not None and src.is_file():
            _copy_verified(
                src,
                meta_dir / meta_name,
                f".exomind/{meta_name}",
                f"exomind_meta/{meta_name}",
            )

    if exomind_root.is_dir():
        for child in sorted(exomind_root.iterdir()):
            if child.is_dir() and child.name != "backups":
                prof = resolve_workspace_path(child / "profile.yaml", root)
                if prof is not None and prof.is_file():
                    _copy_verified(
                        prof,
                        profiles_dir / f"{child.name}.profile.yaml",
                        f".exomind/{child.name}/profile.yaml",
                        f"exomind_meta/profiles/{child.name}.profile.yaml",
                    )

    # 2. Managed agent config files
    for rel in _MANAGED_AGENT_RELPATHS:
        src = root / rel
        if src.exists() and src.is_file():
            flat_name = rel.replace("/", "__")
            _copy_verified(
                src,
                configs_dir / flat_name,
                rel,
                f"agent_configs/{flat_name}",
            )

    manifest = {
        "backup_id": backup_id,
        "created_at_utc": _utc_iso(dt),
        "from_package_version": from_package_version,
        "from_schema_version": from_schema_version,
        "to_package_version": to_package_version,
        "to_schema_version": to_schema_version,
        "files": files_manifest,
    }
    manifest_path = snap_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Prune oldest backups beyond retention cap AFTER verifying the new snapshot
    _prune_old_backups(root, keep=MAX_BACKUP_SNAPSHOTS)

    return {
        "backup_id": backup_id,
        "path": str(snap_dir),
        "manifest_path": str(manifest_path),
        "file_count": len(files_manifest),
        "manifest": manifest,
    }


def _prune_old_backups(project_root: Path, *, keep: int = MAX_BACKUP_SNAPSHOTS) -> list[str]:
    bdir = backups_dir_path(project_root)
    if not bdir.is_dir():
        return []
    entries = list_backups(project_root)
    if len(entries) <= keep:
        return []
    pruned: list[str] = []
    for old in entries[keep:]:
        old_path = Path(old["path"])
        if old_path.is_dir():
            shutil.rmtree(old_path, ignore_errors=True)
            pruned.append(old["backup_id"])
    return pruned


def list_backups(project_root: Path | str) -> list[dict[str, Any]]:
    """List backup snapshots under `.exomind/backups/` newest-first."""
    bdir = backups_dir_path(project_root)
    if not bdir.is_dir():
        return []
    snapshots: list[dict[str, Any]] = []
    for child in bdir.iterdir():
        if not child.is_dir():
            continue
        mpath = child / "manifest.json"
        if not mpath.exists():
            continue
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        snapshots.append(
            {
                "backup_id": str(manifest.get("backup_id") or child.name),
                "created_at_utc": str(manifest.get("created_at_utc") or ""),
                "from_package_version": str(manifest.get("from_package_version") or ""),
                "from_schema_version": int(manifest.get("from_schema_version", 1)),
                "to_package_version": str(manifest.get("to_package_version") or ""),
                "to_schema_version": int(manifest.get("to_schema_version", CURRENT_SCHEMA_VERSION)),
                "file_count": len(manifest.get("files", [])),
                "path": str(child),
            }
        )
    snapshots.sort(key=lambda x: (x["created_at_utc"], x["backup_id"]), reverse=True)
    return snapshots


def _rollback_relpath(value: str) -> Path:
    windows = PureWindowsPath(value)
    path = Path(value.replace("\\", "/"))
    if (
        windows.anchor or not path.parts or ".." in path.parts
        or any(":" in part or part.endswith((".", " ")) or PureWindowsPath(part).is_reserved() for part in path.parts)
    ):
        raise ValueError(f"Refusing invalid rollback path: {value!r}")
    return path


def _check_rollback_destination(path: Path) -> None:
    relative = path.as_posix()
    if _is_sanctuary_relpath(relative):
        raise RuntimeError(f"Refusing to restore sanctuary path: {relative}")
    if (
        relative not in (*_MANAGED_AGENT_RELPATHS, ".exomind/version.json", ".exomind/active.json")
        and not (
            len(path.parts) == 3
            and path.parts[0] == ".exomind"
            and path.parts[1] != "backups"
            and path.parts[2] == "profile.yaml"
        )
    ):
        raise ValueError(f"Refusing to restore unmanaged path: {relative}")


def run_rollback(
    project_root: Path | str,
    *,
    backup_id: str | None = None,
) -> dict[str, Any]:
    """Restore managed configs and ExoMind metadata from a verified snapshot.

    NEVER touches user-authored memory Markdown, SQLite, cards, daily, knowledge, or receipts.
    """
    root = Path(project_root).resolve()
    exomind_root = (root / ".exomind").resolve()
    backups_root = backups_dir_path(root).resolve()
    if backups_root != exomind_root / "backups":
        raise ValueError(f"Refusing backup directory outside its expected location: {backups_root}")
    backups = list_backups(root)
    if not backups:
        raise FileNotFoundError("No backup snapshots found in `.exomind/backups/`.")

    if backup_id:
        selected = next((b for b in backups if b["backup_id"] == backup_id), None)
        if selected is None:
            available = ", ".join(b["backup_id"] for b in backups[:5])
            raise ValueError(f"Backup snapshot not found: '{backup_id}'. Available: {available}")
    else:
        selected = backups[0]

    snap_dir = Path(selected["path"]).resolve()
    if not snap_dir.is_relative_to(backups_root):
        raise ValueError(f"Refusing snapshot outside the workspace backups: {snap_dir}")
    manifest_path = snap_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", [])

    # Pre-verify ALL checksums and sanctuary invariants before touching any file
    verified_pairs: list[tuple[Path, Path, str]] = []
    for entry in files:
        orig_rel = str(entry["original_relpath"])
        bak_rel = str(entry["backup_relpath"])
        expected_sha = str(entry["sha256"])

        orig_path = _rollback_relpath(orig_rel)
        _check_rollback_destination(orig_path)
        src = (snap_dir / _rollback_relpath(bak_rel)).resolve()
        dst = (root / orig_path).resolve()
        if dst.is_relative_to(exomind_root):
            managed_dst = Path(".exomind") / dst.relative_to(exomind_root)
        elif dst.is_relative_to(root):
            managed_dst = dst.relative_to(root)
        else:
            raise ValueError(f"Refusing rollback path outside its directory: {bak_rel!r} -> {orig_rel!r}")
        if not src.is_relative_to(snap_dir):
            raise ValueError(f"Refusing rollback source outside its snapshot: {bak_rel!r}")
        _check_rollback_destination(managed_dst)
        if (dst.exists() and not dst.is_file()) or any(
            p.exists() and not p.is_dir() for p in dst.parents
        ):
            raise ValueError(f"Refusing rollback destination that is not a file path: {orig_rel!r}")

        if not src.is_file():
            raise FileNotFoundError(f"Backup file missing in snapshot {selected['backup_id']}: {bak_rel}")
        actual_sha = _sha256_file(src)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Checksum mismatch in snapshot {selected['backup_id']} for {bak_rel}: "
                f"expected {expected_sha[:12]}..., got {actual_sha[:12]}..."
            )
        verified_pairs.append((src, dst, orig_rel))

    restored: list[str] = []
    for src, dst, orig_rel in verified_pairs:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        restored.append(orig_rel)

    # Clear migration_in_progress flag and stale lock file
    vpath = version_file_path(root)
    if vpath.exists() and vpath.resolve() == exomind_root / vpath.name:
        try:
            vstate = read_version_state(root)
            vstate["migration_in_progress"] = False
            write_version_state(root, vstate)
        except Exception:
            pass
    lpath = migration_lock_path(root)
    if lpath.exists() and lpath.parent.resolve() == exomind_root:
        try:
            lpath.unlink()
        except Exception:
            pass

    return {
        "backup_id": selected["backup_id"],
        "from_package_version": selected["from_package_version"],
        "from_schema_version": selected["from_schema_version"],
        "restored_count": len(restored),
        "restored_files": restored,
    }


def _validate_managed_files_before_migration(project_root: Path) -> None:
    """Abort early if any existing managed JSON or marked Markdown file is corrupted."""
    for rel in (".claude/settings.json", ".mcp.json", ".cursor/mcp.json"):
        p = project_root / rel
        if p.exists():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8-sig"))
                if not isinstance(loaded, dict):
                    raise ValueError(f"{rel}: expected JSON object at top level.")
            except json.JSONDecodeError as exc:
                raise ValueError(f"{rel} line {exc.lineno}: invalid JSON ({exc.msg})") from exc

    for rel in ("CLAUDE.md", "AGENTS.md"):
        p = project_root / rel
        if p.exists():
            text = p.read_text(encoding="utf-8")
            has_start = _MARKER_START in text
            has_end = _MARKER_END in text
            if has_start != has_end:
                raise ValueError(
                    f"{rel}: unmatched ExoMind managed block markers "
                    f"(start={has_start}, end={has_end}). Fix manually before migrating."
                )


def _acquire_migration_lock(project_root: Path) -> Path:
    lpath = migration_lock_path(project_root)
    lpath.parent.mkdir(parents=True, exist_ok=True)
    if lpath.exists():
        try:
            info = json.loads(lpath.read_text(encoding="utf-8"))
            lock_pid = int(info.get("pid", 0))
        except Exception:
            lock_pid = 0
        if lock_pid and _pid_is_alive(lock_pid):
            raise RuntimeError(
                f"Active migration lock held by PID {lock_pid} ({lpath}). "
                "Wait for it to finish or run `exomind doctor --fix` if stale."
            )
    lpath.write_text(
        json.dumps({"pid": os.getpid(), "started_at_utc": _utc_iso()}, indent=2) + "\n",
        encoding="utf-8",
    )
    return lpath


def migrate_workspace(
    project_root: Path | str,
    *,
    project_slug: str | None = None,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Run idempotent, additive schema migration + safe hook/MCP re-wiring with automatic backup & rollback."""
    from exomind.doctor import sync_workspace
    from exomind.hooks import detect_installed_hooks, install_agent_hooks, install_mcp_config
    from exomind.onboarding import load_active_workspace

    root = Path(project_root)
    exomind_dir = root / ".exomind"
    if not exomind_dir.is_dir():
        raise FileNotFoundError(f"No ExoMind workspace found under {root}.")

    # Validate active.json & profile.yaml before acquiring lock
    active_file = resolve_workspace_path(exomind_dir / "active.json", root)
    if active_file is None:
        raise ValueError(f"Refusing active.json outside the project or .exomind: {exomind_dir}")
    if active_file.exists():
        try:
            json.loads(active_file.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise ValueError(f".exomind/active.json line {exc.lineno}: invalid JSON ({exc.msg})") from exc

    ws = load_active_workspace(root, project_slug=project_slug, search_parents=False, connect_db=False)
    if ws is None:
        raise ValueError(f"Could not load active ExoMind workspace under {root}.")

    # Validate profile.yaml
    if ws.profile_path.exists():
        yaml.safe_load(ws.profile_path.read_text(encoding="utf-8"))

    # Validate existing managed files for corruption/unmatched markers
    _validate_managed_files_before_migration(root)

    state = read_version_state(root)
    from_schema = int(state.get("schema_version", 1))
    from_pkg = str(state.get("package_version", "0.3.x"))

    lock_path = _acquire_migration_lock(root)
    backup_info: dict[str, Any] | None = None
    actions: list[str] = []

    try:
        # 1. Create SHA-256 verified backup snapshot
        backup_info = create_backup_snapshot(
            root,
            from_package_version=from_pkg,
            from_schema_version=from_schema,
            to_package_version=__version__,
            to_schema_version=CURRENT_SCHEMA_VERSION,
            now_dt=now_dt,
        )
        actions.append(f"Created backup snapshot {backup_info['backup_id']} ({backup_info['file_count']} files)")

        # Mark migration in progress
        state["migration_in_progress"] = True
        state["last_backup_id"] = backup_info["backup_id"]
        if not state.get("created_at_utc"):
            state["created_at_utc"] = _utc_iso(now_dt)
        write_version_state(root, state)

        # 2. Additive schema migration (v1 -> v2) — NEVER overwrites user files
        for sub in ("cards", "daily", "knowledge/concepts", "receipts", "archive"):
            (ws.workspace_dir / sub).mkdir(parents=True, exist_ok=True)
        if from_schema < CURRENT_SCHEMA_VERSION:
            actions.append(f"Migrated workspace schema v{from_schema} -> v{CURRENT_SCHEMA_VERSION}")

        # 3. Safe hook & MCP re-wiring ONLY for already-installed targets
        installed_hooks = detect_installed_hooks(root)
        active_agents = [ag for ag, present in installed_hooks.items() if present]
        for ag in active_agents:
            install_agent_hooks(root, agent=ag, project_slug=project_slug, mcp=False, keep_portable=True)  # type: ignore[arg-type]
        if active_agents:
            actions.append(f"Re-wired installed hooks: {', '.join(active_agents)}")

        mcp_targets = detect_installed_mcp_targets(root)
        if mcp_targets:
            mcp_agent_flags: list[str] = []
            if ".mcp.json" in mcp_targets:
                mcp_agent_flags.append("claude")
            if ".cursor/mcp.json" in mcp_targets:
                mcp_agent_flags.append("cursor")
            if ".codex/config.toml" in mcp_targets:
                mcp_agent_flags.append("codex")
            install_mcp_config(
                root, targets=mcp_agent_flags or ("claude",), project_slug=project_slug, keep_portable=True
            )
            actions.append(f"Re-wired installed MCP configs: {', '.join(mcp_targets)}")

        # 4. Post-migration non-destructive sync
        sync_res = sync_workspace(ws)
        actions.append(f"Synced workspace (fts_rows={sync_res['fts_rows_rebuilt']})")

        # 5. Finalize version.json
        state["schema_version"] = CURRENT_SCHEMA_VERSION
        state["package_version"] = __version__
        state["migrated_at_utc"] = _utc_iso(now_dt)
        state["migration_in_progress"] = False
        state["installed_agents"] = active_agents
        state["mcp_targets"] = mcp_targets
        write_version_state(root, state)

        return {
            "status": "migrated",
            "from_schema_version": from_schema,
            "to_schema_version": CURRENT_SCHEMA_VERSION,
            "from_package_version": from_pkg,
            "to_package_version": __version__,
            "backup_id": backup_info["backup_id"],
            "installed_agents": active_agents,
            "mcp_targets": mcp_targets,
            "actions": actions,
        }
    except Exception:
        if backup_info is not None:
            try:
                run_rollback(root, backup_id=backup_info["backup_id"])
            except Exception:
                pass
        raise
    finally:
        if lock_path.exists():
            try:
                lock_path.unlink()
            except Exception:
                pass


def run_update(
    project_root: Path | str,
    *,
    project_slug: str | None = None,
    check_only: bool = False,
    yes: bool = False,
    no_migrate: bool = False,
    dismiss: str | None = None,
    migrate_only: bool = False,
    is_tty: bool | None = None,
    input_fn: Callable[[str], str] = input,
) -> dict[str, Any]:
    """Execute `exomind update` workflow (check, dismiss, package upgrade, and workspace migration)."""
    root = Path(project_root)

    if dismiss is not None:
        res = dismiss_update_version(root, dismiss)
        return {"status": "dismissed", **res}

    if migrate_only:
        mig = migrate_workspace(root, project_slug=project_slug)
        return {"status": "migrated", "migration": mig}

    vstate = read_version_state(root)
    ws_schema = int(vstate.get("schema_version", 1))
    schema_drift = ws_schema < CURRENT_SCHEMA_VERSION
    # v0.7.5 natural-use E2E: "is there an update? then update" is an explicit request, so it always asks
    # PyPI. The 24h cache is only for passive hook notices; it used to answer "up to date" for a day
    # after a release. Network failure still falls back to the cached answer inside check_pypi_update.
    pypi_info = check_pypi_update(root, force=True)
    editable = is_editable_install()

    result: dict[str, Any] = {
        "status": pypi_info.get("status", "unknown"),
        "current_version": __version__,
        "latest_version": pypi_info.get("latest_version"),
        "workspace_schema_version": ws_schema,
        "current_schema_version": CURRENT_SCHEMA_VERSION,
        "schema_drift": schema_drift,
        "editable_install": editable,
        "installer": detect_package_installer(),
        "package_upgraded": False,
        "migration": None,
        "error": pypi_info.get("error"),
        "notes": [],
    }

    if check_only:
        return result

    needs_pkg_upgrade = pypi_info.get("status") == "available"
    if needs_pkg_upgrade:
        if editable:
            result["notes"].append(
                "Editable install detected — pull latest code via git, then workspace migration will run."
            )
        else:
            tty = is_tty if is_tty is not None else (bool(sys.stdin and sys.stdin.isatty()) if input_fn is input else True)
            if not yes:
                if not tty:
                    result["status"] = "confirmation_required"
                    result["notes"].append(
                        f"Upgrade available: exomind {__version__} -> {pypi_info['latest_version']}. "
                        "Pass --yes to apply."
                    )
                    return result
                ans = input_fn(
                    f"Upgrade exomind {__version__} -> {pypi_info['latest_version']} and migrate workspace? [y/N]: "
                ).strip().lower()
                if ans not in ("y", "yes"):
                    result["status"] = "cancelled"
                    return result

            installer = str(result["installer"])
            target = str(pypi_info["latest_version"])
            if _must_detach_upgrade(installer):
                # gate B2: pip would replace Scripts\exomind.exe while THIS exomind.exe runs (WinError 32 after
                # uninstalling the old version -> broken install). Hand off to a detached helper instead.
                mig = (
                    _build_migrate_command(installer, root, project_slug)
                    if not no_migrate and (root / ".exomind").is_dir()
                    else None
                )
                sched = schedule_detached_upgrade(root, target, migrate_cmd=mig, installer=installer)
                result["status"] = "scheduled"
                result["update_log"] = sched["log"]
                result["notes"].append(
                    f"Update scheduled - finishing in the background (exomind {__version__} -> {target}). "
                    f"Check `exomind --version` in ~30s, or see {sched['log']}."
                )
                return result
            ok, installer, err, installed = _upgrade_and_verify(installer, target)
            result["installer"] = installer
            result["installed_version"] = installed
            if not ok:
                # U1: never report success (or migrate under the old code) without a verified install
                result["status"] = "failed"
                result["package_upgraded"] = False
                result["error"] = err
                manual = " ".join(_build_upgrade_command(installer, target=target, refresh=True))
                result["notes"].append(f"Package NOT upgraded (still {installed or __version__}). Manual: {manual}")
                return result
            result["package_upgraded"] = True
            result["notes"].append(f"Upgraded exomind to {target} (verified installed version {installed}).")

            if not no_migrate and (root / ".exomind").is_dir():
                mig_cmd = _build_migrate_command(installer, root, project_slug)
                mproc = subprocess.run(mig_cmd, **_SUBPROCESS_TEXT)
                if mproc.returncode != 0:
                    result["status"] = "failed"
                    result["error"] = (mproc.stderr or mproc.stdout or f"migration exited {mproc.returncode}").strip()
                    return result
                result["status"] = "updated"
                result["notes"].append("Post-upgrade workspace migration completed.")
                return result

    # Run local workspace migration if needed (or if user explicitly ran `exomind update` on a drifted workspace)
    if not no_migrate and (root / ".exomind").is_dir() and (schema_drift or vstate.get("package_version") != __version__):
        mig = migrate_workspace(root, project_slug=project_slug)
        result["migration"] = mig
        result["workspace_schema_version"] = CURRENT_SCHEMA_VERSION
        result["schema_drift"] = False
        result["status"] = "updated"

    return result
