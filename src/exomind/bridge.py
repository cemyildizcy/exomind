# Portions ported/adapted from AvenoxBeyin v3.29.0 (avenoxai/avenoxbeyin, beyin_v3_bridge.py),
# Copyright (c) 2026 Avenox, MIT License. See NOTICE for the full upstream notice.
"""Explicitly scoped global lifecycle bridge connecting external repositories to a user's ExoMind vault.

Installs opt-in global hooks for Claude Code, Codex, Antigravity, and OpenCode without disturbing
other settings or vault-local hooks. Inside the vault itself or any repo with its own ``.exomind/``,
the bridge stays silent so local hooks remain authoritative.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

BRIDGE_HARNESSES: tuple[str, ...] = ("claude", "codex", "antigravity", "opencode")
BRIDGE_EVENTS: tuple[str, ...] = ("SessionStart", "PostToolUse", "Stop", "PreCompact", "SessionEnd")
EDIT_MATCHER = "Edit|Write|apply_patch|MultiEdit|NotebookEdit"
ANTIGRAVITY_EDIT_MATCHER = (
    "^(?:write_file|edit_file|code_action|write_to_file|replace_file_content|multi_replace_file_content)$"
)
BRIDGE_GEMINI_START = "<!-- exomind-bridge:start -->"
BRIDGE_GEMINI_END = "<!-- exomind-bridge:end -->"
_GEMINI_BLOCK_RE = re.compile(
    r"(?:\r?\n)*^<!-- exomind-bridge:start -->[ \t\r]*$.*?^<!-- exomind-bridge:end -->[ \t\r]*$(?:\r?\n)*",
    re.S | re.M,
)
OPENCODE_BRIDGE_MARKER = "// exomind-bridge: installer-owned, removed by exomind bridge uninstall"
OPENCODE_BRIDGE_MANAGED = "exomind-bridge"
_BRIDGE_MARKER_TOKEN = "bridge run"
_DEFAULT_CONTEXT_CHARS = 1800


def _same_directory(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        try:
            return Path(a).resolve() == Path(b).resolve()
        except OSError:
            return Path(a) == Path(b)


def _effective_home(home: Path | str | None = None) -> Path:
    if home is not None:
        return Path(home).expanduser().resolve()
    env_home = os.environ.get("HOME", "").strip()
    if env_home:
        try:
            return Path(env_home).expanduser().resolve()
        except OSError:
            pass
    return Path.home().resolve()


def global_hook_path(harness: str, home: Path | str | None = None) -> Path:
    """Return the global hook config path for ``harness`` (honoring HOME / CLAUDE_CONFIG_DIR / CODEX_HOME / XDG_CONFIG_HOME)."""
    if harness == "opencode":
        return global_opencode_plugin_path(home=home)
    if home is not None:
        base = Path(home).expanduser().resolve()
        if harness == "claude":
            return base / ".claude" / "settings.json"
        if harness == "codex":
            return base / ".codex" / "hooks.json"
        if harness == "antigravity":
            return base / ".gemini" / "config" / "hooks.json"
        raise ValueError(f"Unsupported bridge harness: {harness}")

    base = _effective_home()
    if harness == "claude":
        custom = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
        return Path(custom).expanduser().resolve() / "settings.json" if custom else base / ".claude" / "settings.json"
    if harness == "codex":
        custom = os.environ.get("CODEX_HOME", "").strip()
        return Path(custom).expanduser().resolve() / "hooks.json" if custom else base / ".codex" / "hooks.json"
    if harness == "antigravity":
        return base / ".gemini" / "config" / "hooks.json"
    raise ValueError(f"Unsupported bridge harness: {harness}")


def global_codex_config_toml_path(home: Path | str | None = None) -> Path:
    if home is not None:
        return Path(home).expanduser().resolve() / ".codex" / "config.toml"
    custom = os.environ.get("CODEX_HOME", "").strip()
    if custom:
        return Path(custom).expanduser().resolve() / "config.toml"
    return _effective_home() / ".codex" / "config.toml"


def global_gemini_md_path(home: Path | str | None = None) -> Path:
    return _effective_home(home) / ".gemini" / "config" / "GEMINI.md"


def global_opencode_plugin_path(home: Path | str | None = None) -> Path:
    if home is not None:
        cfg = Path(home).expanduser().resolve() / ".config"
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
        cfg = Path(xdg).expanduser().resolve() if xdg else _effective_home() / ".config"
    return cfg / "opencode" / "plugins" / "exomind-bridge.js"


def global_opencode_settings_path(home: Path | str | None = None) -> Path:
    return global_opencode_plugin_path(home=home).parent.parent / "exomind-bridge.json"


def backup_file(path: Path) -> Path | None:
    """Create a numbered owner-only ``0600`` ``.bak`` copy before modifying an existing global file."""
    if not path.is_file():
        return None
    raw = path.read_bytes()
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    index = 0
    while True:
        suffix = f".{index}.bak" if index else ".bak"
        backup = path.with_name(path.name + suffix)
        try:
            fd = os.open(backup, flags, 0o600)
        except FileExistsError:
            index += 1
            continue
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(raw)
                out.flush()
                try:
                    os.fsync(out.fileno())
                except OSError:
                    pass
        except BaseException:
            try:
                backup.unlink()
            except OSError:
                pass
            raise
        try:
            os.chmod(backup, 0o600)
        except OSError:
            pass
        return backup


def refused_project_root(root: Path | str, vault: Path | str, home: Path | str | None = None) -> str | None:
    """Return a refusal reason if ``root`` is too broad, else ``None``.

    Refuses filesystem/mount roots, ``$HOME`` and ``$HOME`` parents, and ``root == vault`` (or inside vault).
    Explicitly ALLOWS ``vault.parent`` (e.g., ``~/Projects`` when vault is ``~/Projects/CemYildizOS``)
    because :func:`is_vault_or_local_exomind` automatically skips ``vault`` and any repo with ``.exomind/``.
    """
    r = Path(root).expanduser().resolve()
    v = Path(vault).expanduser().resolve()
    h = _effective_home(home)
    if r == Path(r.anchor) or os.path.ismount(r):
        return "filesystem root or mount point"
    if any(_same_directory(r, p) for p in (h, *h.parents)):
        return "home directory or one of its parents"
    if _same_directory(r, v):
        return "cannot be the vault itself"
    try:
        if r.is_relative_to(v):
            return "inside the vault"
    except ValueError:
        pass
    return None


def is_vault_or_local_exomind(cwd: Path | str, vault: Path | str) -> bool:
    """True if ``cwd`` is inside ``vault`` itself or inside any directory that owns its own ``.exomind/``."""
    try:
        cur = Path(cwd).expanduser().resolve()
        v = Path(vault).expanduser().resolve()
    except OSError:
        return True
    if _same_directory(cur, v):
        return True
    try:
        if cur.is_relative_to(v):
            return True
    except ValueError:
        pass
    for parent in (cur, *cur.parents):
        if (parent / ".exomind").is_dir():
            return True
    return False


def is_eligible_cwd(cwd: Path | None, vault: Path, roots: Sequence[Path]) -> bool:
    if cwd is None or not cwd.is_dir():
        return False
    if is_vault_or_local_exomind(cwd, vault):
        return False
    for root in roots:
        try:
            if cwd == root or cwd.is_relative_to(root):
                return True
        except ValueError:
            continue
    return False


def resolve_repo_root(cwd: Path, roots: Sequence[Path]) -> Path:
    """Resolve the enclosing git repository root for ``cwd`` (bounded by owning project root)."""
    cur = cwd.resolve()
    owners = []
    for root in roots:
        try:
            if cur == root or cur.is_relative_to(root):
                owners.append(root)
        except ValueError:
            continue
    stop_at = max(owners, key=lambda p: len(p.parts)) if owners else cur
    folder = cur
    while True:
        if (folder / ".git").exists():
            return folder
        if folder == stop_at or folder == folder.parent:
            break
        folder = folder.parent
    return cur


def _extract_cwd(payload: dict[str, Any], harness: str) -> Path | None:
    if harness == "antigravity":
        paths = payload.get("workspacePaths")
        raw = paths[0] if isinstance(paths, list) and paths else None
    else:
        raw = payload.get("cwd")
        if raw is None and harness == "claude":
            raw = os.environ.get("CLAUDE_PROJECT_DIR")
        if raw is None and harness != "opencode":
            try:
                raw = os.getcwd()
            except OSError:
                return None
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        p = Path(raw.strip())
        return p.resolve(strict=True) if p.is_absolute() else None
    except (OSError, RuntimeError, ValueError):
        return None


def _shell_join_cmd(argv: Sequence[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline([str(a) for a in argv])
    return shlex.join([str(a) for a in argv])


def _bridge_cli_prefix(vault: Path, project_slug: str | None) -> str:
    """Base vault CLI (``exomind --dir "<vault>"``); ``--dir`` is the only top-level flag."""
    from exomind.hooks import resolve_exomind_command

    cli_cmd, _, _ = resolve_exomind_command(base_dir=vault)
    return " ".join([cli_cmd, "--dir", f'"{vault}"'])


def _fit_lines(lines: Sequence[str], max_chars: int) -> str:
    """Join whole lines up to ``max_chars``; never cut mid-line (G8). Overflow -> one marker line."""
    kept: list[str] = []
    used = 0
    for idx, ln in enumerate(lines):
        rest = len(lines) - idx
        marker = f"[+{rest} more lines truncated: --context-chars]"
        add = len(ln) + (1 if kept else 0)
        tail_room = 0 if idx == len(lines) - 1 else len(marker) + 1
        if used + add + tail_room > max_chars:
            kept.append(marker)
            return "\n".join(kept)
        kept.append(ln)
        used += add
    return "\n".join(kept)


def _bridge_cli(vault: Path, project_slug: str | None, sub: str) -> str:
    """``exomind --dir "<vault>" <sub> [--project <slug>]`` (``--project`` is a sub-command flag)."""
    cmd = f"{_bridge_cli_prefix(vault, project_slug)} {sub}"
    if project_slug:
        cmd += f" --project {_quote_cli_arg(project_slug)}"
    return cmd


def _quote_cli_arg(value: str) -> str:
    """Double-quote a CLI argument unless it is a plain token (paths with spaces must stay one argument)."""
    if value and re.fullmatch(r"[A-Za-z0-9_.:/\\@+=-]+", value):
        return value
    return '"' + value.replace('"', '\\"') + '"'


def _bridge_command_argv(
    vault: Path,
    harness: str,
    roots: Sequence[Path],
    *,
    project_slug: str | None = None,
    context_chars: int = _DEFAULT_CONTEXT_CHARS,
    native_event: str | None = None,
) -> list[str]:
    from exomind.hooks import resolve_exomind_command

    cli_cmd, py_exe, py_args = resolve_exomind_command(base_dir=vault)
    if cli_cmd == "exomind":
        base = ["exomind"]
    else:
        base = [py_exe, *py_args]
    argv = [
        *base,
        "bridge",
        "run",
        "--vault",
        str(vault),
        "--harness",
        harness,
        "--context-chars",
        str(context_chars),
    ]
    if project_slug:
        argv.extend(["--project", project_slug])
    for r in roots:
        argv.extend(["--project-root", str(r)])
    if native_event:
        argv.extend(["--native-event", native_event])
    return argv


def _build_hook_groups(
    vault: Path,
    harness: str,
    roots: Sequence[Path],
    *,
    project_slug: str | None = None,
    context_chars: int = _DEFAULT_CONTEXT_CHARS,
) -> dict[str, dict[str, Any]]:
    cmd = _shell_join_cmd(
        _bridge_command_argv(vault, harness, roots, project_slug=project_slug, context_chars=context_chars)
    )
    groups: dict[str, dict[str, Any]] = {}
    for event in BRIDGE_EVENTS:
        timeout = 3 if event == "SessionEnd" else (20 if os.name == "nt" else 5)
        handler: dict[str, Any] = {"type": "command", "command": cmd, "timeout": timeout}
        if harness == "codex":
            if os.name == "nt":
                handler["commandWindows"] = cmd
            if event in ("SessionStart", "PostToolUse", "PreCompact"):
                handler["additionalContextLimit"] = 0
        if event == "PostToolUse":
            groups[event] = {"matcher": EDIT_MATCHER, "hooks": [handler]}
        else:
            groups[event] = {"matcher": "", "hooks": [handler]}
    return groups


def _build_antigravity_bridge_groups(
    vault: Path,
    roots: Sequence[Path],
    *,
    project_slug: str | None = None,
    context_chars: int = _DEFAULT_CONTEXT_CHARS,
) -> dict[str, list[dict[str, Any]]]:
    timeout = 20 if os.name == "nt" else 5

    def _h(native_event: str | None = None) -> dict[str, Any]:
        cmd = _shell_join_cmd(
            _bridge_command_argv(
                vault,
                "antigravity",
                roots,
                project_slug=project_slug,
                context_chars=context_chars,
                native_event=native_event,
            )
        )
        return {"type": "command", "command": cmd, "timeout": timeout}

    return {
        "SessionStart": [_h("SessionStart")],
        "PreInvocation": [_h("PreInvocation")],
        "PostToolUse": [{"matcher": ANTIGRAVITY_EDIT_MATCHER, "hooks": [_h("PostToolUse")]}],
        "Stop": [_h("Stop")],
    }


def gemini_md_bridge_block() -> str:
    """Path-free pointer block for ``~/.gemini/config/GEMINI.md`` (never embeds vault or root paths)."""
    return (
        f"{BRIDGE_GEMINI_START}\n"
        "## Optional ExoMind Global Bridge\n"
        "This global pointer does not name any vault path; never guess or search for vault paths from this block.\n"
        "The bridge activates only inside explicitly configured external project roots, where ExoMind hook messages\n"
        "begin with `ExoMind Bridge` and provide the exact `exomind` CLI command for that vault.\n"
        "Local repo hooks, explicit user instructions, and no-memory requests always take precedence.\n"
        f"{BRIDGE_GEMINI_END}"
    )


def _update_gemini_md(home: Path | str | None = None) -> Path:
    path = global_gemini_md_path(home=home)
    path.parent.mkdir(parents=True, exist_ok=True)
    block = gemini_md_bridge_block()
    if path.is_file():
        original = path.read_text(encoding="utf-8-sig")
        eol = "\r\n" if "\r\n" in original else "\n"
        block_eol = block.replace("\n", eol)
        if _GEMINI_BLOCK_RE.search(original):
            updated = _GEMINI_BLOCK_RE.sub(lambda _m: eol * 2 + block_eol + eol * 2, original).strip() + eol
        else:
            updated = (original.rstrip() + eol * 2 + block_eol + eol).lstrip()
        if original.strip() != updated.strip():
            backup_file(path)
            path.write_text(updated, encoding="utf-8")
    else:
        path.write_text(block + "\n", encoding="utf-8")
    return path


def _remove_gemini_md(home: Path | str | None = None) -> int:
    path = global_gemini_md_path(home=home)
    if not path.is_file():
        return 0
    original = path.read_text(encoding="utf-8-sig")
    if not _GEMINI_BLOCK_RE.search(original):
        return 0
    backup_file(path)
    eol = "\r\n" if "\r\n" in original else "\n"
    cleaned = _GEMINI_BLOCK_RE.sub(eol * 2, original).strip()
    if cleaned:
        path.write_text(cleaned + eol, encoding="utf-8")
    else:
        path.unlink()
    return 1


_OPENCODE_BRIDGE_JS = r"""// exomind-bridge: installer-owned, removed by exomind bridge uninstall
import { execFile } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const SETTINGS = fileURLToPath(new URL("../exomind-bridge.json", import.meta.url));
const TIMEOUT = process.platform === "win32" ? 20000 : 6000;

function readBridgeSettings() {
  try {
    const data = JSON.parse(readFileSync(SETTINGS, "utf8").replace(/^\uFEFF/, ""));
    const valid =
      data?.managed_by === "exomind-bridge" &&
      typeof data.command === "string" &&
      data.command &&
      Array.isArray(data.args) &&
      data.args.every((v) => typeof v === "string");
    return valid ? data : null;
  } catch {
    return null;
  }
}

function runBridge(payload) {
  const cfg = readBridgeSettings();
  if (!cfg) return Promise.resolve("");
  return new Promise((resolve) => {
    try {
      const child = execFile(
        cfg.command,
        cfg.args,
        {
          timeout: TIMEOUT,
          maxBuffer: 4 * 1024 * 1024,
          windowsHide: true,
          env: { ...process.env, PYTHONIOENCODING: "utf-8", PYTHONDONTWRITEBYTECODE: "1" },
        },
        (err, stdout) => {
          try {
            const parsed = err ? null : JSON.parse(String(stdout || "{}"));
            const txt = parsed?.hookSpecificOutput?.additionalContext;
            resolve(typeof txt === "string" ? txt : "");
          } catch {
            resolve("");
          }
        }
      );
      child.on("error", () => resolve(""));
      child.stdin.on("error", () => {});
      child.stdin.end(JSON.stringify(payload));
    } catch {
      resolve("");
    }
  });
}

function directoryOf(value) {
  const d = value?.location?.directory ?? value?.directory;
  return typeof d === "string" && d ? d : undefined;
}

function createBridgeLifecycle(infoOf) {
  const sessions = new Map();
  const send = (eventName, id, extra = {}) => {
    const info = sessions.get(id);
    if (!info?.cwd) return Promise.resolve("");
    return runBridge({ hook_event_name: eventName, session_id: id, cwd: info.cwd, ...extra });
  };
  const tracked = (id) => {
    const info = typeof id === "string" && id ? sessions.get(id) : undefined;
    return info && !info.child ? info : undefined;
  };
  async function open(id) {
    if (!sessions.has(id)) {
      let info = {};
      try {
        info = (await infoOf(id)) || {};
      } catch {}
      sessions.set(id, { child: Boolean(info.child), cwd: info.cwd, start: null, ended: false });
    }
    return sessions.get(id);
  }
  return {
    sessions,
    tracked,
    async message(id) {
      if (typeof id !== "string" || !id) return;
      const info = await open(id);
      if (info.child || info.start !== null) return;
      info.start = await send("SessionStart", id);
    },
    context(id) {
      const info = tracked(id);
      return info && info.start ? [info.start] : [];
    },
    async tool(id, toolName, toolInput) {
      if (tracked(id) && /edit|write|patch/i.test(String(toolName || ""))) {
        await send("PostToolUse", id, { tool_name: toolName, tool_input: toolInput || {} });
      }
    },
    async compact(id) {
      if (tracked(id)) await send("PreCompact", id);
    },
    async stop(id) {
      if (tracked(id)) await send("Stop", id);
    },
    async end(id) {
      const info = tracked(id);
      if (info && !info.ended) {
        info.ended = true;
        await send("SessionEnd", id);
      }
      sessions.delete(id);
    },
  };
}

export const ExoMindBridgePlugin = async ({ client, directory } = {}) => {
  const core = createBridgeLifecycle(async (id) => {
    let session;
    try {
      session = (await client?.session?.get?.({ path: { id } }))?.data;
    } catch {}
    return { child: session?.parentID, cwd: directoryOf(session) ?? directoryOf({ directory }) };
  });
  return {
    "chat.message": async (input) => {
      await core.message(input?.sessionID);
    },
    "experimental.chat.system.transform": async (input, output) => {
      if (Array.isArray(output?.system)) output.system.push(...core.context(input?.sessionID));
    },
    "tool.execute.after": async (input, output) => {
      await core.tool(input?.sessionID, input?.tool || input?.name, input?.args || output?.args || {});
    },
    "experimental.session.compacting": async (input) => {
      await core.compact(input?.sessionID);
    },
    event: async ({ event } = {}) => {
      if (event?.type === "session.deleted") await core.end(event.properties?.info?.id);
    },
  };
};

const TURN_END = new Set([
  "session.execution.succeeded",
  "session.execution.failed",
  "session.execution.interrupted",
]);

async function setup(ctx) {
  const core = createBridgeLifecycle(async (id) => {
    let session;
    try {
      session = await ctx?.session?.get?.({ sessionID: id });
    } catch {}
    return { child: session?.parentID, cwd: directoryOf(session) ?? directoryOf(ctx) };
  });
  const hook = async (reg) => {
    try {
      await reg();
    } catch {}
  };
  await hook(() =>
    ctx.session.hook("prompt", async (event) => {
      await core.message(event?.sessionID);
      const info = core.tracked(event?.sessionID);
      if (info) info.awaitingStop = true;
    })
  );
  await hook(() =>
    ctx.session.hook("context", async (event) => {
      if (Array.isArray(event?.system)) {
        for (const text of core.context(event?.sessionID)) event.system.push({ type: "text", text });
      }
    })
  );
  await hook(() =>
    ctx.tool.hook("execute.after", async (event) => {
      if (event?.status !== "error") await core.tool(event?.sessionID, event?.tool, event?.args || {});
    })
  );
  await hook(() =>
    ctx.session.hook("compaction", async (event) => {
      await core.compact(event?.sessionID);
    })
  );
  const controller = new AbortController();
  (async () => {
    try {
      for await (const event of ctx.event.subscribe({ signal: controller.signal })) {
        const id = event?.data?.sessionID;
        const info = core.tracked(id);
        if (TURN_END.has(event?.type) && info?.awaitingStop) {
          info.awaitingStop = false;
          await core.stop(id);
        } else if (event?.type === "session.deleted") {
          await core.end(id);
        }
      }
    } catch {}
  })();
  return async () => {
    controller.abort();
    await Promise.all([...core.sessions.keys()].map((id) => core.end(id)));
  };
}

export default { id: "exomind-bridge", server: ExoMindBridgePlugin, setup };
"""


def _opencode_bridge_settings(
    vault: Path,
    roots: Sequence[Path],
    *,
    project_slug: str | None = None,
    context_chars: int = _DEFAULT_CONTEXT_CHARS,
) -> dict[str, Any]:
    argv = _bridge_command_argv(
        vault, "opencode", roots, project_slug=project_slug, context_chars=context_chars
    )
    return {
        "managed_by": OPENCODE_BRIDGE_MANAGED,
        "schema": 1,
        "vault": str(vault),
        "project": project_slug,
        "project_roots": [str(r) for r in roots],
        "command": argv[0],
        "args": argv[1:],
    }


def _is_bridge_handler(handler: Any) -> bool:
    if not isinstance(handler, dict):
        return False
    for key in ("command", "commandWindows"):
        val = handler.get(key)
        if isinstance(val, str) and "exomind" in val and _BRIDGE_MARKER_TOKEN in val:
            return True
    return False


def _strip_bridge_from_groups(groups: list[Any]) -> tuple[list[Any], int]:
    cleaned: list[Any] = []
    removed = 0
    for group in groups:
        if not isinstance(group, dict):
            cleaned.append(group)
            continue
        if "hooks" in group and isinstance(group["hooks"], list):
            kept = [h for h in group["hooks"] if not _is_bridge_handler(h)]
            diff = len(group["hooks"]) - len(kept)
            removed += diff
            if not diff:
                cleaned.append(group)
            elif kept:
                cleaned.append({**group, "hooks": kept})
        elif _is_bridge_handler(group):
            removed += 1
        else:
            cleaned.append(group)
    return cleaned, removed


def _read_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8-sig")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Global settings file is not a JSON object: {path}")
    return data


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    from exomind.hooks import _atomic_write_text

    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def print_bridge_config(
    vault: Path | str,
    harness: str,
    project_roots: Sequence[Path | str],
    *,
    project_slug: str | None = None,
    context_chars: int = _DEFAULT_CONTEXT_CHARS,
    home: Path | str | None = None,
) -> dict[str, Any]:
    """Return the configuration snippet that ``install_bridge`` would write, without touching disk."""
    v = Path(vault).expanduser().resolve()
    roots = [Path(r).expanduser().resolve() for r in project_roots]
    if not roots:
        raise ValueError("At least one --project-root is required.")
    for r in roots:
        if not r.is_dir():
            raise ValueError(f"Project root does not exist: {r}")
        reason = refused_project_root(r, v, home=home)
        if reason:
            raise ValueError(f"Refused project root ({reason}): {r}")

    if harness == "antigravity":
        return {
            "harness": harness,
            "hook_file": str(global_hook_path("antigravity", home=home)),
            "gemini_md": str(global_gemini_md_path(home=home)),
            "config": {
                "exomind-bridge": _build_antigravity_bridge_groups(
                    v, roots, project_slug=project_slug, context_chars=context_chars
                )
            },
            "gemini_md_block": gemini_md_bridge_block(),
        }
    if harness == "opencode":
        return {
            "harness": harness,
            "plugin_file": str(global_opencode_plugin_path(home=home)),
            "settings_file": str(global_opencode_settings_path(home=home)),
            "settings": _opencode_bridge_settings(
                v, roots, project_slug=project_slug, context_chars=context_chars
            ),
        }
    if harness in ("claude", "codex"):
        groups = _build_hook_groups(v, harness, roots, project_slug=project_slug, context_chars=context_chars)
        return {
            "harness": harness,
            "hook_file": str(global_hook_path(harness, home=home)),
            "config": {"hooks": {ev: [grp] for ev, grp in groups.items()}},
        }
    raise ValueError(f"Unsupported bridge harness: {harness}")


def resolve_bridge_vault(vault: Path | str, *, project_slug: str | None = None) -> Path:
    """Return the ExoMind vault root for ``vault`` (walking parents) or raise a clear ``ValueError``.

    Binding the bridge to a folder without ``.exomind/`` would make every bridge hook silently no-op.
    """
    from exomind.onboarding import find_exomind_root, load_active_workspace

    v = Path(vault).expanduser().resolve()
    if not v.is_dir():
        raise ValueError(f"Vault directory does not exist: {v}")
    root = find_exomind_root(v)
    if root is None:
        raise ValueError(
            f"No ExoMind workspace found at or above {v}. Run `exomind init` in your vault first, "
            "or pass --vault <your vault folder>."
        )
    if load_active_workspace(root, project_slug=project_slug, connect_db=False) is None:
        which = f"project `{project_slug}`" if project_slug else "an active project (.exomind/active.json)"
        raise ValueError(f"ExoMind workspace at {root} has no {which}. Run `exomind init` or pass --project.")
    return root.resolve()


def install_bridge(
    vault: Path | str,
    project_roots: Sequence[Path | str],
    *,
    agents: Sequence[str] = BRIDGE_HARNESSES,
    project_slug: str | None = None,
    context_chars: int = _DEFAULT_CONTEXT_CHARS,
    home: Path | str | None = None,
) -> dict[str, Any]:
    """Install the ExoMind global lifecycle bridge for one or more harnesses with automatic ``.bak`` backups.

    Strictly opt-in: never called implicitly by ``init``/``update``; requires an initialised ExoMind vault.
    """
    v = resolve_bridge_vault(vault, project_slug=project_slug)
    if not (0 <= int(context_chars) <= 8000):
        raise ValueError(f"context_chars must be between 0 and 8000, got {context_chars}")
    roots = [Path(r).expanduser().resolve() for r in project_roots]
    if not roots:
        raise ValueError("At least one --project-root is required.")
    for r in roots:
        if not r.is_dir():
            raise ValueError(f"Project root does not exist: {r}")
        reason = refused_project_root(r, v, home=home)
        if reason:
            raise ValueError(f"Refused project root ({reason}): {r}")

    targets = list(BRIDGE_HARNESSES) if "all" in agents else list(dict.fromkeys(agents))
    results: list[dict[str, Any]] = []

    for harness in targets:
        if harness not in BRIDGE_HARNESSES:
            raise ValueError(f"Unsupported bridge harness: {harness}")
        if harness in ("claude", "codex"):
            target = global_hook_path(harness, home=home)
            data = _read_json_file(target)
            hooks_map = data.get("hooks")
            if hooks_map is None:
                hooks_map = {}
                data["hooks"] = hooks_map
            if not isinstance(hooks_map, dict):
                raise ValueError(f"Invalid hooks structure in {target}; preserved.")
            wanted = _build_hook_groups(v, harness, roots, project_slug=project_slug, context_chars=context_chars)
            for ev in list(hooks_map.keys()):
                if not isinstance(hooks_map[ev], list):
                    continue
                cleaned, removed = _strip_bridge_from_groups(hooks_map[ev])
                if removed and not cleaned and ev not in wanted:
                    del hooks_map[ev]
                elif removed:
                    hooks_map[ev] = cleaned
            for ev, grp in wanted.items():
                hooks_map.setdefault(ev, []).append(grp)
            bak = backup_file(target)
            _write_json_atomic(target, data)
            extra_files: list[str] = []
            if harness == "codex":
                from exomind.hooks import _upsert_codex_features_hooks_toml

                toml_path = global_codex_config_toml_path(home=home)
                if toml_path.is_file():
                    backup_file(toml_path)
                _upsert_codex_features_hooks_toml(toml_path)
                extra_files.append(str(toml_path))
            results.append(
                {
                    "harness": harness,
                    "status": "installed",
                    "hook_file": str(target),
                    "backup": str(bak) if bak else None,
                    "extra_files": extra_files,
                }
            )
        elif harness == "antigravity":
            target = global_hook_path("antigravity", home=home)
            data = _read_json_file(target)
            data["exomind-bridge"] = _build_antigravity_bridge_groups(
                v, roots, project_slug=project_slug, context_chars=context_chars
            )
            bak = backup_file(target)
            _write_json_atomic(target, data)
            gemini_path = _update_gemini_md(home=home)
            results.append(
                {
                    "harness": harness,
                    "status": "installed",
                    "hook_file": str(target),
                    "backup": str(bak) if bak else None,
                    "gemini_md": str(gemini_path),
                }
            )
        elif harness == "opencode":
            from exomind.hooks import _atomic_write_text

            plugin_path = global_opencode_plugin_path(home=home)
            settings_path = global_opencode_settings_path(home=home)
            settings_data = _opencode_bridge_settings(
                v, roots, project_slug=project_slug, context_chars=context_chars
            )
            bak_s = backup_file(settings_path)
            _write_json_atomic(settings_path, settings_data)
            bak_p = backup_file(plugin_path)
            plugin_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(plugin_path, _OPENCODE_BRIDGE_JS)
            results.append(
                {
                    "harness": harness,
                    "status": "installed",
                    "hook_file": str(plugin_path),
                    "settings_file": str(settings_path),
                    "backup": str(bak_p or bak_s) if (bak_p or bak_s) else None,
                }
            )

    return {
        "status": "installed",
        "vault": str(v),
        "project": project_slug,
        "project_roots": [str(r) for r in roots],
        "installed": results,
    }


def uninstall_bridge(
    *,
    agents: Sequence[str] = BRIDGE_HARNESSES,
    home: Path | str | None = None,
) -> dict[str, Any]:
    """Remove ExoMind global bridge handlers without disturbing any unrelated user settings."""
    targets = list(BRIDGE_HARNESSES) if "all" in agents else list(dict.fromkeys(agents))
    removed: list[dict[str, Any]] = []
    for harness in targets:
        if harness not in BRIDGE_HARNESSES:
            raise ValueError(f"Unsupported bridge harness: {harness}")
        if harness in ("claude", "codex"):
            target = global_hook_path(harness, home=home)
            count = 0
            if target.is_file():
                data = _read_json_file(target)
                hooks_map = data.get("hooks")
                if isinstance(hooks_map, dict):
                    for ev in list(hooks_map.keys()):
                        if not isinstance(hooks_map[ev], list):
                            continue
                        cleaned, diff = _strip_bridge_from_groups(hooks_map[ev])
                        if diff:
                            count += diff
                            if cleaned:
                                hooks_map[ev] = cleaned
                            else:
                                del hooks_map[ev]
                    if count:
                        if not hooks_map:
                            del data["hooks"]
                        backup_file(target)
                        _write_json_atomic(target, data)
            removed.append({"harness": harness, "hook_file": str(target), "removed_count": count})
        elif harness == "antigravity":
            target = global_hook_path("antigravity", home=home)
            count = 0
            if target.is_file():
                data = _read_json_file(target)
                if "exomind-bridge" in data:
                    del data["exomind-bridge"]
                    count += 1
                    backup_file(target)
                    _write_json_atomic(target, data)
            count += _remove_gemini_md(home=home)
            removed.append({"harness": harness, "hook_file": str(target), "removed_count": count})
        elif harness == "opencode":
            plugin_path = global_opencode_plugin_path(home=home)
            settings_path = global_opencode_settings_path(home=home)
            count = 0
            if settings_path.is_file():
                try:
                    data = _read_json_file(settings_path)
                    if data.get("managed_by") == OPENCODE_BRIDGE_MANAGED:
                        settings_path.unlink()
                        count += 1
                except Exception:
                    pass
            if plugin_path.is_file():
                try:
                    if OPENCODE_BRIDGE_MARKER in plugin_path.read_text(encoding="utf-8", errors="replace"):
                        plugin_path.unlink()
                        count += 1
                except Exception:
                    pass
            removed.append({"harness": harness, "hook_file": str(plugin_path), "removed_count": count})
    return {"status": "uninstalled", "removed": removed}


def inspect_global_bridge(vault: Path | str | None = None, home: Path | str | None = None) -> dict[str, Any]:
    """Read-only inspection of installed global bridge targets (used by ``bridge status`` and ``doctor``)."""
    vault_res = Path(vault).expanduser().resolve() if vault is not None else None
    harnesses: dict[str, dict[str, Any]] = {}
    any_installed = False
    issues: list[str] = []

    for harness in BRIDGE_HARNESSES:
        target = global_hook_path(harness, home=home)
        entry: dict[str, Any] = {"installed": False, "hook_file": str(target), "healthy": True}
        try:
            if harness in ("claude", "codex"):
                if target.is_file():
                    data = _read_json_file(target)
                    hooks_map = data.get("hooks") if isinstance(data.get("hooks"), dict) else {}
                    events_found: list[str] = []
                    for ev, grps in hooks_map.items():
                        if not isinstance(grps, list):
                            continue
                        for g in grps:
                            hs = g.get("hooks", [g]) if isinstance(g, dict) else []
                            if isinstance(hs, list) and any(_is_bridge_handler(h) for h in hs):
                                events_found.append(ev)
                                break
                    if events_found:
                        entry["installed"] = True
                        entry["events"] = events_found
                        any_installed = True
            elif harness == "antigravity":
                if target.is_file():
                    data = _read_json_file(target)
                    if isinstance(data.get("exomind-bridge"), dict):
                        entry["installed"] = True
                        entry["events"] = list(data["exomind-bridge"].keys())
                        entry["gemini_md"] = global_gemini_md_path(home=home).is_file()
                        any_installed = True
            elif harness == "opencode":
                plugin_path = global_opencode_plugin_path(home=home)
                settings_path = global_opencode_settings_path(home=home)
                if settings_path.is_file():
                    data = _read_json_file(settings_path)
                    if data.get("managed_by") == OPENCODE_BRIDGE_MANAGED:
                        entry["installed"] = True
                        entry["settings_file"] = str(settings_path)
                        entry["plugin_present"] = plugin_path.is_file()
                        if not plugin_path.is_file():
                            entry["healthy"] = False
                            issues.append(f"opencode bridge settings exist but plugin missing: {plugin_path}")
                        if vault_res is not None and data.get("vault"):
                            try:
                                if Path(data["vault"]).resolve() != vault_res:
                                    entry["other_vault"] = data["vault"]
                            except OSError:
                                pass
                        any_installed = True
        except Exception as exc:
            entry["healthy"] = False
            entry["error"] = str(exc)
            issues.append(f"{harness} bridge config unreadable: {exc}")
        harnesses[harness] = entry

    status = "absent" if not any_installed else ("issues" if issues else "ok")
    return {"status": status, "any_installed": any_installed, "harnesses": harnesses, "issues": issues}


def _bridge_quiet(harness: str, native_event: str | None) -> str:
    if harness == "antigravity" and native_event == "Stop":
        return '{"decision":"stop"}'
    return "{}"


def _emit_bridge_context(harness: str, event: str, text: str) -> str:
    from exomind.hooks import sanitize_hook_output, truncate_utf8_bytes

    cleaned = sanitize_hook_output(text).strip()
    if not cleaned:
        return "{}"
    if harness == "antigravity":
        return json.dumps({"injectSteps": [{"systemMessage": {"systemMessage": cleaned}}]}, ensure_ascii=False)
    if harness == "codex":
        cleaned = truncate_utf8_bytes(cleaned, 10_000)
    return json.dumps(
        {"hookSpecificOutput": {"hookEventName": event, "additionalContext": cleaned}},
        ensure_ascii=False,
    )


def run_bridge_event(
    *,
    vault: Path | str,
    harness: str,
    project_roots: Sequence[Path | str],
    raw_stdin: str,
    project_slug: str | None = None,
    context_chars: int = _DEFAULT_CONTEXT_CHARS,
    native_event: str | None = None,
) -> str:
    """Execute one global bridge hook invocation and return JSON output (always fail-open)."""
    quiet_out = _bridge_quiet(harness, native_event)
    try:
        raw_clean = (raw_stdin or "").lstrip("\ufeff").strip()
        payload = json.loads(raw_clean) if raw_clean else {}
        if not isinstance(payload, dict):
            return quiet_out
    except Exception:
        return quiet_out

    # Antigravity fast-exit BEFORE loading workspace
    if harness == "antigravity":
        ev_early = native_event or str(payload.get("hookEventName") or payload.get("hook_event_name") or "")
        if ev_early == "Stop":
            quiet_out = '{"decision":"stop"}'
        if ev_early == "PreInvocation":
            inv_num = payload.get("invocationNum")
            if isinstance(inv_num, int) and not isinstance(inv_num, bool) and inv_num != 0:
                return "{}"
        if ev_early == "Stop" and payload.get("fullyIdle") is not True:
            return '{"decision":"stop"}'

    if os.environ.get("EXOMIND_BRIDGE_SKIP") == "1" or payload.get("no_memory") is True:
        return quiet_out

    v = Path(vault).expanduser().resolve()
    roots = [Path(r).expanduser().resolve() for r in project_roots if Path(r).expanduser().is_dir()]
    if not v.is_dir() or not roots:
        return quiet_out

    # Resolve event name
    event = str(payload.get("hook_event_name") or payload.get("hookEventName") or native_event or "").strip()
    if harness == "antigravity":
        if event == "PreInvocation":
            event = "SessionStart"
        if event not in ("SessionStart", "PostToolUse", "Stop"):
            return quiet_out
    if event not in BRIDGE_EVENTS:
        return quiet_out

    # Resolve cwd & eligibility (skips vault itself and any repo with local .exomind/)
    if harness == "antigravity":
        wpaths = payload.get("workspacePaths")
        if not isinstance(wpaths, list) or not wpaths:
            return quiet_out
        try:
            folders = [Path(p).resolve(strict=True) for p in wpaths if isinstance(p, str) and p.strip()]
        except (OSError, RuntimeError, ValueError):
            return quiet_out
        if not folders or not all(is_eligible_cwd(f, v, roots) for f in folders):
            return quiet_out
        cwd = folders[0]
    else:
        cwd = _extract_cwd(payload, harness)
        if not is_eligible_cwd(cwd, v, roots):
            return quiet_out
        assert cwd is not None

    # Resolve session id
    raw_sid = ""
    for key in ("session_id", "conversationId", "sessionID"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            raw_sid = val.strip()
            break
    if not raw_sid:
        return quiet_out

    # Antigravity nonhuman / abnormal stop filtering
    if harness == "antigravity":
        from exomind.hooks import is_antigravity_nonhuman_turn

        ag_ev = "Stop" if event == "Stop" else "PreInvocation"
        if is_antigravity_nonhuman_turn(payload, event=ag_ev):
            return quiet_out
        if event == "PostToolUse" and payload.get("error"):
            return quiet_out

    from exomind.hooks import (
        collect_live_rules,
        find_project_rules_file,
        filter_rules_for_project,
        read_session_state,
        resolve_active_project_name,
        write_session_state,
    )
    from exomind.onboarding import _card_raw_rule_text, load_active_workspace

    ws = load_active_workspace(v, project_slug=project_slug)
    if ws is None:
        return quiet_out

    repo_root = resolve_repo_root(cwd, roots)
    namespaced_sid = f"bridge:{repo_root}:{raw_sid}"
    project_name = resolve_active_project_name(ws, cwd=repo_root) or repo_root.name

    # PostToolUse: mark external bridge session dirty
    if event == "PostToolUse":
        if payload.get("error"):
            return quiet_out
        sstate = read_session_state(ws, namespaced_sid)
        sstate["dirty_since"] = time.time()
        sstate["started_at"] = sstate.get("started_at") or time.time()
        write_session_state(ws, namespaced_sid, sstate)
        return quiet_out

    # PreCompact / SessionEnd: reset delivery markers quietly
    if event in ("PreCompact", "SessionEnd"):
        sstate = read_session_state(ws, namespaced_sid)
        sstate["delivered_ids"] = []
        sstate["scoped_rules_delivered"] = []
        if event == "SessionEnd":
            sstate["ended_at"] = time.time()
        write_session_state(ws, namespaced_sid, sstate)
        return quiet_out

    # Stop: one-shot bridge receipt reminder if edits occurred without a receipt
    if event == "Stop":
        if os.environ.get("EXOMIND_NO_RECEIPT_REMINDER") == "1" or payload.get("stop_hook_active") is True:
            return quiet_out
        sstate = read_session_state(ws, namespaced_sid)
        if sstate.get("optout"):
            return quiet_out
        dirty_since = sstate.get("dirty_since")
        if dirty_since is None:
            return quiet_out
        last_receipt_at = sstate.get("last_receipt_at")
        if last_receipt_at is not None and float(last_receipt_at) >= float(dirty_since):
            return quiet_out
        reminded_at = sstate.get("reminded_at")
        if reminded_at is not None and float(reminded_at) >= float(dirty_since):
            return quiet_out
        sstate["reminded_at"] = time.time()
        write_session_state(ws, namespaced_sid, sstate)
        slug = project_slug or ws.dialogue_id
        reason = (
            f"ExoMind Bridge Stop Gate ({project_name}): files were edited in this external project session "
            f"without a recorded vault receipt. Record meaningful work with: "
            f"{_bridge_cli(v, slug, 'receipt')} --session-id {_quote_cli_arg(namespaced_sid)} "
            '--summary "<what changed and why>" (or ignore if trivial / no-memory).'
        )
        if harness == "antigravity":
            return json.dumps({"decision": "continue", "reason": reason}, ensure_ascii=False)
        if harness in ("claude", "codex"):
            return json.dumps({"decision": "block", "reason": reason}, ensure_ascii=False)
        return quiet_out

    # SessionStart: bounded bootstrap (global M_rule + matching [kapsam: <proj>] + project Kurallar.md + CLI)
    if event == "SessionStart":
        sstate = read_session_state(ws, namespaced_sid)
        if harness == "antigravity" and native_event == "PreInvocation" and sstate.get("started_at") is not None:
            return quiet_out
        sstate["started_at"] = sstate.get("started_at") or time.time()
        write_session_state(ws, namespaced_sid, sstate)
        if context_chars <= 0:
            return quiet_out

        from exomind.memory_policy import HOOK_CONTEXT_CHAR_CEILING

        slug = project_slug or ws.dialogue_id
        global_rules, _scoped = collect_live_rules(ws)
        matched_rules = filter_rules_for_project(global_rules, project_name)
        q_sid = _quote_cli_arg(namespaced_sid)
        header_lines = [
            f"<!-- ExoMind Bridge | project={project_name} | vault={ws.dialogue_id} | session={namespaced_sid} -->",
            f"ExoMind Bridge active for external project `{project_name}` (repo: `{repo_root.name}`).",
            f"Vault CLI: `{_bridge_cli_prefix(v, slug)}`",
            f'- Recall: `{_bridge_cli(v, slug, "recall")} "<query>"`',
            f'- Save rule/fact: `{_bridge_cli(v, slug, "remember")} "<text>" [--rule]`',
            f'- Closeout receipt: `{_bridge_cli(v, slug, "receipt")} --session-id {q_sid} --summary "<result>"`',
        ]
        # --context-chars caps the bootstrap header only; the rule lane and project rules are exempt
        # (rules are never silently cut) but the whole block stays under the 9,500-char hook ceiling.
        header = _fit_lines(header_lines, context_chars)

        proj_section = ""
        proj_rules_file = find_project_rules_file(ws, project_name)
        if proj_rules_file is not None:
            try:
                body = proj_rules_file.read_text(encoding="utf-8", errors="replace").strip()
                if body:
                    if len(body) > 900:
                        body = body[:897].rstrip() + "..."
                    proj_section = f"\n\n### Project Rules ({proj_rules_file.name})\n{body}"
            except OSError:
                proj_section = ""

        rule_section = ""
        if matched_rules:
            room = HOOK_CONTEXT_CHAR_CEILING - len(header) - len(proj_section) - 120
            rule_lines = ["\n\n### Invariant Rules (M_rule)"]
            used = len(rule_lines[0])
            shown = 0
            for card in matched_rules:
                line = f"\n- {_card_raw_rule_text(card)}"
                if used + len(line) > room:
                    break
                rule_lines.append(line)
                used += len(line)
                shown += 1
            if shown < len(matched_rules):
                rule_lines.append(f"\n[+{len(matched_rules) - shown} more rules: exomind list --tier rule]")
            rule_section = "".join(rule_lines)

        text = header + rule_section + proj_section
        if len(text) > HOOK_CONTEXT_CHAR_CEILING:
            text = text[: HOOK_CONTEXT_CHAR_CEILING - 16].rstrip() + "\n...[truncated]"
        return _emit_bridge_context(harness, "SessionStart", text)

    return quiet_out


__all__ = [
    "BRIDGE_EVENTS",
    "BRIDGE_HARNESSES",
    "backup_file",
    "gemini_md_bridge_block",
    "global_codex_config_toml_path",
    "global_gemini_md_path",
    "global_hook_path",
    "global_opencode_plugin_path",
    "global_opencode_settings_path",
    "inspect_global_bridge",
    "install_bridge",
    "resolve_bridge_vault",
    "is_eligible_cwd",
    "is_vault_or_local_exomind",
    "print_bridge_config",
    "refused_project_root",
    "resolve_repo_root",
    "run_bridge_event",
    "uninstall_bridge",
]
