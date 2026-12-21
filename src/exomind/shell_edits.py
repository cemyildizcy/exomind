# Portions ported/adapted from AvenoxBeyin v3.29.0 (avenoxai/avenoxbeyin, beyin_v3_shell_edits.py),
# Copyright (c) 2026 Avenox, MIT License. See NOTICE for the full upstream notice.
"""Workspace Markdown edits made through Claude Code or Antigravity shell tools, checked at Stop.

PostToolUse hooks match only file-editing tools, so shell writes (``sed -i``, heredocs, inline Python,
``Set-Content``) leave the receipt reminder silent. At Stop, this module inspects the bounded tail of
the session transcript (<= 2 MB, <= 200 commands, <= 256 ``os.stat`` calls, <= 2.0 s wall time) and
attributes a command only when a workspace Markdown file it names was modified during that command's
``[issued - 2.0, finished + 2.0]`` window. Excludes generated ExoMind files (``.exomind/*/receipts/``,
``daily/``, ``archive/``), symlinks, and other network shares. Fail-open on any error.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import stat
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from exomind.onboarding import ExoMindWorkspace

TAIL_BYTES = 2 * 1024 * 1024
MAX_COMMANDS = 200
MAX_COMMAND_CHARS = 64 * 1024
MAX_TOKENS = 64
MAX_STATS = 256
MAX_LISTED = 512
PROBE_SECONDS = 2.0
SLACK = 2.0
SHELL_TOOLS = ("Bash", "PowerShell")

_USER_RE = re.compile(rb'"type"\s*:\s*"user"')
_SHELL_RE = re.compile(rb'"name"\s*:\s*"(?:Bash|PowerShell)"')
_RESULT_ID_RE = re.compile(rb'"tool_use_id"\s*:\s*"([^"\\]{1,200})"')
_QUOTE_RE = re.compile(r'["\']')
_DOUBLE_BODY_RE = re.compile(r'(?:[^"\\\n]|\\.)*+')
_SINGLE_RE = re.compile(r"'([^'\n]*)'")
_POSIX_TOKEN_RE = re.compile(r'(?:\\.|[^\s\'"`;|&<>(),=\\])+')
_POWERSHELL_TOKEN_RE = re.compile(r'[^\s\'"`;|&<>(),=]+')
_ESCAPE_RE = re.compile(r"\\(.)")
_GLOB_RE = re.compile(r"[*?\[]")
_CHANGE_DIR_RE = re.compile(
    r'(?:^|[;&|(\n])[^\S\n]*(?:cd|pushd|Set-Location|sl)\s+("[^"\n]+"|\'[^\'\n]+\'|[^\s;&|()<>]+)',
    re.I,
)
MAX_DIRS = 4
_MSYS_DRIVE_RE = re.compile(r"^/(?:cygdrive/)?([A-Za-z])(?:/|$)")
_TRUNCATED_RE = re.compile(r"<truncated [0-9]+ bytes>\Z")
_LAST_WORD_RE = re.compile(r"\S*\Z")


def msys_drive(text: str) -> str:
    """Convert Git Bash / Cygwin drive path ``/c/...`` or ``/cygdrive/c/...`` to ``C:/...``."""
    return _MSYS_DRIVE_RE.sub(lambda m: m.group(1).upper() + ":/", text, count=1)


def other_share(path: Path, root: Path) -> bool:
    """True for a UNC/device path off the workspace root's own share."""
    drive = path.drive
    if not drive.startswith(("\\", "//")):
        return False
    return drive.replace("/", "\\").casefold() != root.drive.replace("/", "\\").casefold()


def _stamp(value: Any) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        moment = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError:
        return None
    return moment.timestamp() if moment.tzinfo is not None else None


def _tail(raw: Any) -> list[bytes] | None:
    """Read complete lines from the last ``TAIL_BYTES`` of a regular, non-link ``.jsonl`` file."""
    if not isinstance(raw, str) or not raw.strip() or "\0" in raw or raw.startswith(("\\\\", "//")):
        return None
    path = Path(raw)
    if not path.is_absolute() or path.suffix.lower() != ".jsonl" or path.drive.startswith(("\\", "//")):
        return None
    try:
        info = path.lstat()
        reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        if not stat.S_ISREG(info.st_mode) or (getattr(info, "st_file_attributes", 0) & reparse):
            return None
        flags = (
            os.O_RDONLY
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        fd = os.open(path, flags)
        try:
            handle = os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            opened = os.fstat(handle.fileno())
            if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(info, opened):
                return None
            start = max(0, opened.st_size - TAIL_BYTES)
            handle.seek(start)
            data = handle.read(TAIL_BYTES)
    except (OSError, ValueError):
        return None
    lines = data.split(b"\n")
    return lines[1:] if start else lines


def _is_prompt(record: dict[str, Any]) -> bool:
    if record.get("isSidechain") is True:
        return False
    if record.get("isMeta") and "origin" not in record:
        return False
    message = record.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return True
    return isinstance(content, list) and not any(
        isinstance(block, dict) and block.get("type") == "tool_result" for block in content
    )


def turn_commands(lines: list[bytes]) -> list[tuple[float, float, str, str | None, bool]]:
    """Return ``[(issued, finished, command, cwd, powershell)]`` for the current Claude turn, oldest first."""
    calls: list[tuple[str, float, str, str | None, bool]] = []
    start = 0
    for index in range(len(lines) - 1, -1, -1):
        line = lines[index]
        user = _USER_RE.search(line) is not None and b'"tool_result"' not in line
        shell = b'"tool_use"' in line and _SHELL_RE.search(line) is not None
        if not user and not shell:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        if record.get("type") == "user":
            if _is_prompt(record):
                start = index + 1
                break
            continue
        if record.get("type") != "assistant":
            continue
        moment = _stamp(record.get("timestamp"))
        message = record.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if moment is None or not isinstance(content, list):
            continue
        cwd = record.get("cwd") if isinstance(record.get("cwd"), str) else None
        for block in reversed(content):
            if not isinstance(block, dict) or block.get("type") != "tool_use" or block.get("name") not in SHELL_TOOLS:
                continue
            data = block.get("input")
            command = data.get("command") if isinstance(data, dict) else None
            if isinstance(command, str) and command.strip() and isinstance(block.get("id"), str) and block["id"]:
                calls.append(
                    (block["id"], moment, command[:MAX_COMMAND_CHARS], cwd, block.get("name") == "PowerShell")
                )
        if len(calls) >= MAX_COMMANDS:
            break
    if not calls:
        return []
    pending = {call[0] for call in calls}
    finished: dict[str, float] = {}
    for line in lines[start:]:
        if b'"tool_result"' not in line:
            continue
        ids = {m.group(1).decode("utf-8", "replace") for m in _RESULT_ID_RE.finditer(line)} & pending
        if not ids:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("type") != "user":
            continue
        message = record.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        moment = _stamp(record.get("timestamp"))
        if moment is None or not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("tool_use_id") in ids:
                finished.setdefault(block["tool_use_id"], moment)
    found = [
        (moment, finished[tool], command, cwd, powershell)
        for tool, moment, command, cwd, powershell in calls
        if tool in finished
    ]
    found.reverse()
    return found


def antigravity_arg(value: Any, *, prefix: bool = False) -> str | None:
    """Decode an Antigravity JSON-quoted ``run_command`` argument, tolerating ``<truncated N bytes>`` prefixes."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text.startswith('"'):
        return text or None
    decoded: Any = None
    if len(text) >= 2 and text.endswith('"'):
        try:
            decoded = json.loads(text)
        except ValueError:
            return None
    elif prefix and _TRUNCATED_RE.search(text):
        match = _TRUNCATED_RE.search(text)
        assert match is not None
        head = text[: match.start()]
        for drop in range(7):
            try:
                decoded = json.loads(head[: len(head) - drop] + '"')
            except ValueError:
                continue
            if isinstance(decoded, str):
                decoded = _LAST_WORD_RE.sub("", decoded)
            break
    if not isinstance(decoded, str) or not decoded.strip():
        return None
    return decoded


def _norm_ag_step_type(step_type: Any) -> str:
    if not isinstance(step_type, str):
        return ""
    if step_type.startswith("CORTEX_STEP_TYPE_"):
        return step_type[len("CORTEX_STEP_TYPE_") :]
    return step_type


def antigravity_turn_commands(
    lines: list[bytes], *, powershell: bool | None = None
) -> list[tuple[float, float, str, str | None, bool]]:
    """Return ``[(issued, finished, command, cwd, powershell)]`` for the current Antigravity turn, oldest first."""
    is_powershell = (os.name == "nt") if powershell is None else bool(powershell)
    calls: list[tuple[float, float, str, str | None, bool]] = []
    next_planner: float | None = None
    latest_after: float | None = None
    for index in range(len(lines) - 1, -1, -1):
        line = lines[index]
        if not line or not line.strip():
            continue
        if next_planner is not None:
            if (
                b"PLANNER_RESPONSE" not in line
                and b"USER_INPUT" not in line
                and b"CHECKPOINT" not in line
            ):
                continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        step_type = _norm_ag_step_type(row.get("type"))
        if step_type in ("USER_INPUT", "CHECKPOINT"):
            break
        moment = _stamp(row.get("created_at"))
        if step_type == "PLANNER_RESPONSE":
            finished = next_planner if next_planner is not None else latest_after
            tool_calls = row.get("tool_calls")
            if moment is not None and finished is not None and finished >= moment and isinstance(tool_calls, list):
                for call in reversed(tool_calls):
                    if not isinstance(call, dict) or call.get("name") != "run_command":
                        continue
                    args = call.get("args")
                    if not isinstance(args, dict):
                        continue
                    command = antigravity_arg(args.get("CommandLine"), prefix=True)
                    if command is not None:
                        cwd = antigravity_arg(args.get("Cwd"))
                        calls.append((moment, finished, command[:MAX_COMMAND_CHARS], cwd, is_powershell))
                        if len(calls) >= MAX_COMMANDS:
                            break
            if moment is not None:
                next_planner = moment
            if len(calls) >= MAX_COMMANDS:
                break
        if moment is not None and (latest_after is None or moment > latest_after):
            latest_after = moment
    calls.reverse()
    return calls


def _quoted(command: str):
    position, dead = 0, 0
    while True:
        found = _QUOTE_RE.search(command, position)
        if found is None:
            return
        start = found.start()
        if command[start] == "'":
            single = _SINGLE_RE.match(command, start)
            if single is None:
                position = start + 1
                continue
            yield start, single.end(), single.group(1), False
            position = single.end()
            continue
        if start < dead:
            position = start + 1
            continue
        m_dbl = _DOUBLE_BODY_RE.match(command, start + 1)
        stop = m_dbl.end() if m_dbl is not None else start + 1
        if command.startswith('"', stop):
            yield start, stop + 1, command[start + 1 : stop], True
            position = stop + 1
        else:
            dead, position = stop, start + 1


def markdown_tokens(command: str, powershell: bool = False) -> list[str]:
    """Extract path-like ``.md`` tokens from a shell command (quoted strings first, then unquoted)."""
    found: list[str] = []

    def _add(text: str) -> None:
        text = text.strip()
        if (
            text
            and len(text) <= 4096
            and text.casefold().endswith(".md")
            and "://" not in text
            and not any(mark in text for mark in ("$", "`", "\0", "\n", "{", "}"))
        ):
            if text not in found and len(found) < MAX_TOKENS:
                found.append(text)

    pieces: list[str] = []
    last = 0
    for start, end, text, double in _quoted(command):
        _add(text if powershell or not double else _ESCAPE_RE.sub(r"\1", text))
        pieces.append(command[last:start])
        last = end
    rest = " ".join([*pieces, command[last:]])
    for match in (_POWERSHELL_TOKEN_RE if powershell else _POSIX_TOKEN_RE).finditer(rest):
        _add(match.group(0) if powershell else _ESCAPE_RE.sub(r"\1", match.group(0)))
    return found


class _WorkspaceProbe:
    """Stat budget, symlink/share safety, and ExoMind generated-path exclusion for one Stop."""

    def __init__(self, project_root: Path, workspace_dir: Path | None = None) -> None:
        self.root = project_root.resolve()
        self.key = self._key(self.root)
        self.workspace_dir = workspace_dir.resolve() if workspace_dir is not None else None
        self.stats = 0

    @staticmethod
    def _key(path: Path | str) -> str:
        return unicodedata.normalize("NFC", str(path)).replace("\\", "/").casefold().rstrip("/")

    def _same_root(self, resolved: Path) -> bool:
        anchor = Path(*resolved.parts[: len(self.root.parts)])
        try:
            return anchor == self.root or os.path.samefile(anchor, self.root)
        except OSError:
            return anchor == self.root

    def _is_excluded_exomind_generated(self, parts: tuple[str, ...]) -> bool:
        folded = [p.casefold() for p in parts]
        if any(p.startswith(".") and p != ".exomind" for p in folded):
            return True
        if ".exomind" in folded:
            idx = folded.index(".exomind")
            rest = folded[idx + 1 :]
            # .exomind/<project>/{receipts,daily,archive}/... are generated/archived artifacts
            if len(rest) >= 2 and rest[1] in ("receipts", "daily", "archive"):
                return True
            if any(seg in ("receipts", "daily", "archive") for seg in rest):
                return True
            # Only treat non-.exomind workspace notes as edits unless explicitly allowed;
            # exclude .exomind/ internal files except none (receipts/daily/archive/cards/etc.)
            return True
        if folded and folded[0] in ("receipts", "daily", "archive"):
            return True
        return False

    def relative(self, path: Path) -> str | None:
        try:
            if other_share(path, self.root):
                return None
            if path.is_symlink():
                return None
            resolved = path.resolve()
            key = self._key(resolved)
            if not key.startswith(self.key + "/") or not self._same_root(resolved):
                return None
        except (OSError, RuntimeError, ValueError):
            return None
        parts = resolved.parts[len(self.root.parts) :]
        if not parts or not parts[-1].casefold().endswith(".md"):
            return None
        if self._is_excluded_exomind_generated(parts):
            return None
        return "/".join(unicodedata.normalize("NFC", part) for part in parts)

    def relative_dir(self, path: Path) -> str | None:
        try:
            if other_share(path, self.root):
                return None
            if path.is_symlink():
                return None
            resolved = path.resolve()
            key = self._key(resolved)
            if (key == self.key or key.startswith(self.key + "/")) and self._same_root(resolved):
                return key
        except (OSError, RuntimeError, ValueError):
            pass
        return None

    def expand(self, path: Path) -> list[Path]:
        if not _GLOB_RE.search(path.name):
            return [path]
        if self.stats >= MAX_STATS or _GLOB_RE.search(str(path.parent)) or self.relative_dir(path.parent) is None:
            return []
        self.stats += 1
        matches: list[Path] = []
        try:
            with os.scandir(path.parent) as entries:
                for count, entry in enumerate(entries):
                    if count >= MAX_LISTED or len(matches) >= MAX_STATS:
                        break
                    if fnmatch.fnmatchcase(entry.name, path.name):
                        matches.append(path.parent / entry.name)
        except (OSError, ValueError):
            return []
        return sorted(matches)

    def changed(self, path: Path, since: float, until: float) -> tuple[str, float] | None:
        if self.stats >= MAX_STATS:
            return None
        self.stats += 1
        rel = self.relative(path)
        if rel is None:
            return None
        try:
            info = os.stat(path)
        except (OSError, ValueError):
            return None
        if not stat.S_ISREG(info.st_mode) or not (since <= info.st_mtime <= until):
            return None
        return rel, info.st_mtime


def _paths(token: str, bases: list[Path], powershell: bool = False):
    if os.name == "nt" and not powershell:
        token = msys_drive(token)
    variants = [token]
    for form in ("NFC", "NFD"):
        other = unicodedata.normalize(form, token)
        if other not in variants:
            variants.append(other)
    for text in variants:
        path = Path(os.path.expanduser(text) if text.startswith("~") else text)
        if path.is_absolute():
            yield path
        else:
            for base in bases:
                yield base / path


def detect_shell_markdown_edit(
    payload: dict[str, Any],
    ws: ExoMindWorkspace | Path,
    *,
    harness: str = "claude",
) -> dict[str, Any] | None:
    """Return ``{"at": float, "files": [rel, ...]}`` if a shell command modified a workspace ``.md`` file, else None."""
    try:
        if harness == "claude":
            lines = _tail(payload.get("transcript_path"))
            commands = turn_commands(lines) if lines else []
        elif harness == "antigravity":
            lines = _tail(payload.get("transcriptPath"))
            commands = antigravity_turn_commands(lines) if lines else []
        else:
            return None
        if not commands:
            return None
        if isinstance(ws, Path):
            probe = _WorkspaceProbe(ws)
        else:
            probe = _WorkspaceProbe(ws.project_root, ws.workspace_dir)

        cwd = payload.get("cwd")
        workspaces = payload.get("workspacePaths") if harness == "antigravity" else None
        workspace_bases = list(workspaces[:16]) if isinstance(workspaces, (list, tuple)) else []
        first: float | None = None
        found_files: list[str] = []
        deadline = time.monotonic() + PROBE_SECONDS

        for moment, done, command, record_cwd, powershell in commands:
            if time.monotonic() > deadline:
                break
            bases: list[Path] = []
            for base in (record_cwd, cwd, *workspace_bases, str(probe.root)):
                if not isinstance(base, str) or not base.strip() or "\0" in base:
                    continue
                candidate = Path(base)
                if candidate.is_absolute() and not other_share(candidate, probe.root) and candidate not in bases:
                    bases.append(candidate)
            limit = len(bases) + MAX_DIRS
            for match in _CHANGE_DIR_RE.finditer(command):
                folder = match.group(1).strip("'\"")
                if not folder or "$" in folder or "`" in folder or folder.startswith("~"):
                    continue
                if os.name == "nt" and not powershell:
                    folder = msys_drive(folder)
                for base in list(bases):
                    if len(bases) < limit and (base / folder) not in bases:
                        bases.append(base / folder)
            seen: set[Path] = set()
            for token in markdown_tokens(command, powershell=powershell):
                for path in _paths(token, bases, powershell):
                    for concrete in probe.expand(path):
                        if concrete in seen:
                            continue
                        seen.add(concrete)
                        hit = probe.changed(concrete, moment - SLACK, done + SLACK)
                        if hit is not None:
                            if first is None:
                                first = moment
                            if hit[0] not in found_files:
                                found_files.append(hit[0])
            if probe.stats >= MAX_STATS:
                break
        return None if first is None else {"at": first, "files": found_files}
    except Exception:
        return None


__all__ = [
    "MAX_COMMANDS",
    "MAX_STATS",
    "PROBE_SECONDS",
    "SLACK",
    "TAIL_BYTES",
    "antigravity_arg",
    "antigravity_turn_commands",
    "detect_shell_markdown_edit",
    "markdown_tokens",
    "msys_drive",
    "other_share",
    "turn_commands",
]
