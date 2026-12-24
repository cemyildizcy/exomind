"""Workspace health diagnostics (`exomind doctor`) and two-way Markdown <-> SQLite sync (`exomind sync`)."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import yaml

from exomind.locking import vault_lock, vault_locked
from exomind.contracts import MemoryCard, MemoryTier
from exomind.storage.markdown_cards import card_to_dict
from exomind.storage.sqlite_fts import SQLiteFTSStore
from exomind.tokenization import TiktokenCounter
from exomind import __version__
from exomind.continuity import _split_session_cards, measure_continuity_hygiene
from exomind.hooks import (
    _strip_md_for_prompt,
    detect_installed_hooks,
    inspect_configured_hook_and_mcp_commands,
    install_agent_hooks,
    install_mcp_config,
)
from exomind.jev import probe_jev_status
from exomind.memory_policy import (
    DEFAULT_RULE_LANE_TOKENS,
    HARNESS_CONTEXT_CHAR_CEILINGS,
    HOOK_CONTEXT_CHAR_CEILING,
    describe_rule_lane,
    is_card_expired,
    normalize_rule_text,
    parse_rules_md_bullets,
    parse_rules_view_marker,
    rules_view_sha,
    resolve_rule_lane_tokens,
)
from exomind.onboarding import (
    ExoMindWorkspace,
    _card_raw_rule_text,
    _ensure_exomind_gitignore,
    _is_card_active,
    _render_core_md,
    _render_goals_md,
    _render_journal_md,
    _render_knowledge_index_md,
    _render_last_session_md,
    _render_rules_md,
    _render_threads_md,
    _scaffold_obsidian_vault,
)
from exomind.updater import (
    CURRENT_SCHEMA_VERSION,
    _parse_utc_iso,
    _pid_is_alive,
    create_backup_snapshot,
    detect_installed_mcp_targets,
    init_version_state,
    migration_lock_path,
    read_version_state,
    version_file_path,
)

# Deprecated alias (<= v0.6.5 hard-coded 250). The product rule lane is configured per workspace via
# ``profile.rule_lane_tokens`` (default None = unlimited); B_rule <= 250 remains the research invariant.
RULES_OPENING_BUDGET_CAP = DEFAULT_RULE_LANE_TOKENS
_CONFLICT_MARKER_RE = re.compile(r"^(<{7}|={7}|>{7})(?:\s|$)")


def _parse_rules_md_lines(rules_path: Path) -> list[str]:
    """Active rule texts from Rules.md (bullets + continuation lines, whitespace-normalized)."""
    if not rules_path.exists():
        return []
    return parse_rules_md_bullets(rules_path.read_text(encoding="utf-8", errors="replace"))


def _check_sqlite_integrity(sqlite_path: Path) -> tuple[bool, str]:
    """Inspect SQLite integrity safely before opening WAL mode."""
    if not sqlite_path.exists():
        return False, "missing"
    try:
        with closing(sqlite3.connect(str(sqlite_path))) as conn:
            row = conn.execute("PRAGMA integrity_check;").fetchone()
            msg = str(row[0]) if row else "unknown"
            return msg.lower() == "ok", msg
    except Exception as exc:
        return False, f"error: {exc}"


def _scan_locks_and_corruption(ws: ExoMindWorkspace, root_dir: Path) -> dict[str, Any]:
    """Check migration lock, JSON/YAML config validity, UTF-8 decoding, and Git conflict markers."""
    lpath = migration_lock_path(root_dir)
    lock_info: dict[str, Any] = {"present": False, "pid": None, "stale": False, "started_at_utc": None}
    if lpath.exists():
        lock_info["present"] = True
        try:
            ldata = json.loads(lpath.read_text(encoding="utf-8"))
            pid = int(ldata.get("pid", 0)) or None
            started_str = ldata.get("started_at_utc")
            lock_info["pid"] = pid
            lock_info["started_at_utc"] = started_str
            started_dt = _parse_utc_iso(started_str)
            age_stale = started_dt is not None and (datetime.now(timezone.utc) - started_dt) > timedelta(hours=1)
            pid_alive = _pid_is_alive(pid) if pid else False
            lock_info["stale"] = (not pid_alive) or age_stale
        except Exception:
            lock_info["stale"] = True

    corrupt_files: list[dict[str, Any]] = []
    conflict_markers: list[dict[str, Any]] = []

    # 1. JSON files
    json_targets = [
        root_dir / ".exomind" / "active.json",
        version_file_path(root_dir),
        root_dir / ".claude" / "settings.json",
        root_dir / ".codex" / "hooks.json",
        root_dir / ".agents" / "hooks.json",
        root_dir / ".mcp.json",
        root_dir / ".cursor" / "mcp.json",
    ]
    for jpath in json_targets:
        if not jpath.exists():
            continue
        rel = str(jpath.relative_to(root_dir)) if jpath.is_relative_to(root_dir) else str(jpath)
        try:
            loaded = json.loads(jpath.read_text(encoding="utf-8-sig"))
            if not isinstance(loaded, dict):
                corrupt_files.append({"file": rel, "line": 1, "error": "Expected JSON object"})
        except UnicodeDecodeError as exc:
            corrupt_files.append({"file": rel, "line": None, "error": f"Invalid UTF-8: {exc}"})
        except json.JSONDecodeError as exc:
            corrupt_files.append({"file": rel, "line": exc.lineno, "error": f"Invalid JSON: {exc.msg}"})

    # 2. profile.yaml
    if ws.profile_path.exists():
        rel = (
            str(ws.profile_path.relative_to(root_dir))
            if ws.profile_path.is_relative_to(root_dir)
            else str(ws.profile_path)
        )
        try:
            loaded_yaml = yaml.safe_load(ws.profile_path.read_text(encoding="utf-8"))
            if not isinstance(loaded_yaml, dict):
                corrupt_files.append({"file": rel, "line": 1, "error": "Expected YAML mapping"})
        except UnicodeDecodeError as exc:
            corrupt_files.append({"file": rel, "line": None, "error": f"Invalid UTF-8: {exc}"})
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            line_no = (mark.line + 1) if mark is not None else None
            corrupt_files.append({"file": rel, "line": line_no, "error": f"Invalid YAML: {exc}"})

    # 3. Companion Markdown files: UTF-8 & Git conflict markers
    md_targets = [
        ws.core_path,
        ws.rules_path,
        ws.goals_path,
        ws.last_session_path,
        ws.threads_path,
        ws.journal_path,
    ]
    for mpath in md_targets:
        if not mpath.exists():
            continue
        rel = str(mpath.relative_to(root_dir)) if mpath.is_relative_to(root_dir) else str(mpath)
        try:
            text = mpath.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            corrupt_files.append({"file": rel, "line": None, "error": f"Invalid UTF-8: {exc}"})
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            m = _CONFLICT_MARKER_RE.match(line)
            if m:
                conflict_markers.append({"file": rel, "line": lineno, "marker": m.group(1)})
                break

    ok = (not lock_info["present"]) and (not corrupt_files) and (not conflict_markers)
    return {
        "ok": ok,
        "migration_lock": lock_info,
        "corrupt_files": corrupt_files,
        "conflict_markers": conflict_markers,
    }


_SCHEMA_PROBE_EVENTS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("session-start", "SessionStart", {"hook_event_name": "SessionStart", "source": "startup"}),
    ("user-prompt", "UserPromptSubmit", {"hook_event_name": "UserPromptSubmit", "prompt": "doctor probe database rule"}),
    ("post-tool", "PostToolUse", {"hook_event_name": "PostToolUse", "tool_input": {"file_path": "src/probe.py"}}),
    ("pre-compact", "PreCompact", {"hook_event_name": "PreCompact", "trigger": "manual"}),
    ("stop", "Stop", {"hook_event_name": "Stop"}),
    ("session-end", "SessionEnd", {"hook_event_name": "SessionEnd", "reason": "exit"}),
)


def probe_hook_output_schema(harnesses: Sequence[str] = ("claude", "codex", "antigravity")) -> dict[str, Any]:
    """Run each hook event in a temporary workspace and validate stdout against the harness schema."""
    import tempfile

    from exomind.cli import main as cli_main
    from exomind.hooks import validate_hook_output
    from exomind.onboarding import ExoMindProfile, init_exomind_workspace

    violations: list[str] = []
    probed = 0
    prev_update = os.environ.get("EXOMIND_NO_UPDATE_CHECK")
    os.environ["EXOMIND_NO_UPDATE_CHECK"] = "1"
    try:
        with tempfile.TemporaryDirectory(prefix="exomind-schema-") as tmp:
            root = Path(tmp)
            ws = init_exomind_workspace(root, ExoMindProfile(language="en", user_name="Probe", project_name="Probe"))
            ws.remember("Always use SQLite for the local database.", force_rule=True)
            ws.remember("Prefer pathlib in python files.", force_rule=True, paths="src/**/*.py")
            for harness in harnesses:
                for action, event, payload in _SCHEMA_PROBE_EVENTS:
                    body = dict(payload)
                    if harness == "antigravity":
                        body = {"conversationId": f"probe-{action}", "invocationNum": 0, "fullyIdle": True, **body}
                        cli_action = "pre-invocation" if action in ("session-start", "user-prompt") else action
                    else:
                        body["session_id"] = f"probe-{harness}"
                        cli_action = action
                    out: list[str] = []
                    try:
                        cli_main(
                            ["hook", cli_action, "--harness", harness, "--dir", str(root)],
                            output_fn=out.append,
                            stdin_text=json.dumps(body),
                        )
                    except SystemExit:
                        pass
                    probed += 1
                    raw = out[-1] if out else ""
                    for err in validate_hook_output(harness, event, raw):
                        violations.append(f"[{harness}] {event}: {err}")
    except Exception as exc:  # never let the probe itself break doctor
        return {"ok": True, "probed": probed, "violations": [], "skipped": str(exc)[:200]}
    finally:
        if prev_update is None:
            os.environ.pop("EXOMIND_NO_UPDATE_CHECK", None)
        else:
            os.environ["EXOMIND_NO_UPDATE_CHECK"] = prev_update
    return {"ok": not violations, "probed": probed, "violations": violations}


def _probe_args(entry: dict[str, Any], root: Path) -> list[str] | None:
    exe = entry["executable"]
    args = entry["args"]
    module = args[:2] == ["-m", "exomind"]
    options = args[2:] if module else args
    python = Path(sys.executable).absolute()
    scripts = python.parent.resolve()
    prefix = Path(sys.prefix).resolve()
    own_project_venv = sys.prefix != sys.base_prefix and prefix.is_relative_to(root)

    def find(path: Path) -> Path | None:
        found = shutil.which(str(path))
        if not found and os.name == "nt" and not path.suffix:
            # Python 3.11 does not apply PATHEXT to absolute commands.
            for ext in (".exe", ".com", ".cmd", ".bat"):
                found = shutil.which(str(path.with_suffix(ext)))
                if found:
                    break
        return Path(found) if found else None

    def resolve(command: str) -> Path | None:
        path = Path(command)
        if path.name != command:
            return find(root / path)
        search = os.get_exec_path()
        if os.name == "nt":
            search = [str(root), *search]
        for directory in search:
            found = find(Path(directory).absolute() / command)
            if found:
                return found
        return None

    def own_python(path: Path) -> bool:
        return (
            path.parent.resolve() == scripts
            and path.resolve() == python.resolve()
            and (not path.absolute().is_relative_to(root) or own_project_venv)
        )

    path = resolve(exe)
    opencode = entry["file"] == ".opencode/plugins/exomind.js"
    if module:
        if path is None or not own_python(path):
            return None
    elif path is None and exe == "exomind" and opencode:
        # The v1.0.5 plugin has only the default Python fallbacks.
        fallback = entry.get("python_fallback")
        if fallback and ((candidate := resolve(fallback)) is None or not own_python(candidate)):
            return None
    else:
        if path is None or path.name.lower() not in ("exomind", "exomind.exe", "exomind.cmd", "exomind.bat"):
            return None
        target = path.resolve()
        own_launcher = target.parent == scripts and target.name.lower() in ("exomind", "exomind.exe", "exomind.cmd", "exomind.bat")
        if path.absolute().is_relative_to(root) or target.is_relative_to(root):
            if not own_launcher or (target.is_relative_to(root) and not (own_project_venv and target.is_relative_to(prefix))):
                return None
        elif not (
            own_launcher or path == resolve("exomind")
            or path.parent.resolve() == (Path.home() / ".local" / "bin").resolve()
        ):
            return None

    if entry["kind"] == "mcp":
        if not options or options[0] != "mcp":
            return None
        flags: dict[str, str] = {}
        for flag, value in zip(options[1::2], options[2::2]):
            if flag not in ("--dir", "--project") or flag in flags or not value or value.startswith("-"):
                return None
            flags[flag] = value
        if len(options) != 1 + 2 * len(flags):
            return None
        if "--dir" in flags and (root / flags["--dir"]).resolve() != root:
            return None
        return ["mcp", "--dir", str(root), *(["--project", flags["--project"]] if "--project" in flags else [])]

    if options != ["--version"]:
        return None
    raw = entry["command"]
    prefix = re.escape(exe)
    program = rf"""(?:{prefix}|"{prefix}"|'{prefix}')"""
    if module:
        program += r"\s+-m\s+exomind"
    if opencode:
        return ["--version"] if re.fullmatch(program, raw) else None
    match = re.fullmatch(program + r"\s+(hook\s+[^\r\n]+)", raw)
    if match is None:
        return None
    lexer = shlex.shlex(match[1], posix=True, punctuation_chars=";&|<>")
    lexer.whitespace_split = True
    lexer.commenters = ""
    if os.name == "nt":
        lexer.escape = ""
    argv = list(lexer)
    if any(arg in ("--help", "-h") or (arg and not arg.strip(";&|<>")) for arg in argv):
        return None

    from exomind.cli import build_parser

    class ProbeParser(argparse.ArgumentParser):
        def error(self, message: str) -> None:
            raise ValueError(message)

        def exit(self, status: int = 0, message: str | None = None) -> None:
            raise ValueError(message or "Unexpected argument requesting help or version")

        def _print_message(self, message: str | None, file: Any = None) -> None:
            pass

    try:
        parsed = build_parser(ProbeParser).parse_args(argv)
    except ValueError:
        return None
    if getattr(parsed, "dir", None) is not None and (root / parsed.dir).resolve() != root:
        return None
    return ["--version"]


def _probe_executability(root_dir: Path, *, timeout: float = 3.0) -> list[dict[str, Any]]:
    """Live dry-run executability probes for configured MCP servers (`initialize`+`ping`) and hooks (`--version`)."""
    entries = inspect_configured_hook_and_mcp_commands(root_dir)
    results: list[dict[str, Any]] = []
    root = root_dir.resolve()
    package_parent = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(package_parent)}
    # Probe this installation without executing configured launchers or importing from the workspace.
    python = [sys.executable, "-P", "-m", "exomind"]

    init_plus_ping = (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "exomind-doctor", "version": __version__},
                },
            }
        )
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}})
        + "\n"
    )

    for entry in entries:
        kind = entry["kind"]
        target = entry["target"]
        exe = str(entry["executable"])
        t0 = time.perf_counter()

        try:
            args = _probe_args(entry, root)
        except (OSError, RuntimeError, ValueError):
            args = None
        if args is None:
            results.append(
                {
                    "target": target,
                    "executable": exe,
                    "ok": False,
                    "latency_ms": int((time.perf_counter() - t0) * 1000),
                    "error": "Not executed: expected a recognized command for this ExoMind installation.",
                }
            )
            continue

        try:
            if kind == "mcp":
                proc = subprocess.run(
                    [*python, *args],
                    cwd=package_parent,
                    env=env,
                    input=init_plus_ping,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                    check=False,
                )
                latency_ms = int((time.perf_counter() - t0) * 1000)
                if proc.returncode != 0:
                    results.append(
                        {
                            "target": target,
                            "executable": exe,
                            "ok": False,
                            "latency_ms": latency_ms,
                            "error": f"MCP process exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}",
                        }
                    )
                    continue
                responses: dict[int, dict[str, Any]] = {}
                for line in proc.stdout.splitlines():
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        msg = json.loads(s)
                        if isinstance(msg, dict) and isinstance(msg.get("id"), int):
                            responses[msg["id"]] = msg
                    except Exception:
                        continue
                r1 = responses.get(1, {}).get("result", {})
                r2 = responses.get(2, {}).get("result")
                srv_name = r1.get("serverInfo", {}).get("name") if isinstance(r1, dict) else None
                if srv_name == "exomind" and isinstance(r2, dict):
                    results.append(
                        {
                            "target": target,
                            "executable": exe,
                            "ok": True,
                            "latency_ms": latency_ms,
                            "error": None,
                        }
                    )
                else:
                    results.append(
                        {
                            "target": target,
                            "executable": exe,
                            "ok": False,
                            "latency_ms": latency_ms,
                            "error": f"Invalid MCP initialize/ping handshake response (serverInfo={srv_name!r})",
                        }
                    )
            else:
                proc = subprocess.run(
                    [*python, *args],
                    cwd=package_parent,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                    check=False,
                )
                latency_ms = int((time.perf_counter() - t0) * 1000)
                if proc.returncode == 0 and "exomind" in (proc.stdout or "").lower():
                    results.append(
                        {
                            "target": target,
                            "executable": exe,
                            "ok": True,
                            "latency_ms": latency_ms,
                            "error": None,
                        }
                    )
                else:
                    results.append(
                        {
                            "target": target,
                            "executable": exe,
                            "ok": False,
                            "latency_ms": latency_ms,
                            "error": f"Hook CLI probe failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[:200]}",
                        }
                    )
        except Exception as exc:
            results.append(
                {
                    "target": target,
                    "executable": exe,
                    "ok": False,
                    "latency_ms": int((time.perf_counter() - t0) * 1000),
                    "error": str(exc),
                }
            )

    return results


def _card_content_signature(card: MemoryCard) -> dict[str, Any]:
    """Return canonical card dict excluding local-only recall telemetry fields."""
    data = card_to_dict(card)
    data.pop("last_access_ts_hours", None)
    data.pop("retrieval_count", None)
    return data


def _sync_cards_from_markdown(ws: ExoMindWorkspace) -> tuple[int, int]:
    """Incrementally upsert new/changed ``cards/<project>/*.md`` into SQLite, keeping local telemetry.

    ``cards/`` is the cross-machine source of truth (one file per card, merges cleanly). If a card file
    now holds a DIFFERENT card than the local DB row with the same id (legacy ``card_<p>_t<N>`` ids minted
    on two machines, one overwritten by git), the local card is re-keyed to a fresh id instead of lost.
    """
    from exomind.storage.markdown_cards import _same_card_identity

    added = updated = 0
    md_cards = ws.markdown_store.load_dialogue_cards(ws.dialogue_id)
    if not md_cards:
        return 0, 0
    existing_cards = {c.card_id: c for c in ws.sqlite_store.get_causal_cards(ws.dialogue_id, 1e12, 10**9)}
    for md_card in md_cards:
        db_card = existing_cards.get(md_card.card_id)
        if db_card is None:
            ws.sqlite_store.upsert_card(md_card)
            added += 1
        elif not _same_card_identity(md_card, db_card):
            turn_id = db_card.source_turn_ids[0] if db_card.source_turn_ids else db_card.card_id.removeprefix("card_")
            old_id = db_card.card_id
            db_card.card_id = ws._new_card_id(turn_id)
            db_card.metadata["rekeyed_from"] = old_id
            ws.sqlite_store.upsert_card(db_card)
            ws.markdown_store.save_card(db_card)
            ws.sqlite_store.upsert_card(md_card)
            added += 2
        elif _card_content_signature(md_card) != _card_content_signature(db_card):
            md_card.last_access_ts_hours = max(float(md_card.last_access_ts_hours), float(db_card.last_access_ts_hours))
            md_card.retrieval_count = max(int(md_card.retrieval_count), int(db_card.retrieval_count))
            ws.sqlite_store.upsert_card(md_card)
            updated += 1
    return added, updated


def _rules_view_mode(rules_text: str, md_rules: list[str]) -> str:
    """``generated`` (untouched ExoMind view), ``edited`` (hand edit of a view) or ``foreign`` (no marker)."""
    marker = parse_rules_view_marker(rules_text)
    if marker is None:
        return "foreign"
    return "generated" if marker == rules_view_sha(md_rules) else "edited"


def _reconcile_rules_md_to_db(ws: ExoMindWorkspace) -> tuple[int, int]:
    """Three-way Rules.md -> SQLite reconcile (Rules.md is a generated VIEW of ``cards/``).

    * ``generated`` view (marker matches its bullets): never read back - the cards are authoritative, so a
      stale or ``git -X theirs`` copy of Rules.md cannot deactivate or resurrect anything.
    * ``edited`` view (hand edit; marker mismatch) and ``foreign`` view (no marker, e.g. regenerated by
      ExoMind <= 0.6.5): a bullet is ADDED only if it is new relative to this machine's last snapshot and
      no card of any tier/state has the same text (so demoted/superseded rules are not resurrected).
    * A rule is DEACTIVATED only for an ``edited`` view, when its bullet was in the snapshot, is now
      missing, and its card file is unchanged since the snapshot.
    Exact-duplicate active rule rows are always de-duplicated.
    """
    from exomind.onboarding import card_signature_hash

    rules_added_to_db = 0
    rules_deactivated_in_db = 0
    rules_text = ws.rules_path.read_text(encoding="utf-8", errors="replace") if ws.rules_path.exists() else ""
    md_rules = parse_rules_md_bullets(rules_text)
    md_set = set(md_rules)
    mode = _rules_view_mode(rules_text, md_rules)
    snapshot = ws.read_rules_snapshot() or {}
    snap_bullets = {normalize_rule_text(b) for b in snapshot.get("bullets", [])}
    snap_cards: dict[str, str] = dict(snapshot.get("cards", {}))

    all_cards = ws.sqlite_store.get_causal_cards(ws.dialogue_id, 1e12, 10**9)
    all_db_rules = [c for c in all_cards if c.tier == MemoryTier.RULE]
    active_db_rules = [c for c in all_db_rules if _is_card_active(c)]
    active_db_texts = {normalize_rule_text(_card_raw_rule_text(c)) for c in active_db_rules}
    known_texts = {normalize_rule_text(_card_raw_rule_text(c)) for c in all_cards}
    known_texts |= {normalize_rule_text(c.text.split(":", 1)[1]) for c in all_cards if ":" in c.text}

    if mode in ("edited", "foreign"):
        for text in md_rules:
            if text in active_db_texts or text in snap_bullets or text in known_texts:
                continue
            ws.remember(text, speaker="user", force_rule=True, auto_supersede=False)
            rules_added_to_db += 1

    md_card_by_id = {c.card_id: c for c in ws.markdown_store.load_dialogue_cards(ws.dialogue_id)}
    seen_active_texts: set[str] = set()
    for card in active_db_rules:
        norm_txt = normalize_rule_text(_card_raw_rule_text(card))
        reason: str | None = None
        if norm_txt in seen_active_texts:
            reason = "duplicate_rule_dedup"
        elif mode == "edited" and norm_txt not in md_set and norm_txt in snap_bullets:
            file_card = md_card_by_id.get(card.card_id)
            unchanged = (
                file_card is not None
                and card.card_id in snap_cards
                and card_signature_hash(file_card) == snap_cards[card.card_id]
            )
            if unchanged:
                reason = "removed_in_rules_md"
        if reason is None:
            seen_active_texts.add(norm_txt)
            continue
        if card.rule_prop is not None:
            card.rule_prop.active = False
            card.rule_prop.superseded_by = reason
        else:
            card.metadata["archived"] = True
            card.metadata["archived_reason"] = reason
        ws.sqlite_store.upsert_card(card)
        ws.markdown_store.save_card(card)
        rules_deactivated_in_db += 1
    return rules_added_to_db, rules_deactivated_in_db


def _record_reconciled_snapshot(ws: ExoMindWorkspace) -> None:
    """Rules.md and SQLite agree now: remember this as the base for the next three-way reconcile."""
    ws._record_rules_snapshot(
        ws.sqlite_store.get_causal_cards(ws.dialogue_id, 1e12, 10**9, tiers=[MemoryTier.RULE])
    )


def _rules_view_needs_regeneration(ws: ExoMindWorkspace) -> bool:
    """Regenerate Rules.md only on a real rule-set change (or to refresh a hand-edited view's marker)."""
    if not ws.rules_path.exists():
        return True
    text = ws.rules_path.read_text(encoding="utf-8", errors="replace")
    md_rules = parse_rules_md_bullets(text)
    active = [
        normalize_rule_text(_card_raw_rule_text(c))
        for c in ws.sqlite_store.get_causal_cards(ws.dialogue_id, 1e12, 10**9, tiers=[MemoryTier.RULE])
        if _is_card_active(c)
    ]
    if set(md_rules) != set(active) or len(md_rules) != len(set(md_rules)):
        return True
    return _rules_view_mode(text, md_rules) == "edited"


def _markdown_state_signature(ws: ExoMindWorkspace) -> str | None:
    """Cheap signature of Rules.md + ``cards/<project>/*.md`` (name, mtime, size via authoritative stat)."""
    import hashlib
    import os

    digest = hashlib.sha256()
    try:
        st = os.stat(ws.rules_path)
        digest.update(f"rules:{st.st_mtime_ns}:{st.st_size}".encode())
    except OSError:
        digest.update(b"rules:missing")
    for path in ws.markdown_store.list_card_paths(ws.dialogue_id):
        try:
            st = path.stat()
        except OSError:
            continue
        digest.update(f"{path.name}:{st.st_mtime_ns}:{st.st_size}".encode("utf-8", "replace"))
    return digest.hexdigest()


def reconcile_markdown_if_changed(ws: ExoMindWorkspace) -> dict[str, Any] | None:
    """Mtime-gated Markdown -> SQLite reconcile for hooks (git pull from another machine, Rules.md hand edits).

    1. ``cards/`` -> SQLite (source of truth; legacy id collisions are re-keyed, never lost).
    2. Three-way Rules.md reconcile (see :func:`_reconcile_rules_md_to_db`) - safe against stale views,
       ``git pull -X theirs`` resolutions and views regenerated by older versions.
    3. Rules.md is regenerated only when the active rule set really differs.
    Skips when Rules.md has merge-conflict markers. Returns ``None`` when nothing changed.
    """
    key = f"md_reconcile_sig:{ws.dialogue_id}"
    sig = _markdown_state_signature(ws)
    if sig is None or ws.sqlite_store.get_meta(key) == sig:
        return None
    with vault_lock(ws.workspace_dir):
        sig = _markdown_state_signature(ws)
        if sig is None or ws.sqlite_store.get_meta(key) == sig:
            return None
        return _reconcile_markdown(ws, key)


def _reconcile_markdown(ws: ExoMindWorkspace, key: str) -> dict[str, Any]:
    if ws.rules_path.exists():
        rules_text = ws.rules_path.read_text(encoding="utf-8", errors="replace")
        if any(_CONFLICT_MARKER_RE.match(ln) for ln in rules_text.splitlines()):
            return {"skipped": "rules_md_conflict_markers", "cards_added": 0, "cards_updated": 0,
                    "rules_added": 0, "rules_deactivated": 0, "rules_md_regenerated": False}
    added, updated = _sync_cards_from_markdown(ws)
    r_added = r_deact = 0
    if ws.rules_path.exists():
        r_added, r_deact = _reconcile_rules_md_to_db(ws)
    regenerated = _rules_view_needs_regeneration(ws)
    if regenerated:
        ws.sync_rules_files()  # also records the snapshot
    else:
        _record_reconciled_snapshot(ws)
    ws.sqlite_store.set_meta({key: _markdown_state_signature(ws) or ""})
    return {"skipped": None, "cards_added": added, "cards_updated": updated,
            "rules_added": r_added, "rules_deactivated": r_deact, "rules_md_regenerated": regenerated}


def sync_workspace(ws: ExoMindWorkspace, *, skip_rules_sync: bool = False) -> dict[str, Any]:
    """Two-way Markdown <-> SQLite repair & synchronization (`exomind sync` / `exomind doctor --fix`).

    1. If ``memory.sqlite`` is missing or corrupt, backs up any corrupt file and rebuilds
       SQLite from ``cards/<project>/*.md``.
    2. If ``memory.sqlite`` is healthy, incrementally upserts new or modified ``cards/<project>/*.md``
       cards into SQLite while preserving local recall telemetry (`last_access_ts_hours`, `retrieval_count`).
    3. Restores missing companion Markdown files and optional Obsidian config without
       overwriting user-edited files.
    4. Reconciles ``Rules.md`` <-> SQLite active ``RULE`` cards (honoring Markdown as Source
       of Truth when ``Rules.md`` exists, or restoring ``Rules.md`` from SQLite if missing).
    5. Rebuilds SQLite FTS5 index rows.

    Steps 1-5 hold the vault lock. Indexing the vault's own notes afterwards only writes SQLite and can take
    minutes on a large vault, so it must not block other agents.
    """
    report = _sync_workspace_files(ws, skip_rules_sync=skip_rules_sync)
    actions = report["actions"]

    from exomind.vault_index import sync_vault_docs

    v_sync = sync_vault_docs(ws)
    if v_sync["added"] or v_sync["updated"] or v_sync["removed"]:
        actions.append(
            f"Synced vault Markdown index (total={v_sync['indexed_total']}, "
            f"added={v_sync['added']}, updated={v_sync['updated']}, removed={v_sync['removed']})"
        )

    from exomind.portable import maybe_auto_export

    auto_exp = maybe_auto_export(ws)
    if auto_exp and auto_exp.get("exported"):
        actions.append(f"Auto-exported context bundle to {auto_exp['path']}")
    elif auto_exp and auto_exp.get("error"):
        actions.append(f"Auto-export failed: {auto_exp['error']}")
    report["vault_docs"] = v_sync
    report["auto_export"] = auto_exp
    return report


@vault_locked
def _sync_workspace_files(ws: ExoMindWorkspace, *, skip_rules_sync: bool) -> dict[str, Any]:
    actions: list[str] = []
    _ensure_exomind_gitignore(ws.workspace_dir.parent)
    sqlite_ok, sqlite_msg = _check_sqlite_integrity(ws.sqlite_path)
    rebuilt_from_cards = 0
    cards_added_from_md = 0
    cards_updated_from_md = 0

    if not sqlite_ok:
        if ws.sqlite_path.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            backup = ws.workspace_dir / f"memory.sqlite.corrupt.{stamp}.bak"
            shutil.move(str(ws.sqlite_path), str(backup))
            for suffix in ("-wal", "-shm"):
                sidecar = Path(str(ws.sqlite_path) + suffix)
                if sidecar.exists():
                    sidecar.unlink()
            actions.append(f"Backed up corrupt SQLite ({sqlite_msg}) to {backup.name}")
        ws._sqlite_store = SQLiteFTSStore(ws.sqlite_path)
        md_cards = ws.markdown_store.load_dialogue_cards(ws.dialogue_id)
        for card in md_cards:
            ws.sqlite_store.upsert_card(card)
            rebuilt_from_cards += 1
        actions.append(f"Rebuilt SQLite store from {rebuilt_from_cards} Markdown card(s)")
    else:
        cards_added_from_md, cards_updated_from_md = _sync_cards_from_markdown(ws)
        if cards_added_from_md or cards_updated_from_md:
            actions.append(
                f"Synced Markdown cards -> SQLite (added={cards_added_from_md}, updated={cards_updated_from_md})"
            )

    # Ensure required subdirectories exist
    for sub in ("cards", "daily", "knowledge/concepts", "receipts", "archive"):
        (ws.workspace_dir / sub).mkdir(parents=True, exist_ok=True)

    # Restore missing companion files without clobbering existing user files
    rules_was_missing = not ws.rules_path.exists()
    scaffold_map = [
        (ws.core_path, _render_core_md),
        (ws.goals_path, _render_goals_md),
        (ws.last_session_path, _render_last_session_md),
        (ws.threads_path, _render_threads_md),
        (ws.journal_path, _render_journal_md),
        (ws.knowledge_index_path, _render_knowledge_index_md),
    ]
    for path, renderer in scaffold_map:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(renderer(ws.profile), encoding="utf-8")
            actions.append(f"Restored missing {path.relative_to(ws.workspace_dir)}")

    if ws.profile.obsidian:
        obs_required = [
            ws.workspace_dir / ".obsidian" / "app.json",
            ws.workspace_dir / ".obsidian" / "graph.json",
            ws.dashboard_path,
        ]
        if any(not p.exists() for p in obs_required):
            _scaffold_obsidian_vault(ws.workspace_dir, ws.profile)
            actions.append("Restored missing Obsidian vault files")

    # Two-way Rules.md <-> SQLite reconciliation
    rules_added_to_db = 0
    rules_deactivated_in_db = 0
    if not skip_rules_sync:
        if rules_was_missing:
            ws.sync_rules_files()
            actions.append("Restored missing Rules.md from active SQLite rules")
        else:
            rules_added_to_db, rules_deactivated_in_db = _reconcile_rules_md_to_db(ws)
            if rules_added_to_db or rules_deactivated_in_db:
                actions.append(
                    f"Synced Rules.md -> SQLite (added={rules_added_to_db}, deactivated={rules_deactivated_in_db})"
                )
            if _rules_view_needs_regeneration(ws):
                ws.sync_rules_files()
            else:
                _record_reconciled_snapshot(ws)

    fts_rebuilt = ws.sqlite_store.rebuild_fts(ws.dialogue_id)
    try:
        ws.sqlite_store.set_meta({f"md_reconcile_sig:{ws.dialogue_id}": _markdown_state_signature(ws) or ""})
    except Exception:
        pass

    return {
        "project": ws.dialogue_id,
        "rebuilt_from_cards": rebuilt_from_cards,
        "cards_added_from_md": cards_added_from_md,
        "cards_updated_from_md": cards_updated_from_md,
        "rules_added_to_db": rules_added_to_db,
        "rules_deactivated_in_db": rules_deactivated_in_db,
        "fts_rows_rebuilt": fts_rebuilt,
        "actions": actions,
    }


def run_doctor(
    ws: ExoMindWorkspace,
    base_dir: Path | str | None = None,
    *,
    fix: bool = False,
) -> dict[str, Any]:
    """Audit workspace files, SQLite integrity, Rules parity, schema version, live probes, locks/conflicts, and hygiene."""
    root_dir = Path(base_dir) if base_dir is not None else ws.project_root
    fix_report: dict[str, Any] | None = None

    if fix:
        pre_locks = _scan_locks_and_corruption(ws, root_dir)
        rules_rel = (
            str(ws.rules_path.relative_to(root_dir))
            if ws.rules_path.is_relative_to(root_dir)
            else str(ws.rules_path)
        )
        rules_has_conflict = any(c["file"] == rules_rel for c in pre_locks["conflict_markers"]) or any(
            c["file"] == rules_rel for c in pre_locks["corrupt_files"]
        )

        fix_report = sync_workspace(ws, skip_rules_sync=rules_has_conflict)
        if rules_has_conflict:
            fix_report["actions"].append(
                f"Skipped Rules.md auto-sync because {rules_rel} contains conflict markers or encoding errors."
            )

        # Remove stale .migration.lock ONLY if dead PID or age > 1h
        linfo = pre_locks["migration_lock"]
        if linfo["present"] and linfo["stale"]:
            lpath = migration_lock_path(root_dir)
            if lpath.exists():
                lpath.unlink()
                fix_report["actions"].append("Removed stale .exomind/.migration.lock")

        # Initialize missing version.json on healthy workspace
        if not version_file_path(root_dir).exists():
            hooks_now = detect_installed_hooks(root_dir)
            init_version_state(
                root_dir,
                installed_agents=[k for k, v in hooks_now.items() if v],
                mcp_targets=detect_installed_mcp_targets(root_dir),
            )
            fix_report["actions"].append("Initialized missing .exomind/version.json")

        # Re-wire stale hook/MCP executables if any probe failed and no corrupt JSON configs exist
        corrupt_paths = {c["file"] for c in pre_locks["corrupt_files"]}
        pre_probes = _probe_executability(root_dir)
        failed_probes = [p for p in pre_probes if not p["ok"]]
        if failed_probes:
            try:
                vstate = read_version_state(root_dir)
                from_pkg = str(vstate.get("package_version", __version__))
                from_schema = int(vstate.get("schema_version", CURRENT_SCHEMA_VERSION))
            except Exception:
                from_pkg = __version__
                from_schema = CURRENT_SCHEMA_VERSION

            snap = create_backup_snapshot(
                root_dir,
                from_package_version=from_pkg,
                from_schema_version=from_schema,
                to_package_version=__version__,
                to_schema_version=CURRENT_SCHEMA_VERSION,
            )
            fix_report["actions"].append(f"Created pre-fix backup snapshot {snap['backup_id']}")

            installed_hooks = detect_installed_hooks(root_dir)
            rewired_agents: list[str] = []
            for ag, present in installed_hooks.items():
                if not present:
                    continue
                if ag == "claude" and ".claude/settings.json" in corrupt_paths:
                    continue
                if ag == "codex" and ".codex/hooks.json" in corrupt_paths:
                    continue
                if ag == "antigravity" and ".agents/hooks.json" in corrupt_paths:
                    continue
                install_agent_hooks(root_dir, agent=ag, mcp=False)  # type: ignore[arg-type]
                rewired_agents.append(ag)
            if rewired_agents:
                fix_report["actions"].append(f"Re-wired hooks for: {', '.join(rewired_agents)}")

            mcp_targets = detect_installed_mcp_targets(root_dir)
            if mcp_targets:
                mcp_flags: list[str] = []
                if ".mcp.json" in mcp_targets and ".mcp.json" not in corrupt_paths:
                    mcp_flags.append("claude")
                if ".cursor/mcp.json" in mcp_targets and ".cursor/mcp.json" not in corrupt_paths:
                    mcp_flags.append("cursor")
                if ".codex/config.toml" in mcp_targets:
                    mcp_flags.append("codex")
                if mcp_flags:
                    install_mcp_config(root_dir, targets=mcp_flags)
                    fix_report["actions"].append(f"Re-wired MCP configs: {', '.join(mcp_targets)}")

    errors: list[str] = []
    warnings: list[str] = []
    recommendations: list[str] = []
    if fix_report is not None and (auto_exp := fix_report.get("auto_export")) and auto_exp.get("error"):
        warnings.append(f"Auto-export failed: {auto_exp['error']}")

    # 1. Companion files & directories
    required_files = [
        ws.profile_path,
        ws.core_path,
        ws.rules_path,
        ws.goals_path,
        ws.last_session_path,
        ws.threads_path,
        ws.journal_path,
        ws.knowledge_index_path,
        ws.sqlite_path,
    ]
    missing_files = [str(p.relative_to(ws.workspace_dir)) for p in required_files if not p.exists()]
    if missing_files:
        errors.append(f"Missing workspace files: {', '.join(missing_files)}")
        recommendations.append("Run `exomind doctor --fix` to restore missing workspace files.")

    # 2. SQLite integrity (checked safely BEFORE touching ws.sqlite_store WAL pragma!)
    sqlite_ok, sqlite_msg = _check_sqlite_integrity(ws.sqlite_path)
    if not sqlite_ok:
        errors.append(f"SQLite integrity check failed: {sqlite_msg}")
        recommendations.append("Run `exomind doctor --fix` to back up corrupt SQLite and rebuild from Markdown cards.")

    # 3. Rules.md <-> SQLite M_rule parity (only query SQLite if integrity passed)
    md_rules = _parse_rules_md_lines(ws.rules_path)
    total_cards = 0
    db_rule_texts: list[str] = []
    rules_parity_ok = False
    if sqlite_ok:
        try:
            all_cards = ws.sqlite_store.get_causal_cards(ws.dialogue_id, 1e12, 10**9)
            active_cards = [c for c in all_cards if _is_card_active(c)]
            total_cards = len(active_cards)
            db_rule_texts = [
                normalize_rule_text(_card_raw_rule_text(c))
                for c in active_cards
                if c.tier == MemoryTier.RULE
            ]
            md_set = set(md_rules)
            db_set = set(db_rule_texts)
            missing_in_db = sorted(md_set - db_set)
            missing_in_md = sorted(db_set - md_set)
            rules_parity_ok = (
                not missing_in_db
                and not missing_in_md
                and len(md_rules) == len(db_rule_texts)
            )
            if not rules_parity_ok:
                detail_parts = [
                    f"in_md_only={len(missing_in_db)}",
                    f"in_db_only={len(missing_in_md)}",
                ]
                if len(db_rule_texts) != len(md_rules):
                    detail_parts.append(f"md_count={len(md_rules)}")
                    detail_parts.append(f"db_count={len(db_rule_texts)}")
                    dup_db_count = len(db_rule_texts) - len(db_set)
                    dup_md_count = len(md_rules) - len(md_set)
                    if dup_db_count > 0:
                        detail_parts.append(f"duplicate_db_rules={dup_db_count}")
                    if dup_md_count > 0:
                        detail_parts.append(f"duplicate_md_rules={dup_md_count}")
                errors.append(f"Rules.md <-> SQLite parity drift ({', '.join(detail_parts)})")
                recommendations.append("Run `exomind sync` (or `exomind doctor --fix`) to reconcile Rules.md and SQLite.")
        except Exception as exc:
            sqlite_ok = False
            sqlite_msg = f"error: {exc}"
            errors.append(f"SQLite read failed: {exc}")
            recommendations.append("Run `exomind doctor --fix` to rebuild memory.sqlite.")
    else:
        rules_parity_ok = False

    # 4. Installed agent hooks
    hooks_status = detect_installed_hooks(root_dir)
    if not any(hooks_status.values()):
        recommendations.append("No agent hooks installed yet; run `exomind hooks install --auto --mcp` for auto-memory.")

    # 5. Obsidian vault check (if enabled)
    obsidian_check: dict[str, Any] = {"enabled": bool(ws.profile.obsidian), "ok": True, "missing": []}
    if ws.profile.obsidian:
        obs_required = [
            ws.workspace_dir / ".obsidian" / "app.json",
            ws.workspace_dir / ".obsidian" / "graph.json",
            ws.dashboard_path,
        ]
        obs_missing = [str(p.relative_to(ws.workspace_dir)) for p in obs_required if not p.exists()]
        obsidian_check["missing"] = obs_missing
        obsidian_check["ok"] = len(obs_missing) == 0
        if obs_missing:
            errors.append(f"Obsidian mode enabled but missing: {', '.join(obs_missing)}")
            recommendations.append("Run `exomind doctor --fix` to regenerate Obsidian vault files.")

    # 6. Package vs Workspace Schema Version
    try:
        vstate = read_version_state(root_dir)
        ws_pkg_ver = str(vstate.get("package_version", "0.3.x"))
        ws_schema_ver = int(vstate.get("schema_version", 1))
        mig_in_progress = bool(vstate.get("migration_in_progress", False))
    except Exception:
        ws_pkg_ver = "corrupt"
        ws_schema_ver = 0
        mig_in_progress = False

    version_check: dict[str, Any] = {
        "package_version": __version__,
        "workspace_package_version": ws_pkg_ver,
        "current_schema_version": CURRENT_SCHEMA_VERSION,
        "workspace_schema_version": ws_schema_ver,
        "up_to_date": ws_schema_ver >= CURRENT_SCHEMA_VERSION and not mig_in_progress,
        "migration_in_progress": mig_in_progress,
    }
    if mig_in_progress:
        errors.append("Interrupted workspace migration detected (migration_in_progress=true).")
        recommendations.append("Run `exomind rollback` to recover interrupted migration.")
    elif ws_schema_ver < CURRENT_SCHEMA_VERSION:
        warnings.append(
            f"Workspace schema v{ws_schema_ver} ({ws_pkg_ver}) is behind current schema v{CURRENT_SCHEMA_VERSION} ({__version__})."
        )
        recommendations.append("Run `exomind update` to migrate workspace schema safely.")

    # 7. Real Dry-Run Hook & MCP Executability Probes
    executability_probes = _probe_executability(root_dir)
    for probe in executability_probes:
        if not probe["ok"]:
            errors.append(f"Executability probe failed for {probe['target']}: {probe['error']}")
            recommendations.append("Run `exomind doctor --fix` or `exomind hooks install --auto --mcp` to re-wire paths.")

    # 8. Lock & Corrupt File / Git Conflict Marker Scan
    locks_and_corruption = _scan_locks_and_corruption(ws, root_dir)
    mlock = locks_and_corruption["migration_lock"]
    if mlock["present"]:
        if mlock["stale"]:
            errors.append(f"Stale .exomind/.migration.lock detected (pid={mlock['pid']}).")
            recommendations.append("Run `exomind doctor --fix` to remove stale .migration.lock.")
        else:
            errors.append(f"Active .exomind/.migration.lock held by PID {mlock['pid']}.")
            recommendations.append("Wait for the active migration to complete.")
    for cf in locks_and_corruption["corrupt_files"]:
        loc = f":{cf['line']}" if cf.get("line") else ""
        errors.append(f"Corrupt file {cf['file']}{loc}: {cf['error']}")
        recommendations.append(f"Manually repair syntax/encoding in {cf['file']} (doctor --fix will not overwrite it).")
    for cm in locks_and_corruption["conflict_markers"]:
        errors.append(f"Unresolved Git conflict marker ({cm['marker']}) in {cm['file']}:{cm['line']}")
        recommendations.append(f"Resolve Git merge conflict markers in {cm['file']} manually.")

    # 9. Companion Hygiene & Rules Opening-Budget Check
    hygiene_stats = measure_continuity_hygiene(ws)
    ls_cards_cnt = hygiene_stats["last_session_cards"]
    ls_chars = hygiene_stats["last_session_chars"]
    compact_recommended = hygiene_stats["compact_recommended"]
    if compact_recommended:
        warnings.append(f"Last-Session.md has {ls_cards_cnt} cards ({ls_chars} chars); compaction recommended.")
        recommendations.append("Run `exomind compact --keep 5` to safely archive older session cards.")
    if "Threads.md" in hygiene_stats.get("over_limit", []):
        warnings.append(
            f"Threads.md has {hygiene_stats['open_threads_count']} open threads "
            f"({hygiene_stats['threads_chars']} chars in Open Threads)."
        )
        recommendations.append(
            "Run `exomind thread close --stale-days 14 --dry-run` (then without --dry-run) to close stale "
            "threads, then `exomind compact` to archive Closed Threads."
        )

    tok = TiktokenCounter("cl100k_base")
    rules_tokens = 0
    if ws.rules_path.exists():
        active_rules_body = _strip_md_for_prompt(
            ws.rules_path.read_text(encoding="utf-8", errors="replace"),
            strip_superseded=True,
        )
        rules_tokens = tok.count_tokens(active_rules_body)
    rule_lane = resolve_rule_lane_tokens(ws.profile)
    rule_lint: list[dict[str, Any]] = []
    expired_cards: list[dict[str, Any]] = []
    lane_full = lane_total = 0
    rules_chars = 0
    by_harness: dict[str, int] = {}
    if sqlite_ok:
        from exomind.hooks import collect_live_rules, render_rule_lane

        try:
            live_rules, _scoped = collect_live_rules(ws)
            live_texts = [_card_raw_rule_text(c) for c in live_rules]
            lane = render_rule_lane(
                tok, live_texts, char_budget=HOOK_CONTEXT_CHAR_CEILING - 400, token_lane=rule_lane
            )
            lane_full, lane_total, rules_chars = int(lane["full"]), int(lane["total"]), len(lane["block"])
            for harness, ceiling in HARNESS_CONTEXT_CHAR_CEILINGS.items():
                if harness == "default":
                    continue
                h_lane = render_rule_lane(tok, live_texts, char_budget=ceiling - 400, token_lane=rule_lane)
                by_harness[harness] = int(h_lane["full"])
            rule_lint = ws.lint_rules()
            expired_cards = [
                {"card_id": c.card_id, "tier": c.tier.value, "expires_at": c.metadata.get("expires_at"), "text": c.text}
                for c in ws.list_cards()
                if is_card_expired(c)
            ]
        except Exception:
            pass
    clipped_harnesses = {h: n for h, n in by_harness.items() if n < lane_total}
    rules_clipped = lane_total > lane_full or bool(clipped_harnesses)
    if rules_clipped:
        per_h = ", ".join(f"{h} {n}/{lane_total}" for h, n in sorted(by_harness.items()))
        warnings.append(
            f"Rule lane ({describe_rule_lane(rule_lane)}) shows {lane_full}/{lane_total} rules in full at session "
            f"start ({HOOK_CONTEXT_CHAR_CEILING:,}-char hook ceiling; per harness: {per_h}); the rest collapse "
            "into a compact index. Demote status-like rules (`exomind rules lint`)."
        )
    if rule_lint:
        recommendations.append(
            f"{len(rule_lint)} rule(s) look like project status/knowledge rather than behavioural rules "
            "(see `exomind rules lint`):"
        )
        for item in rule_lint[:10]:
            recommendations.append(
                f"  {item['card_id']} ({item['tokens']} tok; {', '.join(item['reasons'])}) -> `{item['command']}`"
            )
    if expired_cards:
        warnings.append(
            f"{len(expired_cards)} memory card(s) are past their expiry and hidden from recall; "
            "archive them with `exomind compact --expired`."
        )

    # 9b. v0.7.0-only profile keys: ExoMind <= 0.6.5 raises TypeError on unknown profile.yaml keys
    try:
        from exomind.onboarding import _OPTIONAL_PROFILE_KEYS

        raw_profile = yaml.safe_load(ws.profile_path.read_text(encoding="utf-8")) if ws.profile_path.exists() else {}
        new_keys = sorted(k for k in (raw_profile or {}) if k in _OPTIONAL_PROFILE_KEYS)
    except Exception:
        new_keys = []
    if new_keys:
        warnings.append(
            f"profile.yaml sets {', '.join(new_keys)}, which ExoMind <= 0.6.5 cannot load; "
            "upgrade every machine syncing this vault to >= 0.7.0 (`exomind update --yes`)."
        )

    # 10. Optional Jev CLI Integration Check (non-fatal warning on fallback)
    jev_check = probe_jev_status(ws.profile, project_root=ws.project_root)
    if jev_check["state"] == "enabled (fallback)":
        warnings.append(
            f"Jev integration enabled but in fallback mode ({jev_check.get('reason') or 'unavailable'}); "
            "recall will fail-open to local MCDM."
        )
        recommendations.append(
            "Run `jev doctor` to verify Jev CLI/key, or disable Jev via `EXOMIND_JEV_ENABLED=0` / profile.yaml."
        )

    # 11. Optional Global Bridge Health Check (read-only; 0 warnings when healthy or absent)
    try:
        from exomind.bridge import inspect_global_bridge

        global_bridge_check = inspect_global_bridge(vault=root_dir)
    except Exception as exc:
        global_bridge_check = {"status": "absent", "any_installed": False, "harnesses": {}, "issues": [str(exc)]}
    if global_bridge_check.get("status") == "issues":
        for iss in global_bridge_check.get("issues", []):
            warnings.append(f"Global bridge issue: {iss}")
        recommendations.append("Run `exomind bridge status` or reinstall with `exomind bridge install`.")

    # 11b. Last background (Windows detached) update result from .exomind/update.log (v0.7.4)
    try:
        from exomind.updater import read_last_update_log

        last_update = read_last_update_log(root_dir)
    except Exception:
        last_update = None
    if last_update and last_update.get("status") == "failed":
        try:
            from exomind import __version__ as _pkg_v
            from exomind.updater import compare_versions as _cmpv

            if last_update.get("expected") and _cmpv(_pkg_v, str(last_update["expected"])) >= 0:
                last_update = {**last_update, "superseded": True}
        except Exception:
            pass
    if last_update and last_update.get("status") == "failed" and not last_update.get("superseded"):
        warnings.append(
            f"Last background update failed at {last_update.get('at')}: {str(last_update.get('error') or '')[:300]} "
            f"(installed version: {last_update.get('version')})."
        )
        recommendations.append("Close running agents (MCP servers / hooks), then run `exomind update --yes` again.")

    # 12. Hook output schema probe: run every lifecycle event in a throwaway workspace per harness and
    #     validate the stdout envelope against the agent's hook schema (catches E1-style PreCompact errors)
    hook_schema_check = probe_hook_output_schema()
    for viol in hook_schema_check.get("violations", []):
        errors.append(f"Hook output schema: {viol}")

    if errors:
        status = "fail"
    elif warnings:
        status = "warnings"
    else:
        status = "healthy"

    report: dict[str, Any] = {
        "status": status,
        "project": ws.dialogue_id,
        "workspace_dir": str(ws.workspace_dir),
        "checks": {
            "files_ok": len(missing_files) == 0,
            "missing_files": missing_files,
            "sqlite_ok": sqlite_ok,
            "sqlite_integrity": sqlite_msg,
            "total_cards": total_cards,
            "rules_parity_ok": rules_parity_ok,
            "rules_md_count": len(md_rules),
            "rules_db_count": len(db_rule_texts),
            "hooks": hooks_status,
            "global_bridge": global_bridge_check,
            "obsidian": obsidian_check,
            "jev": jev_check,
            "version": version_check,
            "executability": executability_probes,
            "hook_output_schema": hook_schema_check,
            "last_update": last_update,
            "locks_and_corruption": locks_and_corruption,
            "hygiene": {
                "last_session_cards": ls_cards_cnt,
                "last_session_chars": ls_chars,
                "threads_chars": hygiene_stats["threads_chars"],
                "open_threads_count": hygiene_stats["open_threads_count"],
                "rules_tokens": rules_tokens,
                "rules_budget_cap": rule_lane,
                "rules_char_ceiling": HOOK_CONTEXT_CHAR_CEILING,
                "rules_chars": rules_chars,
                "rules_shown_in_full": lane_full,
                "rules_shown_in_full_by_harness": by_harness,
                "rules_total": lane_total,
                "rules_clipped": rules_clipped,
                "rule_lint": rule_lint,
                "expired_cards": expired_cards,
                "compact_recommended": compact_recommended,
            },
        },
        "errors": errors,
        "warnings": warnings,
        "recommendations": list(dict.fromkeys(recommendations)),
    }
    if fix_report is not None:
        report["fix"] = fix_report
    return report
