"""Read-only truth audit (`exomind audit`) verifying memory claims against workspace and repo reality."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import subprocess
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from exomind.contracts import MemoryTier
from exomind.storage.markdown_cards import card_from_dict
from exomind.continuity import _parse_existing_card_fields, _split_session_cards, parse_threads
from exomind.hooks import inspect_configured_hook_and_mcp_commands
from exomind.onboarding import ExoMindWorkspace, _card_raw_rule_text, _is_card_active
from exomind.updater import CURRENT_SCHEMA_VERSION, read_version_state, version_file_path

Severity = Literal["error", "warning", "info"]

_URL_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_BACKTICK_RE = re.compile(r"`([^`\r\n]+)`")


@dataclass
class AuditFinding:
    code: str
    severity: Severity
    source: str
    location: str
    message: str
    target: str = ""
    recommendation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_path_like_ref(ref: str) -> bool:
    s = ref.strip()
    if not s or _URL_RE.match(s) or s.startswith("mailto:"):
        return False
    # Ignore obvious synthetic labels / command snippets with spaces
    if " " in s and not ("/" in s or "\\" in s):
        return False
    return ("/" in s) or ("\\" in s) or ("." in s)


_POSIX_HOME_RE = re.compile(r"^/(?:home|Users)/[^/]+/(.+)$")
_WIN_HOME_RE = re.compile(r"^[A-Za-z]:[\\/]+Users[\\/]+[^\\/]+[\\/]+(.+)$", re.IGNORECASE)
_WIN_ABS_RE = re.compile(r"^[A-Za-z]:[\\/]")


def _home_remap(ref: str) -> Path | None:
    """Map another machine's home-dir path (/home/u/..., C:\\Users\\u\\...) onto this machine's home."""
    m = _POSIX_HOME_RE.match(ref) or _WIN_HOME_RE.match(ref)
    if not m:
        return None
    rest = [seg for seg in re.split(r"[\\/]+", m.group(1)) if seg]
    return Path.home().joinpath(*rest) if rest else None


def _ref_status(ref: str, project_root: Path, workspace_dir: Path) -> Literal["ok", "missing", "foreign"]:
    """Resolve a file reference. ``foreign`` = absolute path of another OS/machine that cannot be checked here.

    A vault synced between a Linux VPS and a Windows PC carries ``/home/<user>/...`` refs on Windows and
    ``C:\\Users\\<user>\\...`` refs on Linux. Those used to be joined onto the vault root and reported as
    missing on every doctor run; now they are remapped onto this machine's home, and skipped when they still
    cannot be verified.
    """
    s = ref.strip()
    import os as _os

    native_win = _os.name == "nt"
    foreign_abs = (native_win and s.startswith("/")) or (not native_win and bool(_WIN_ABS_RE.match(s)))
    if foreign_abs:
        mapped = _home_remap(s)
        return "ok" if mapped is not None and mapped.exists() else "foreign"
    p = Path(s)
    if p.is_absolute():
        if p.exists():
            return "ok"
        mapped = _home_remap(s)
        return "ok" if mapped is not None and mapped.exists() else "missing"
    if (project_root / s).exists() or (workspace_dir / s).exists():
        return "ok"
    return "missing"


def _ref_exists(ref: str, project_root: Path, workspace_dir: Path) -> bool:
    return _ref_status(ref, project_root, workspace_dir) != "missing"


def _parse_rules_md_readonly(rules_path: Path) -> list[str]:
    from exomind.memory_policy import parse_rules_md_bullets

    if not rules_path.exists():
        return []
    return parse_rules_md_bullets(rules_path.read_text(encoding="utf-8", errors="replace"))


def _read_active_db_rules_readonly(sqlite_path: Path, dialogue_id: str) -> tuple[list[str] | None, str | None]:
    """Query active RULE cards using SQLite read-only URI (`?mode=ro`) — zero disk mutations."""
    if not sqlite_path.exists():
        return None, "memory.sqlite does not exist"
    has_wal = Path(str(sqlite_path) + "-wal").exists()
    uri = f"{sqlite_path.resolve().as_uri()}?mode=ro" + ("" if has_wal else "&immutable=1")
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT card_json FROM cards WHERE dialogue_id = ? AND tier = ?",
                (dialogue_id, MemoryTier.RULE.value),
            ).fetchall()
        texts: list[str] = []
        for row in rows:
            card = card_from_dict(json.loads(row["card_json"]))
            if _is_card_active(card):
                from exomind.memory_policy import normalize_rule_text

                raw = normalize_rule_text(_card_raw_rule_text(card))
                if raw:
                    texts.append(raw)
        return texts, None
    except Exception as exc:
        return None, str(exc)


def _read_expired_cards_readonly(sqlite_path: Path, dialogue_id: str) -> list[dict[str, Any]]:
    """List active cards past ``metadata.expires_at`` via read-only SQLite (`?mode=ro`)."""
    from exomind.memory_policy import is_card_expired

    if not sqlite_path.exists():
        return []
    has_wal = Path(str(sqlite_path) + "-wal").exists()
    uri = f"{sqlite_path.resolve().as_uri()}?mode=ro" + ("" if has_wal else "&immutable=1")
    out: list[dict[str, Any]] = []
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT card_json FROM cards WHERE dialogue_id = ? AND card_json LIKE '%expires_at%'",
                (dialogue_id,),
            ).fetchall()
        for row in rows:
            card = card_from_dict(json.loads(row["card_json"]))
            if _is_card_active(card) and is_card_expired(card):
                out.append(
                    {"card_id": card.card_id, "tier": card.tier.value, "expires_at": card.metadata.get("expires_at")}
                )
    except Exception:
        return []
    return out


def _extract_receipt_files(receipt_path: Path) -> list[str]:
    text = receipt_path.read_text(encoding="utf-8", errors="replace")
    files: list[str] = []

    # 1. JSON frontmatter block between --- and ---
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            try:
                meta = json.loads(parts[1].strip())
                if isinstance(meta, dict) and isinstance(meta.get("files"), list):
                    for item in meta["files"]:
                        if isinstance(item, str) and item.strip():
                            files.append(item.strip())
            except Exception:
                pass

    # 2. Markdown `## Source Files` bullets
    if "## Source Files" in text:
        sec = text.split("## Source Files", 1)[1]
        for line in sec.splitlines():
            s = line.strip()
            if s.startswith("## "):
                break
            if s.startswith("- "):
                val = s[2:].strip().strip("`").strip()
                if val and val not in files:
                    files.append(val)

    return files


def _executable_exists(exe: str) -> bool:
    s = exe.strip()
    if not s:
        return False
    if "/" in s or "\\" in s or (len(s) >= 2 and s[1] == ":"):
        return Path(s).exists()
    return shutil.which(s) is not None


def _run_git_status_porcelain(project_root: Path) -> tuple[bool, dict[str, str]]:
    """Run read-only `git status --porcelain` (2s timeout). Returns (git_available, {norm_path: xy_status})."""
    if not (project_root / ".git").exists():
        return False, {}
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except Exception:
        return False, {}
    if proc.returncode != 0:
        return False, {}

    status_map: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if len(line) < 4:
            continue
        xy = line[:2]
        raw_path = line[3:].strip()
        if " -> " in raw_path:
            raw_path = raw_path.split(" -> ", 1)[1].strip()
        raw_path = raw_path.strip('"').replace("\\", "/")
        if raw_path:
            status_map[raw_path] = xy
    return True, status_map


_HEADING_TS_RE = re.compile(r"^##\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s+·")
_WORD_RE = re.compile(r"[0-9a-zçğıöşü]{4,}")
_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4,12}")


def _summary_tokens(block: str) -> set[str]:
    for ln in block.splitlines():
        s = ln.strip()
        if s.startswith("- **Summary:**"):
            return set(_WORD_RE.findall(s[len("- **Summary:**") :].casefold()))
    return set()


def _duplicate_session_handoffs(cards: list[tuple[str, str]]) -> list[AuditFinding]:
    """Flag adjacent Last-Session cards that look like the same session recorded twice."""
    out: list[AuditFinding] = []
    parsed: list[tuple[str, datetime | None, set[str], str]] = []
    for sid, block in cards[:20]:
        first = block.splitlines()[0].strip() if block.splitlines() else ""
        m = _HEADING_TS_RE.match(first)
        ts = None
        if m:
            try:
                ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M")
            except ValueError:
                ts = None
        parsed.append((sid, ts, _summary_tokens(block), first))
    for i in range(len(parsed) - 1):
        sid_a, ts_a, tok_a, head_a = parsed[i]
        sid_b, ts_b, tok_b, head_b = parsed[i + 1]
        same_sid = sid_a == sid_b
        close = ts_a is not None and ts_b is not None and abs((ts_a - ts_b).total_seconds()) <= 45 * 60
        union = tok_a | tok_b
        overlap = (len(tok_a & tok_b) / len(union)) if union else 0.0
        # S3: two distinct harness session UUIDs are two real sessions, however close in time
        both_harness = bool(_UUID_RE.match(sid_a) and _UUID_RE.match(sid_b))
        if same_sid or (close and overlap >= 0.3 and not both_harness):
            out.append(
                AuditFinding(
                    code="duplicate_session_handoff",
                    severity="warning",
                    source="Last-Session.md",
                    location=head_a,
                    message=(
                        f"Handoff cards '{sid_a}' and '{sid_b}' look like one session recorded twice "
                        f"(same session id, or written {int(abs((ts_a - ts_b).total_seconds()) // 60) if close else '?'} "
                        f"min apart with {overlap:.0%} summary overlap)."
                    ),
                    target=sid_b,
                    recommendation=(
                        "Keep the more concrete card (edit Last-Session.md), then `exomind sync`. Pass "
                        "`--session-id` (or rely on EXOMIND_SESSION_ID) when closing out from the CLI."
                    ),
                )
            )
    return out


def run_audit(
    ws: ExoMindWorkspace,
    *,
    stale_days: int = 14,
    no_git: bool = False,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Perform a strictly read-only truth audit across memory Markdown, SQLite (?mode=ro), hooks, and git."""
    if stale_days < 0:
        raise ValueError(f"stale_days must be >= 0, got {stale_days}")

    dt = now_dt if now_dt is not None else datetime.now(timezone.utc)
    project_root = ws.project_root
    findings: list[AuditFinding] = []

    recent_refs: dict[str, str] = {}  # norm_path -> source label
    ls_cards_count = 0
    receipts_count = 0
    open_threads_count = 0

    # 1. Missing File Refs in Last-Session.md
    if ws.last_session_path.exists():
        ls_text = ws.last_session_path.read_text(encoding="utf-8", errors="replace")
        _, cards = _split_session_cards(ls_text)
        ls_cards_count = len(cards)
        for idx, (_sid, block) in enumerate(cards):
            heading = block.splitlines()[0].strip() if block.splitlines() else "Last-Session.md"
            _, _, _, refs = _parse_existing_card_fields(block)
            for ref in refs:
                if not _is_path_like_ref(ref):
                    continue
                norm = ref.replace("\\", "/")
                if idx < 5 and norm not in recent_refs:
                    recent_refs[norm] = f"Last-Session.md ({heading})"
                if not _ref_exists(ref, project_root, ws.workspace_dir):
                    findings.append(
                        AuditFinding(
                            code="missing_file_ref",
                            severity="warning",
                            source="Last-Session.md",
                            location=heading,
                            message=f"Referenced file does not exist: {ref}",
                            target=ref,
                            recommendation="Update or archive stale reference in Last-Session.md.",
                        )
                    )

        # 1a. N1: two handoff cards written for ONE session (CLI slug id + harness id, within 45 minutes)
        findings.extend(_duplicate_session_handoffs(cards))

    # 1b. Missing File Refs in most recent 50 receipts
    if ws.receipts_dir.is_dir():
        receipt_paths = sorted(ws.receipts_dir.glob("*.md"), key=lambda p: p.name, reverse=True)[:50]
        receipts_count = len(receipt_paths)
        for rpath in receipt_paths:
            rfiles = _extract_receipt_files(rpath)
            missing = [
                ref
                for ref in rfiles
                if _is_path_like_ref(ref) and not _ref_exists(ref, project_root, ws.workspace_dir)
            ]
            if missing:
                # One finding per receipt: a moved repo used to print one doctor line per file (30+ lines).
                shown = ", ".join(missing[:3]) + (f" (+{len(missing) - 3} more)" if len(missing) > 3 else "")
                findings.append(
                    AuditFinding(
                        code="missing_file_ref",
                        severity="warning",
                        source=f"receipts/{rpath.name}",
                        location=rpath.name,
                        message=(
                            f"Referenced file does not exist: {missing[0]}"
                            if len(missing) == 1
                            else f"{len(missing)} referenced files do not exist: {shown}"
                        ),
                        target=missing[0],
                        recommendation=f"Verify moved or deleted files referenced in receipts/{rpath.name}.",
                    )
                )

    # 2. Stale / Undated Open Threads
    if ws.threads_path.exists():
        threads_text = ws.threads_path.read_text(encoding="utf-8", errors="replace")
        threads = parse_threads(threads_text, now_dt=dt)
        open_threads = [t for t in threads if t.section == "open"]
        open_threads_count = len(open_threads)
        for t in open_threads:
            # Collect any backticked file refs from open thread state/next for git check
            for m in _BACKTICK_RE.findall(f"{t.state} {t.next_step}"):
                if _is_path_like_ref(m):
                    norm = m.replace("\\", "/")
                    if norm not in recent_refs:
                        recent_refs[norm] = f"Threads.md ({t.title})"
            if t.updated is None or t.age_days is None:
                findings.append(
                    AuditFinding(
                        code="undated_thread",
                        severity="warning",
                        source="Threads.md",
                        location=f"### {t.title}",
                        message=f'Open thread "{t.title}" has no valid updated=YYYY-MM-DD date.',
                        target=t.title,
                        recommendation=f'Update thread or close with `exomind thread close "{t.title}"`.',
                    )
                )
            elif t.age_days > stale_days:
                findings.append(
                    AuditFinding(
                        code="stale_thread",
                        severity="warning",
                        source="Threads.md",
                        location=f"### {t.title}",
                        message=(
                            f'Open thread "{t.title}" not updated for {t.age_days} days '
                            f"(last: {t.updated}, threshold: {stale_days}d)"
                        ),
                        target=t.title,
                        recommendation=f'Close with `exomind thread close "{t.title}"` or refresh its state.',
                    )
                )

    # 3. Rules.md <-> SQLite Parity (strictly read-only ?mode=ro)
    md_rules = _parse_rules_md_readonly(ws.rules_path)
    db_rules, db_err = _read_active_db_rules_readonly(ws.sqlite_path, ws.dialogue_id)
    if db_err is not None or db_rules is None:
        findings.append(
            AuditFinding(
                code="sqlite_unreadable",
                severity="error",
                source="memory.sqlite",
                location=str(ws.sqlite_path.name),
                message=f"Could not read SQLite store in read-only mode: {db_err}",
                target=str(ws.sqlite_path),
                recommendation="Run `exomind doctor --fix` to repair or rebuild memory.sqlite.",
            )
        )
    else:
        md_set = set(md_rules)
        db_set = set(db_rules)
        in_md_only = sorted(md_set - db_set)
        in_db_only = sorted(db_set - md_set)
        if in_md_only or in_db_only:
            parts: list[str] = []
            if in_md_only:
                parts.append(f"{len(in_md_only)} rule(s) in Rules.md missing from SQLite")
            if in_db_only:
                parts.append(f"{len(in_db_only)} active rule(s) in SQLite missing from Rules.md")
            findings.append(
                AuditFinding(
                    code="rule_db_drift",
                    severity="error",
                    source="Rules.md",
                    location="Rules.md <-> memory.sqlite",
                    message="; ".join(parts),
                    target="Rules.md",
                    recommendation="Run `exomind sync` to reconcile Rules.md and SQLite.",
                )
            )

    # 4. Schema & Version Drift
    vpath = version_file_path(project_root)
    if not vpath.exists():
        findings.append(
            AuditFinding(
                code="schema_version_drift",
                severity="warning",
                source=".exomind/version.json",
                location=".exomind/version.json",
                message="Workspace missing .exomind/version.json (legacy v0.3.x schema v1).",
                target=".exomind/version.json",
                recommendation="Run `exomind update` to migrate workspace schema safely.",
            )
        )
    else:
        try:
            vstate = read_version_state(project_root)
            if vstate.get("migration_in_progress") is True:
                findings.append(
                    AuditFinding(
                        code="migration_incomplete",
                        severity="error",
                        source=".exomind/version.json",
                        location=".exomind/version.json",
                        message="Interrupted migration detected (migration_in_progress=true).",
                        target=".exomind/version.json",
                        recommendation="Run `exomind rollback` to recover the previous snapshot safely.",
                    )
                )
            elif int(vstate.get("schema_version", 1)) < CURRENT_SCHEMA_VERSION:
                findings.append(
                    AuditFinding(
                        code="schema_version_drift",
                        severity="warning",
                        source=".exomind/version.json",
                        location=".exomind/version.json",
                        message=(
                            f"Workspace schema v{vstate.get('schema_version')} is behind "
                            f"current schema v{CURRENT_SCHEMA_VERSION}."
                        ),
                        target=".exomind/version.json",
                        recommendation="Run `exomind update` to migrate workspace schema safely.",
                    )
                )
        except Exception as exc:
            findings.append(
                AuditFinding(
                    code="schema_version_drift",
                    severity="error",
                    source=".exomind/version.json",
                    location=".exomind/version.json",
                    message=f"Could not parse .exomind/version.json: {exc}",
                    target=".exomind/version.json",
                    recommendation="Run `exomind doctor --fix` or `exomind rollback`.",
                )
            )

    # 5. Stale Hook / MCP Paths
    for entry in inspect_configured_hook_and_mcp_commands(project_root):
        exe = str(entry.get("executable") or "")
        if not _executable_exists(exe):
            findings.append(
                AuditFinding(
                    code="stale_hook_command",
                    severity="error",
                    source=str(entry["file"]),
                    location=str(entry["target"]),
                    message=f"Configured executable does not exist: {exe}",
                    target=exe,
                    recommendation="Run `exomind doctor --fix` or `exomind hooks install --auto --mcp` to re-wire paths.",
                )
            )

    # 6. Optional Git Awareness
    git_available = False
    if not no_git:
        git_available, git_map = _run_git_status_porcelain(project_root)
        if git_available and git_map:
            for ref_path, ref_src in recent_refs.items():
                if ref_path in git_map:
                    xy = git_map[ref_path]
                    if "D" in xy:
                        findings.append(
                            AuditFinding(
                                code="git_deleted_ref",
                                severity="warning",
                                source=ref_src,
                                location=ref_path,
                                message=f"Recently referenced file is deleted in git working tree: {ref_path}",
                                target=ref_path,
                                recommendation="Update recent session/thread references or restore the file.",
                            )
                        )
                    else:
                        findings.append(
                            AuditFinding(
                                code="git_uncommitted_ref",
                                severity="info",
                                source=ref_src,
                                location=ref_path,
                                message=f"Recently referenced file has uncommitted git changes ({xy.strip()}): {ref_path}",
                                target=ref_path,
                                recommendation="Commit or review uncommitted changes.",
                            )
                        )

    for exp in _read_expired_cards_readonly(ws.sqlite_path, ws.dialogue_id):
        findings.append(
            AuditFinding(
                code="EXPIRED_MEMORY",
                severity="info",
                source="memory.sqlite",
                location=exp["card_id"],
                message=f"Card {exp['card_id']} ({exp['tier']}) expired at {exp['expires_at']} and is hidden from recall.",
                target=exp["card_id"],
                recommendation="Run `exomind compact --expired` to archive expired cards.",
            )
        )

    errors_cnt = sum(1 for f in findings if f.severity == "error")
    warnings_cnt = sum(1 for f in findings if f.severity == "warning")
    info_cnt = sum(1 for f in findings if f.severity == "info")
    status = "findings" if (errors_cnt > 0 or warnings_cnt > 0) else "clean"

    return {
        "status": status,
        "project": ws.dialogue_id,
        "workspace_dir": str(ws.workspace_dir),
        "read_only": True,
        "summary": {
            "total_findings": len(findings),
            "errors": errors_cnt,
            "warnings": warnings_cnt,
            "info": info_cnt,
        },
        "scanned": {
            "last_session_cards": ls_cards_count,
            "receipts": receipts_count,
            "open_threads": open_threads_count,
            "git_available": git_available,
        },
        "findings": [f.to_dict() for f in findings],
    }
