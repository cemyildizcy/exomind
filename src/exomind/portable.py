"""Portable context bundle export, secret redaction, auto-export hook, and idempotent mobile inbox ingestion."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from exomind.contracts import MemoryTier
from exomind.tokenization import TiktokenCounter
from exomind.continuity import _split_session_cards, upsert_thread
from exomind.hooks import _strip_md_for_prompt, _truncate_at_boundary
from exomind.locking import vault_locked
from exomind.memory_policy import is_only_private, resolve_rule_lane_tokens, strip_private
from exomind.onboarding import ExoMindWorkspace

_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # 1. Bearer tokens
    (re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9\-._~+/]{12,}=*"), r"\1[REDACTED]"),
    # 2. OpenAI / Anthropic / Stripe-style sk- keys
    (re.compile(r"(?<![A-Za-z0-9_\-])sk-(?=[A-Za-z0-9_\-]*[0-9])(?:proj-|ant-|live-|test-)?[A-Za-z0-9_\-]{16,}\b"), "[REDACTED]"),
    # 3. GitHub classic & fine-grained PAT tokens
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "[REDACTED]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED]"),
    # 4. Google API keys
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{30,}\b"), "[REDACTED]"),
    # 5. Slack tokens
    (re.compile(r"\b(?:xox[baprs]|xapp)-[0-9A-Za-z\-]{10,}\b"), "[REDACTED]"),
    (re.compile(r"(?<![\w-])eyJ[A-Za-z0-9_-]*\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+(?![\w-])"), "[REDACTED]"),
    # Other providers: Stripe, AWS, GitLab, npm, Hugging Face, PyPI
    (re.compile(r"\b(?:sk|rk|whsec)_(?:live_|test_)?[A-Za-z0-9]{16,}\b"), "[REDACTED]"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED]"),
    (re.compile(r"\bglpat-[A-Za-z0-9_\-]{20,}"), "[REDACTED]"),
    (re.compile(r"\b(?:npm|hf)_[A-Za-z0-9]{30,}\b"), "[REDACTED]"),
    (re.compile(r"\bpypi-[A-Za-z0-9_\-]{50,}"), "[REDACTED]"),
    # Password inside a connection URL (postgres://user:pass@host, redis://:pass@host), up to the last "@"
    (
        re.compile(r"""(?i)(\b[a-z][a-z0-9+.\-]{1,20}://[^\s:/@]{0,64}:)[^\s/,|)"'<>]{1,256}@"""),
        r"\1[REDACTED]@",
    ),
    # PEM private keys (complete, or cut off after the first key lines)
    (
        re.compile(
            r"-----BEGIN [A-Z ]{0,30}PRIVATE KEY(?: BLOCK)?-----"
            r"(?:(?:(?!-----BEGIN).)*?-----END [A-Z ]{0,30}PRIVATE KEY(?: BLOCK)?-----"
            r"|\s*[A-Za-z0-9+/=]{40,}[A-Za-z0-9+/=\s]*)",
            re.DOTALL,
        ),
        "[REDACTED]",
    ),
    # 6. Generic key/secret/token assignments, also behind a prefix (STRIPE_API_KEY=...)
    (
        re.compile(
            r'(?i)(?<![A-Za-z0-9])(api[_-]?key|secret[_-]?access[_-]?key|secret[_-]?key|client[_-]?secret|'
            r'access[_-]?token|auth[_-]?token|refresh[_-]?token|exomind_http_token|password)'
            r'["\']?\s*([:=])\s*["\']?([A-Za-z0-9_\-./+=]{12,})["\']?'
        ),
        r"\1\2[REDACTED]",
    ),
    # Passwords with punctuation or fewer characters; a digit or symbol keeps "password: required" readable
    (
        re.compile(
            r"""(?i)(?<![A-Za-z0-9])(password|passwd)["']?\s*([:=])\s*["']?"""
            r"""(?!\[REDACTED)(?=[^\s"']{0,128}[0-9!@#$%^&*])[^\s"']{6,128}["']?"""
        ),
        r"\1\2[REDACTED]",
    ),
)

# Prefixed names (GITHUB_TOKEN, openaiApiKey). Matching starts only where a name starts, so it stays linear.
_SECRET_ASSIGNMENT_RE = re.compile(
    r"""(?i)(?<![\w.-])(?P<label>(?P<name>[\w.-]*(?:token|secret|api[_-]?key|password|passwd|private[_-]?key|"""
    r"""access[_-]?key|service[_-]?role[_-]?key))(?:\\?["'])?[ \t]*[:=](?![:=])[ \t]*)"""
    r"""(?:(?P<quote>\\?["'])(?P<quoted>[^\r\n]*?)(?P=quote)|(?P<bare>[^\s"'\\,;<>]+))"""
)
_CODE_REFERENCE_RE = re.compile(r"[A-Za-z_]+(?:\.[A-Za-z_]+)+|[a-z]+(?:_[a-z]+)+")


def _looks_like_secret(name: str, value: str, quoted: bool) -> bool:
    if "[REDACTED]" in value:
        return False
    if quoted:
        return len(value) >= 8
    value = value.rstrip(".,:!?")
    # Calls, subscripts, variables and dotted names are code, not credentials.
    if any(ch in value for ch in "()[]{}$") or _CODE_REFERENCE_RE.fullmatch(value):
        return False
    if "_" in name and name == name.upper():
        return len(value) >= 6
    return len(value) >= 20 or (len(value) >= 12 and any(ch.isdigit() for ch in value))


_HR_RE = re.compile(r"^(?:[-*_]\s*){3,}$")
_HTML_COMMENT_RE = re.compile(r"^<!--.*?-->$")
_BULLET_PREFIX_RE = re.compile(r"^(?:[-*+]\s+(?:\[[ xX]\]\s+)?|\d+\.\s+)")
_RULE_PREFIX_RE = re.compile(r"^(?:RULE|KURAL)\s*:\s*", re.IGNORECASE)
_THREAD_PREFIX_RE = re.compile(r"^(?:THREAD|KONU)\s*:\s*", re.IGNORECASE)


def redact_secrets(text: str) -> tuple[str, int]:
    """Redact common API keys, Bearer tokens, and secret assignments.

    Returns ``(redacted_text, replacement_count)`` and never mutates existing ``[REDACTED]`` markers.
    """
    if not text:
        return text, 0
    total = 0
    out = text
    for pattern, repl in _REDACT_PATTERNS:
        out, count = pattern.subn(repl, out)
        total += count

    def redact_assignment(match: re.Match[str]) -> str:
        nonlocal total
        quote = match["quote"] or ""
        if not _looks_like_secret(match["name"], match["quoted"] if quote else match["bare"], bool(quote)):
            return match[0]
        total += 1
        return f"{match['label']}{quote}[REDACTED]{quote}"

    out = _SECRET_ASSIGNMENT_RE.sub(redact_assignment, out)
    return out, total


def _atomic_write_text(target: Path, content: str) -> None:
    """Write UTF-8 text atomically via a sibling temp file + ``os.replace``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, target)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def export_context_bundle(
    ws: ExoMindWorkspace,
    *,
    budget: int = 12000,
    fmt: Literal["md", "json"] = "md",
    redact: bool = True,
    query: str = "",
    out_path: Path | str | None = None,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Compile a token-budgeted, secret-redacted workspace context bundle in Markdown or JSON."""
    if budget < 0:
        raise ValueError(f"budget must be >= 0, got {budget}")
    if fmt not in ("md", "json"):
        raise ValueError(f"Unsupported format: {fmt!r}")

    ts_utc = now_dt if now_dt is not None else datetime.now(timezone.utc)
    ts_iso = ts_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    tok = TiktokenCounter("cl100k_base")
    used_tokens = 0
    redactions_count = 0
    sections_dict: dict[str, str] = {
        "rules": "",
        "core": "",
        "goals": "",
        "threads": "",
        "last_session": "",
        "memory_cards": "",
    }

    def _add_section(key: str, raw_body: str, share: float, floor_tokens: int) -> None:
        nonlocal used_tokens, redactions_count
        cleaned = raw_body.strip()
        if not cleaned or budget <= 0:
            return
        if redact:
            cleaned, n_red = redact_secrets(cleaned)
            redactions_count += n_red
        remaining = budget - used_tokens
        if remaining <= 0:
            return
        cap = min(remaining, max(floor_tokens, int(budget * share)))
        if cap <= 0:
            return
        snippet = _truncate_at_boundary(tok, cleaned, cap)
        if not snippet:
            return
        sections_dict[key] = snippet
        used_tokens += tok.count_tokens(snippet)

    # 1. Invariant Rules (Rules.md, active only)
    if ws.rules_path.exists():
        rules_body = _strip_md_for_prompt(
            ws.rules_path.read_text(encoding="utf-8", errors="replace"),
            strip_superseded=True,
        )
        # Rules get priority: the configured product lane (profile.rule_lane_tokens, None = unlimited)
        lane = resolve_rule_lane_tokens(ws.profile)
        _add_section("rules", rules_body, 0.0, budget if lane is None else lane)

    # 2. Core Identity (Core.md)
    if ws.core_path.exists():
        core_body = _strip_md_for_prompt(
            ws.core_path.read_text(encoding="utf-8", errors="replace"),
        )
        _add_section("core", core_body, 0.12, 150)

    # 3. Project Goals (Goals.md)
    if ws.goals_path.exists():
        goals_body = _strip_md_for_prompt(
            ws.goals_path.read_text(encoding="utf-8", errors="replace"),
        )
        _add_section("goals", goals_body, 0.08, 100)

    # 4. Active Open Threads (Threads.md, before ## Closed Threads, omit if no ### entries)
    if ws.threads_path.exists():
        threads_txt = _strip_md_for_prompt(
            ws.threads_path.read_text(encoding="utf-8", errors="replace"),
        )
        open_part = threads_txt.split("## Closed Threads", 1)[0].strip()
        if "### " in open_part:
            _add_section("threads", open_part, 0.20, 150)

    # 5. Recent Session Handoffs (Last-Session.md, up to latest 3 cards)
    if ws.last_session_path.exists():
        _, cards = _split_session_cards(
            ws.last_session_path.read_text(encoding="utf-8", errors="replace"),
        )
        if cards:
            recent_body = "\n\n".join(card_text.strip() for _, card_text in cards[:3] if card_text.strip())
            _add_section("last_session", recent_body, 0.15, 150)

    # 6. Top Memory Cards (remaining budget)
    remaining = max(0, budget - used_tokens)
    if remaining >= 32:
        mem_lines: list[str] = []
        cleaned_query = query.strip()
        if cleaned_query:
            dec = ws.recall(cleaned_query, arm_id="arm5", budget_total=remaining, max_rule_tokens=0)
            b_map = {b.card_id: b for b in dec.ranked_breakdowns}
            for c in dec.selected_cards:
                if c.tier == MemoryTier.RULE:
                    continue
                score = b_map[c.card_id].score if c.card_id in b_map else 0.0
                line = f"- [{c.tier.value} | score={score:.2f}] {c.text}"
                if redact:
                    line, n_red = redact_secrets(line)
                    redactions_count += n_red
                mem_lines.append(line)
        else:
            active_cards = [
                c for c in ws.list_cards(include_inactive=False) if c.tier != MemoryTier.RULE
            ]
            active_cards.sort(key=lambda c: (-c.omega, -c.retrieval_count, -c.created_ts_hours))
            packed_tokens = 0
            for c in active_cards:
                line = f"- [{c.tier.value} | omega={c.omega:.1f}] {c.text}"
                if redact:
                    line, n_red = redact_secrets(line)
                    redactions_count += n_red
                line_toks = tok.count_tokens(line + "\n")
                if packed_tokens + line_toks > remaining:
                    if not mem_lines:
                        truncated = _truncate_at_boundary(tok, line, remaining)
                        if truncated:
                            mem_lines.append(truncated)
                            packed_tokens += tok.count_tokens(truncated)
                    break
                mem_lines.append(line)
                packed_tokens += line_toks

        if mem_lines:
            joined = "\n".join(mem_lines).strip()
            snippet = _truncate_at_boundary(tok, joined, remaining)
            if snippet:
                sections_dict["memory_cards"] = snippet
                used_tokens += tok.count_tokens(snippet)

    if fmt == "md":
        md_parts: list[str] = [
            f"# ExoMind Context Bundle — {ws.profile.project_name}",
            (
                f"<!-- project={ws.dialogue_id} | generated={ts_iso} | "
                f"tokens={used_tokens}/{budget} | redacted={'true' if redact else 'false'} -->"
            ),
        ]
        heading_map = (
            ("rules", "Invariant Rules (M_rule, omega=5.0)"),
            ("core", "Core Identity"),
            ("goals", "Project Goals"),
            ("threads", "Active Open Threads"),
            ("last_session", "Recent Session Handoffs"),
            ("memory_cards", "Key Memory Cards"),
        )
        for key, title in heading_map:
            if sections_dict[key]:
                md_parts.append(f"\n## {title}\n\n{sections_dict[key]}")
        rendered_content = "\n".join(md_parts).rstrip() + "\n"
    else:
        bundle_obj = {
            "schema": "exomind.context.v1",
            "project": ws.dialogue_id,
            "project_name": ws.profile.project_name,
            "generated_at_utc": ts_iso,
            "budget_total": budget,
            "tokens_used": used_tokens,
            "redacted": redact,
            "redactions_count": redactions_count,
            "sections": sections_dict,
        }
        rendered_content = json.dumps(bundle_obj, ensure_ascii=False, indent=2) + "\n"

    target_str: str | None = None
    if out_path is not None:
        target = Path(out_path).expanduser()
        _atomic_write_text(target, rendered_content)
        target_str = str(target)

    return {
        "project": ws.dialogue_id,
        "project_name": ws.profile.project_name,
        "generated_at_utc": ts_iso,
        "format": fmt,
        "budget_total": budget,
        "tokens_used": used_tokens,
        "redacted": redact,
        "redactions_count": redactions_count,
        "out_path": target_str,
        "sections": sections_dict,
        "content": rendered_content,
    }


_EXPORT_PROTECTED_DIRS = {
    ".git", ".claude", ".codex", ".cursor", ".agents", ".opencode", ".github", ".vscode",
    ".agent", ".gemini", ".hermes", ".windsurf",
}
_EXPORT_AGENT_FILES = {
    "agents.md", "agents.override.md", "claude.md", "claude.local.md", "gemini.md",
    "copilot-instructions.md", "skill.md", ".mcp.json", "opencode.json",
}
_EXPORT_WORKSPACE_FILES = {
    "core.md", "rules.md", "goals.md", "last-session.md", "threads.md", "journal.md",
    "dashboard.md", "ingested-hashes.json", "session-touched.json", ".antigravity_sessions.json",
}
_EXPORT_WORKSPACE_DIRS = {"cards", "daily", "knowledge", "receipts", "archive", "session-state", ".obsidian"}


def _protected_export_path(relative_path: Path) -> bool:
    parts = tuple(part.casefold() for part in relative_path.parts)
    if set(parts) & _EXPORT_PROTECTED_DIRS or relative_path.name.casefold() in _EXPORT_AGENT_FILES:
        return True
    for index, part in enumerate(parts):
        if part == ".exomind":
            vault = parts[index + 1:]
            if len(vault) < 2 or vault[0] == "backups" or vault[1] in _EXPORT_WORKSPACE_FILES | _EXPORT_WORKSPACE_DIRS:
                return True
    return False


def resolve_export_path(ws: ExoMindWorkspace) -> Path | None:
    """Resolve auto-export path from ``EXOMIND_EXPORT_PATH`` env var or ``profile.yaml`` ``export_path``."""
    env_path = os.environ.get("EXOMIND_EXPORT_PATH", "").strip()
    raw = env_path or str(getattr(ws.profile, "export_path", "") or "")
    if not raw.strip():
        return None
    try:
        configured_path = Path(raw)
        if not env_path and any(part.endswith((" ", ".")) for part in configured_path.parts):
            raise ValueError("Trailing space or dot in export_path")
        path = configured_path.expanduser()
        if not path.is_absolute():
            path = ws.project_root / path
        if env_path:
            return path
        target = path.resolve()
        resolved_root = ws.project_root.resolve()
        relative = target.relative_to(resolved_root)
        lexical = path.absolute()
        if (
            path.suffix.lower() in {".md", ".json"}
            and target.suffix.lower() in {".md", ".json"}
            and not any(part.endswith((" ", ".")) for part in relative.parts)
            and not _protected_export_path(relative)
            and not any(
                lexical.is_relative_to(root) and _protected_export_path(lexical.relative_to(root))
                for root in (ws.project_root.absolute(), resolved_root)
            )
            and not (os.name == "nt" and any(":" in part for part in relative.parts))
            and (not target.exists() or target.is_file())
        ):
            return target
    except (OSError, RuntimeError, ValueError):
        if env_path:
            raise
    raise ValueError(
        "Refused profile export_path. Choose a .md or .json file inside the project, away from "
        "agent configuration and ExoMind memory, or use EXOMIND_EXPORT_PATH to override."
    )


def maybe_auto_export(ws: ExoMindWorkspace, *, budget: int = 12000) -> dict[str, Any] | None:
    """Fail-open auto-export helper invoked after ``sync_workspace`` and ``run_session_end``."""
    target = None
    try:
        target = resolve_export_path(ws)
        if target is None:
            return None
        res = export_context_bundle(ws, budget=budget, fmt="md", redact=True, out_path=target)
        return {
            "exported": True,
            "path": str(target),
            "tokens_used": res["tokens_used"],
            "redactions_count": res["redactions_count"],
        }
    except Exception as exc:
        return {
            "exported": False,
            "path": str(target) if target is not None else None,
            "error": str(exc),
        }


def _load_ingested_hashes(store_path: Path) -> dict[str, Any]:
    default: dict[str, Any] = {"version": 1, "hashes": {}}
    if not store_path.exists():
        return default
    try:
        data = json.loads(store_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("hashes"), dict):
            return {"version": int(data.get("version", 1)), "hashes": dict(data["hashes"])}
    except Exception:
        pass
    return default


@vault_locked
def ingest_inbox(
    ws: ExoMindWorkspace,
    inbox_path: Path | str,
    *,
    clear: bool = False,
    source: str = "mobile-inbox",
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Idempotently ingest mobile notes from a plain Markdown/text inbox file into ExoMind."""
    path = Path(inbox_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Inbox file not found: {inbox_path}")

    # <private> spans (possibly multi-line) never reach cards, threads, or the ingest ledger
    raw_text = strip_private(path.read_text(encoding="utf-8-sig", errors="replace"))
    parsed_items: list[str] = []
    for line in raw_text.splitlines():
        stripped = line.lstrip("\ufeff").strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            continue
        if _HR_RE.match(stripped) or _HTML_COMMENT_RE.match(stripped):
            continue
        item = _BULLET_PREFIX_RE.sub("", stripped).strip()
        if item and not is_only_private(item):
            parsed_items.append(item)

    store_path = ws.workspace_dir / "ingested-hashes.json"
    hash_store = _load_ingested_hashes(store_path)
    hashes: dict[str, Any] = hash_store["hashes"]

    ts_utc = now_dt if now_dt is not None else datetime.now(timezone.utc)
    ts_iso = ts_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    ingested_items: list[dict[str, str]] = []
    skipped_duplicates = 0
    rules_added = 0
    threads_updated = 0
    memories_added = 0

    for item in parsed_items:
        normalized = re.sub(r"\s+", " ", item).strip()
        if not normalized:
            continue
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if digest in hashes:
            skipped_duplicates += 1
            continue

        rule_m = _RULE_PREFIX_RE.match(normalized)
        thread_m = _THREAD_PREFIX_RE.match(normalized)

        if rule_m:
            body = normalized[rule_m.end() :].strip()
            if not body:
                continue
            card = ws.remember(body, speaker="user", force_rule=True, source=source, now_dt=now_dt)
            kind = "rule"
            ref = card.card_id
            rules_added += 1
            stored_text = body
        elif thread_m:
            body = normalized[thread_m.end() :].strip()
            if not body:
                continue
            parsed_status = "open"
            parsed_owner = ""
            parsed_next = ""
            if "|" in body:
                segments = body.split("|")
                clean_segments: list[str] = [segments[0].strip()]
                for seg in segments[1:]:
                    s = seg.strip()
                    low = s.lower()
                    if low.startswith("status="):
                        val = s.split("=", 1)[1].strip().lower()
                        if val in ("open", "closed"):
                            parsed_status = val
                    elif low.startswith("owner="):
                        parsed_owner = s.split("=", 1)[1].strip()
                    elif low.startswith("next=") or low.startswith("next_step="):
                        parsed_next = s.split("=", 1)[1].strip()
                    elif s:
                        clean_segments.append(s)
                body = " | ".join(part for part in clean_segments if part).strip()
            if not body:
                continue
            if ":" in body:
                t_title, t_body = body.split(":", 1)
                t_title = t_title.strip()
                t_body = t_body.strip() or "Captured via mobile inbox"
            else:
                t_title = body
                t_body = "Captured via mobile inbox"
            if not t_title:
                continue
            upsert_thread(
                ws,
                t_title,
                t_body,
                status=parsed_status,
                owner=parsed_owner,
                next_step=parsed_next,
                now_dt=now_dt,
            )
            kind = "thread"
            ref = t_title
            threads_updated += 1
            stored_text = body
        else:
            card = ws.remember(normalized, speaker="user", force_rule=False, source=source, now_dt=now_dt)
            kind = "memory"
            ref = card.card_id
            memories_added += 1
            stored_text = normalized

        hashes[digest] = {
            "ingested_at_utc": ts_iso,
            "kind": kind,
            "ref": ref,
        }
        ingested_items.append(
            {
                "kind": kind,
                "text": stored_text,
                "ref": ref,
                "hash": digest,
            }
        )

    if ingested_items:
        _atomic_write_text(store_path, json.dumps(hash_store, ensure_ascii=False, indent=2) + "\n")

    if clear:
        _atomic_write_text(path, "")

    return {
        "project": ws.dialogue_id,
        "inbox_path": str(path),
        "total_parsed": len(parsed_items),
        "ingested_count": len(ingested_items),
        "skipped_duplicates": skipped_duplicates,
        "rules_added": rules_added,
        "threads_updated": threads_updated,
        "memories_added": memories_added,
        "cleared": bool(clear),
        "items": ingested_items,
    }
