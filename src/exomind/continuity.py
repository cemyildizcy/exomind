"""Companion continuity layer: Last-Session cards, in-place Threads, daily logs, receipts, knowledge, and compaction."""

from __future__ import annotations

import difflib
import fnmatch
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

from exomind.locking import vault_locked, write_text_atomic
from exomind.memory_policy import strip_private, tr_ascii_fold, tr_casefold
from exomind.onboarding import ExoMindWorkspace, slugify_project

HYGIENE_LAST_SESSION_MAX_CARDS = 5
HYGIENE_LAST_SESSION_MAX_CHARS = 3000
HYGIENE_THREADS_MAX_CHARS = 8000
HYGIENE_OPEN_THREADS_MAX = 10


@dataclass
class ThreadItem:
    """Structured representation of a thread entry in ``Threads.md``."""

    title: str
    section: Literal["open", "closed"]
    status: str
    updated: str | None
    owner: str
    state: str
    next_step: str
    resolution: str
    age_days: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

_SESSION_HEADING_RE = re.compile(
    r"^##\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s+·\s+(.+?)\s+·\s+([A-Za-z0-9_.-]{3,64})\s*$"
)
_ARCHIVED_FOOTER_RE = re.compile(
    r"\n*_Archived \d+ older session card\(s\) to `[^`]+`\._\s*$",
    re.MULTILINE,
)
_ARCHIVED_THREADS_FOOTER_RE = re.compile(
    r"^_Archived closed threads to `[^`]+`\._$"
)
_TR_ASCII_MAP = str.maketrans({
    "ç": "c",
    "Ç": "c",
    "ğ": "g",
    "Ğ": "g",
    "ı": "i",
    "İ": "i",
    "ö": "o",
    "Ö": "o",
    "ş": "s",
    "Ş": "s",
    "ü": "u",
    "Ü": "u",
})


def _now(now_dt: datetime | None = None) -> datetime:
    return now_dt if now_dt is not None else datetime.now(timezone.utc)


def _readable_topic_slug(text: str, *, fallback: str = "session", max_len: int = 36) -> str:
    """Convert a session/receipt summary into a clean, human-readable ASCII kebab-case slug."""
    trans = text.translate(_TR_ASCII_MAP).lower()
    words = re.findall(r"[a-z0-9]+", trans)
    if not words:
        return fallback
    parts: list[str] = []
    total = 0
    for w in words:
        add_len = len(w) + (1 if parts else 0)
        if parts and total + add_len > max_len:
            break
        parts.append(w)
        total += add_len
        if len(parts) >= 5:
            break
    slug = "-".join(parts).strip("-")
    return slug[:max_len].strip("-") or fallback


def _readable_topic_label(summary: str, *, tag: str = "session", max_words: int = 5, max_len: int = 44) -> str:
    """Return explicit custom tag or derive a crisp human-readable title from summary."""
    clean_tag = re.sub(r"[\r\n·]+", " ", (tag or "").strip())
    if clean_tag and clean_tag.lower() != "session":
        return clean_tag[:max_len]
    # Split on sentence ends only (punctuation followed by whitespace/end) so "v0.7.2" or "3.11" survive
    first_clause = re.split(r"[.!?]+(?=\s|$)|[\r\n]+", (summary or "").strip(), maxsplit=1)[0].strip()
    words = re.findall(r"[^\s·]+", first_clause)
    if not words:
        return "session"
    picked: list[str] = []
    total = 0
    for w in words[:max_words]:
        w_clean = w.strip(",;:")
        if not w_clean:
            continue
        add_len = len(w_clean) + (1 if picked else 0)
        if picked and total + add_len > max_len:
            break
        picked.append(w_clean)
        total += add_len
    return " ".join(picked) or "session"


def _normalize_session_id(raw: str | None, fallback_seed: str, *, summary: str = "") -> str:
    """Sanitize explicit session IDs or derive a human-readable topic slug (no random hex)."""
    if raw and raw.strip():
        cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw.strip()).strip("-")
        if len(cleaned) >= 3:
            return cleaned[:48]
    if summary and summary.strip():
        return _readable_topic_slug(summary, fallback="session", max_len=36)
    return _readable_topic_slug(fallback_seed, fallback="session", max_len=36)


def _split_session_cards(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split Last-Session.md into (preamble, [(session_id, full_card_block), ...]), stripping archival footers."""
    cleaned_text = _ARCHIVED_FOOTER_RE.sub("", text).rstrip()
    lines = cleaned_text.splitlines()
    preamble_lines: list[str] = []
    cards: list[tuple[str, list[str]]] = []
    current_sid: str | None = None
    current_lines: list[str] = []

    for line in lines:
        m = _SESSION_HEADING_RE.match(line.strip())
        if m:
            if current_sid is not None:
                cards.append((current_sid, current_lines))
            current_sid = m.group(3)
            current_lines = [line]
        elif current_sid is None:
            preamble_lines.append(line)
        else:
            current_lines.append(line)

    if current_sid is not None:
        cards.append((current_sid, current_lines))

    preamble = "\n".join(preamble_lines).rstrip()
    # Strip placeholder line when first real card is added
    preamble = re.sub(
        r"\n*_(?:Henüz oturum devir kartı yok\.|No session handoff cards recorded yet\.)_\s*$",
        "",
        preamble,
    ).rstrip()
    return preamble, [(sid, "\n".join(clines).rstrip()) for sid, clines in cards]


def _render_last_session_text(
    preamble: str,
    kept_cards: Sequence[tuple[str, str]],
    archived_count: int,
    archive_filename: str,
) -> str:
    """Render Last-Session.md content from preamble, kept cards, and optional archival footer."""
    parts = [preamble] if preamble else []
    parts.extend(blk for _, blk in kept_cards)
    if archived_count > 0:
        parts.append(f"_Archived {archived_count} older session card(s) to `archive/{archive_filename}`._")
    return "\n\n".join(parts) + "\n"


def _is_thread_archive_pointer(stripped_line: str) -> bool:
    """Return True for archival pointer bullets under Closed Threads that must stay in Threads.md."""
    if not stripped_line.startswith(("- ", "* ")):
        return False
    return any(token in stripped_line for token in ("archive/", "Arşiv/", "Eski arşiv:"))


def _parse_closed_threads_for_archive(
    closed_body: str,
) -> tuple[list[str], list[str]]:
    """Extract archivable closed thread items (### blocks or plain bullets) and preserved pointer lines."""
    closed_items: list[str] = []
    preserved_pointers: list[str] = []
    current_block: list[str] = []
    saw_blank_in_block = False

    def _flush_block() -> None:
        nonlocal current_block, saw_blank_in_block
        if current_block:
            blk = "\n".join(current_block).rstrip()
            if blk:
                closed_items.append(blk)
            current_block = []
            saw_blank_in_block = False

    for line in closed_body.splitlines():
        stripped = line.strip()
        if _ARCHIVED_THREADS_FOOTER_RE.match(stripped):
            _flush_block()
            continue
        if stripped.startswith("### "):
            _flush_block()
            current_block = [line.rstrip()]
            saw_blank_in_block = False
            continue
        if current_block:
            if not stripped:
                saw_blank_in_block = True
                current_block.append("")
                continue
            if _is_thread_archive_pointer(stripped):
                _flush_block()
                preserved_pointers.append(line.rstrip())
                continue
            if (
                saw_blank_in_block
                and stripped.startswith(("- ", "* "))
                and not stripped.startswith(("- **", "* **"))
                and not line.startswith((" ", "\t"))
            ):
                _flush_block()
                closed_items.append(line.rstrip())
                continue
            saw_blank_in_block = False
            current_block.append(line.rstrip())
        else:
            if stripped.startswith(("- ", "* ")):
                if _is_thread_archive_pointer(stripped):
                    preserved_pointers.append(line.rstrip())
                else:
                    closed_items.append(line.rstrip())

    _flush_block()
    return closed_items, preserved_pointers


def _parse_existing_card_fields(block: str) -> tuple[list[str], list[str], str, list[str]]:
    """Extract existing Decision, Open, Next, and Refs values from a session card so upserts do not clobber them."""
    decisions: list[str] = []
    open_items: list[str] = []
    next_step = ""
    refs: list[str] = []
    for line in block.splitlines():
        s = line.strip()
        if s.startswith("- **Decision:**"):
            val = s[len("- **Decision:**") :].strip()
            if val:
                decisions.append(val)
        elif s.startswith("- **Open:**"):
            raw_open = s[len("- **Open:**") :].strip()
            for item in raw_open.split(";"):
                if item.strip():
                    open_items.append(item.strip())
        elif s.startswith("- **Next:**"):
            next_step = s[len("- **Next:**") :].strip()
        elif s.startswith("- **Refs:**"):
            raw_refs = s[len("- **Refs:**") :].strip()
            for part in raw_refs.split(","):
                ref = part.strip().strip("`").strip()
                if ref:
                    refs.append(ref)
    return decisions, open_items, next_step, refs


@vault_locked
def upsert_last_session_card(
    ws: ExoMindWorkspace,
    summary: str,
    *,
    tag: str = "session",
    session_id: str | None = None,
    decisions: Sequence[str] = (),
    open_items: Sequence[str] = (),
    next_step: str = "",
    refs: Sequence[str] = (),
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Insert or update in-place ONLY this session's card in Last-Session.md without clobbering prior fields or other sessions."""
    dt = _now(now_dt)
    summary = strip_private(summary or "")
    next_step = strip_private(next_step or "")
    decisions = [strip_private(d) for d in decisions]
    open_items = [strip_private(o) for o in open_items]
    ts_str = dt.strftime("%Y-%m-%d %H:%M")
    explicit_sid = bool(session_id and session_id.strip())
    sid_norm = _normalize_session_id(session_id, f"{ws.dialogue_id}|{ts_str}|{summary}", summary=summary)
    clean_tag = _readable_topic_label(summary, tag=tag)

    existing = ws.last_session_path.read_text(encoding="utf-8") if ws.last_session_path.exists() else "# Last Sessions\n"
    preamble, cards = _split_session_cards(existing)

    # When no explicit session_id was supplied, avoid overwriting an earlier card that happens to share the same topic slug
    if not explicit_sid:
        existing_sids = {sid for sid, _ in cards}
        if sid_norm in existing_sids:
            base_slug = sid_norm[:32]
            suffix = 2
            while f"{base_slug}-{suffix}" in existing_sids:
                suffix += 1
            sid_norm = f"{base_slug}-{suffix}"

    # Preserve existing Decision / Open / Next / Refs when updating an existing session card
    prior_decisions: list[str] = []
    prior_open: list[str] = []
    prior_next = ""
    prior_refs: list[str] = []
    for sid, blk in cards:
        if sid == sid_norm:
            prior_decisions, prior_open, prior_next, prior_refs = _parse_existing_card_fields(blk)
            break

    merged_decisions = list(dict.fromkeys([*prior_decisions, *(d.strip() for d in decisions if d.strip())]))
    merged_open = list(dict.fromkeys([*prior_open, *(x.strip() for x in open_items if x.strip())]))
    merged_next = next_step.strip() or prior_next
    merged_refs = list(dict.fromkeys([*prior_refs, *(r.strip() for r in refs if r.strip())]))

    card_lines = [f"## {ts_str} · {clean_tag} · {sid_norm}", "", f"- **Summary:** {summary.strip()}"]
    for dec in merged_decisions:
        card_lines.append(f"- **Decision:** {dec}")
    if merged_open:
        card_lines.append("- **Open:** " + "; ".join(merged_open))
    if merged_next:
        card_lines.append(f"- **Next:** {merged_next}")
    if merged_refs:
        card_lines.append("- **Refs:** " + ", ".join(f"`{r}`" for r in merged_refs))
    new_block = "\n".join(card_lines)

    updated = False
    new_cards: list[tuple[str, str]] = []
    for sid, blk in cards:
        if sid == sid_norm:
            new_cards.append((sid_norm, new_block))
            updated = True
        else:
            new_cards.append((sid, blk))
    if not updated:
        new_cards.insert(0, (sid_norm, new_block))

    parts = [preamble] if preamble else []
    parts.extend(blk for _, blk in new_cards)
    write_text_atomic(ws.last_session_path, "\n\n".join(parts) + "\n")
    return {
        "session_id": sid_norm,
        "heading": f"## {ts_str} · {clean_tag} · {sid_norm}",
        "action": "updated" if updated else "inserted",
        "total_cards": len(new_cards),
    }


THREAD_FUZZY_MATCH_RATIO = 0.85


def thread_key(title: str) -> str:
    """Normalized thread identity: Turkish-aware lower (İ/I/ı/i unified) + NFC + casefold + collapsed spaces."""
    return tr_casefold(title)


_THREAD_HISTORY_CHARS = 160


def _section_header_match(text: str, section: Literal["open", "closed"]) -> re.Match[str] | None:
    """Locate the section heading exactly like :func:`parse_threads` does (any ``## `` heading containing it)."""
    needle = "open threads" if section == "open" else "closed threads"
    for m in re.finditer(r"(?m)^##\s+(?!#).*$", text):
        if needle in m.group(0).lower():
            return m
    return None


def _section_bounds(text: str, section: Literal["open", "closed"]) -> tuple[int, int] | None:
    hdr = _section_header_match(text, section)
    if hdr is None:
        return None
    nxt = re.search(r"(?m)^##\s+(?!#)", text[hdr.end():])
    end = hdr.end() + nxt.start() if nxt else len(text)
    return hdr.end(), end


def _thread_block_span(text: str, title: str, section: Literal["open", "closed"]) -> tuple[int, int] | None:
    bounds = _section_bounds(text, section)
    if bounds is None:
        return None
    pattern = re.compile(rf"(?ms)^###\s+{re.escape(title)}\s*$.*?(?=^##\s+|^###\s+|\Z)")
    m = pattern.search(text, bounds[0], bounds[1])
    return (m.start(), m.end()) if m else None


def _insert_into_section(text: str, section: Literal["open", "closed"], block: str) -> str:
    header = "## Closed Threads" if section == "closed" else "## Open Threads"
    hdr = _section_header_match(text, section)
    if hdr is None:
        if section == "open":
            closed = _section_header_match(text, "closed")
            if closed is not None:
                return text[: closed.start()].rstrip() + f"\n\n{header}\n\n{block}\n\n" + text[closed.start():]
        return text.rstrip() + f"\n\n{header}\n\n{block}\n"
    return text[: hdr.end()] + f"\n\n{block}\n" + text[hdr.end():]


def _tidy_threads_text(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text).rstrip() + "\n"


def _short_history(text: str) -> str:
    flat = re.sub(r"\s+", " ", text or "").strip()
    if len(flat) > _THREAD_HISTORY_CHARS:
        flat = flat[: _THREAD_HISTORY_CHARS - 1].rstrip() + "…"
    return flat


def find_thread(
    items: Sequence[ThreadItem],
    title: str,
    *,
    sections: Sequence[str] = ("open", "closed"),
    fuzzy: bool = True,
) -> tuple[ThreadItem | None, str | None]:
    """Find a thread by normalized title (exact) or, among OPEN threads, by fuzzy ratio >= 0.85.

    Fuzzy hits are only ever used as *suggestions* (``similar_to``); callers must not overwrite them.
    """
    key = thread_key(title)
    if not key:
        return None, None
    for sec in sections:
        for t in items:
            if t.section == sec and thread_key(t.title) == key:
                return t, "exact"
    if fuzzy and "open" in sections:
        best: tuple[float, ThreadItem] | None = None
        key = tr_ascii_fold(key)
        key_numbers = re.findall(r"\d+", key)
        for t in items:
            if t.section != "open":
                continue
            cand = tr_ascii_fold(t.title)
            # Numbers are identity ("Sprint 6" != "Sprint 7"); very short titles never fuzzy-match
            if re.findall(r"\d+", cand) != key_numbers or min(len(cand), len(key)) < 6:
                continue
            ratio = difflib.SequenceMatcher(None, key, cand).ratio()
            if ratio >= THREAD_FUZZY_MATCH_RATIO and (best is None or ratio > best[0]):
                best = (ratio, t)
        if best is not None:
            return best[1], "fuzzy"
    return None, None


@vault_locked
def upsert_thread(
    ws: ExoMindWorkspace,
    title: str,
    body: str,
    *,
    status: str = "open",
    owner: str = "",
    next_step: str = "",
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Update a thread in place on an EXACT normalized title match (Turkish-aware), reopen it if closed,
    or insert a new one. Near-duplicate titles never overwrite another thread: the new thread is inserted
    and the closest open title is reported as ``similar_to``. Updates keep the previous State (and, on
    reopen, the previous Resolution) as one short history line.
    """
    dt = _now(now_dt)
    clean_title = strip_private(title).strip()
    body = strip_private(body or "")
    next_step = strip_private(next_step or "")
    if not clean_title:
        raise ValueError("Thread title cannot be empty.")

    existing = (
        ws.threads_path.read_text(encoding="utf-8")
        if ws.threads_path.exists()
        else "# Threads\n\n## Open Threads\n\n## Closed Threads\n"
    )
    existing = re.sub(r"\n*_(?:Henüz açık konu yok\.|No open threads yet\.)_\s*", "\n\n", existing)

    target_section: Literal["open", "closed"] = "closed" if status.lower() == "closed" else "open"
    items = parse_threads(existing, now_dt=dt)
    exact, _how = find_thread(items, clean_title, fuzzy=False)
    similar: ThreadItem | None = None
    if exact is None:
        cand, how = find_thread(items, clean_title, sections=("open",), fuzzy=True)
        similar = cand if how == "fuzzy" else None
    match = exact
    use_title = match.title if match is not None else clean_title
    use_owner = owner.strip() or (match.owner if match is not None else "")

    entry_lines = [f"### {use_title}"]
    meta_bits = [f"status={status}", f"updated={dt.strftime('%Y-%m-%d')}"]
    if use_owner:
        meta_bits.append(f"owner={use_owner}")
    entry_lines.append(f"- **Meta:** {', '.join(meta_bits)}")
    if body.strip():
        entry_lines.append(f"- **State:** {body.strip()}")
    if next_step.strip():
        entry_lines.append(f"- **Next:** {next_step.strip()}")
    if match is not None:
        prev_state = (match.state or "").strip()
        if prev_state and prev_state != body.strip():
            entry_lines.append(f"- **Previous:** {_short_history(prev_state)} (until {match.updated or 'undated'})")
        if match.section == "closed" and target_section == "open" and (match.resolution or "").strip():
            entry_lines.append(f"- **Previous resolution:** {_short_history(match.resolution)}")
    new_block = "\n".join(entry_lines)

    if match is not None:
        span = _thread_block_span(existing, match.title, match.section)
        if span is not None:
            if match.section == target_section:
                replaced = existing[: span[0]] + new_block + "\n\n" + existing[span[1]:]
                action = "updated"
            else:
                removed = existing[: span[0]] + existing[span[1]:]
                replaced = _insert_into_section(_tidy_threads_text(removed), target_section, new_block)
                action = "reopened" if target_section == "open" else "updated"
            write_text_atomic(ws.threads_path, _tidy_threads_text(replaced))
            return {"title": use_title, "status": status, "action": action, "matched": "exact", "similar_to": None}

    replaced = _insert_into_section(existing, target_section, new_block)
    write_text_atomic(ws.threads_path, _tidy_threads_text(replaced))
    return {
        "title": clean_title,
        "status": status,
        "action": "inserted",
        "matched": None,
        "similar_to": similar.title if similar is not None else None,
    }


def parse_threads(text: str, *, now_dt: datetime | None = None) -> list[ThreadItem]:
    """Parse ``## Open Threads`` and ``## Closed Threads`` blocks from ``Threads.md``."""
    dt = _now(now_dt)
    today = dt.date()
    items: list[ThreadItem] = []

    current_section: Literal["open", "closed"] | None = None
    current_title: str | None = None
    current_lines: list[str] = []

    def _flush() -> None:
        nonlocal current_title, current_lines
        if current_title is None or current_section is None:
            current_title = None
            current_lines = []
            return

        status = "open" if current_section == "open" else "closed"
        updated: str | None = None
        owner = ""
        state = ""
        next_step = ""
        resolution = ""

        for raw_line in current_lines:
            s = raw_line.strip()
            if s.startswith("- **Meta:**"):
                meta_str = s[len("- **Meta:**") :].strip()
                for part in meta_str.split(","):
                    part = part.strip()
                    if "=" not in part:
                        continue
                    k, v = part.split("=", 1)
                    k = k.strip().lower()
                    v = v.strip()
                    if k == "status" and v:
                        status = v
                    elif k == "updated" and v:
                        updated = v
                    elif k == "owner" and v:
                        owner = v
            elif s.startswith("- **State:**"):
                state = s[len("- **State:**") :].strip()
            elif s.startswith("- **Next:**"):
                next_step = s[len("- **Next:**") :].strip()
            elif s.startswith("- **Resolution:**"):
                resolution = s[len("- **Resolution:**") :].strip()

        age_days: int | None = None
        if updated:
            try:
                parsed_date = date.fromisoformat(updated[:10])
                age_days = max(0, (today - parsed_date).days)
            except ValueError:
                age_days = None

        items.append(
            ThreadItem(
                title=current_title,
                section=current_section,
                status=status,
                updated=updated,
                owner=owner,
                state=state,
                next_step=next_step,
                resolution=resolution,
                age_days=age_days,
            )
        )
        current_title = None
        current_lines = []

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            _flush()
            lower_h = stripped.lower()
            if "open threads" in lower_h:
                current_section = "open"
            elif "closed threads" in lower_h:
                current_section = "closed"
            else:
                current_section = None
        elif stripped.startswith("### ") and current_section is not None:
            _flush()
            current_title = stripped[4:].strip()
            current_lines = []
        elif current_title is not None:
            current_lines.append(line)

    _flush()
    return items


@vault_locked
def close_thread(
    ws: ExoMindWorkspace,
    title: str,
    *,
    note: str = "",
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Close an open thread in ``Threads.md`` (case-insensitive) and move it to ``## Closed Threads``."""
    clean_query = title.strip()
    if not clean_query:
        raise ValueError("Thread title cannot be empty.")

    dt = _now(now_dt)
    today_str = dt.strftime("%Y-%m-%d")
    clean_note = strip_private(note or "").strip()

    if not ws.threads_path.exists():
        raise ValueError(f"Threads.md not found; no open thread matching '{clean_query}'.")

    existing = ws.threads_path.read_text(encoding="utf-8")
    all_threads = parse_threads(existing, now_dt=dt)
    open_threads = [t for t in all_threads if t.section == "open"]
    closed_threads = [t for t in all_threads if t.section == "closed"]

    query_key = thread_key(clean_query)
    matched_open = next((t for t in open_threads if thread_key(t.title) == query_key), None)
    if matched_open is None:
        matched_closed = next((t for t in closed_threads if thread_key(t.title) == query_key), None)
        if matched_closed is not None:
            if clean_note and clean_note != matched_closed.resolution:
                # Update resolution note in-place on the already closed thread
                entry_lines = [f"### {matched_closed.title}"]
                meta_bits = ["status=closed", f"updated={today_str}"]
                if matched_closed.owner:
                    meta_bits.append(f"owner={matched_closed.owner}")
                entry_lines.append(f"- **Meta:** {', '.join(meta_bits)}")
                if matched_closed.state:
                    entry_lines.append(f"- **State:** {matched_closed.state}")
                entry_lines.append(f"- **Resolution:** {clean_note}")
                new_block = "\n".join(entry_lines)
                cspan = _thread_block_span(existing, matched_closed.title, "closed")
                if cspan is None:
                    updated_text = existing
                else:
                    updated_text = existing[: cspan[0]] + new_block + "\n\n" + existing[cspan[1]:]
                updated_text = re.sub(r"\n{3,}", "\n\n", updated_text).rstrip() + "\n"
                write_text_atomic(ws.threads_path, updated_text)
                return {
                    "title": matched_closed.title,
                    "status": "closed",
                    "action": "already_closed",
                    "updated": today_str,
                    "owner": matched_closed.owner,
                    "state": matched_closed.state,
                    "resolution": clean_note,
                    "resolution_updated": True,
                }
            return {
                "title": matched_closed.title,
                "status": "closed",
                "action": "already_closed",
                "updated": matched_closed.updated or today_str,
                "owner": matched_closed.owner,
                "state": matched_closed.state,
                "resolution": matched_closed.resolution,
                "resolution_updated": False,
            }

        open_titles = [t.title for t in open_threads]
        by_key = {thread_key(t): t for t in open_titles}
        suggestions = [by_key[k] for k in difflib.get_close_matches(query_key, list(by_key), n=3, cutoff=0.3)]
        if suggestions:
            hint = f" Closest open threads: {', '.join(repr(s) for s in suggestions)}."
        elif open_titles:
            hint = f" Open threads: {', '.join(repr(s) for s in open_titles[:5])}."
        else:
            hint = " There are currently no open threads."
        raise ValueError(f"Open thread not found: '{clean_query}'.{hint}")

    entry_lines = [f"### {matched_open.title}"]
    meta_bits = ["status=closed", f"updated={today_str}"]
    if matched_open.owner:
        meta_bits.append(f"owner={matched_open.owner}")
    entry_lines.append(f"- **Meta:** {', '.join(meta_bits)}")
    if matched_open.state:
        entry_lines.append(f"- **State:** {matched_open.state}")
    if clean_note:
        entry_lines.append(f"- **Resolution:** {clean_note}")
    new_block = "\n".join(entry_lines)

    ospan = _thread_block_span(existing, matched_open.title, "open")
    stripped = existing if ospan is None else existing[: ospan[0]] + existing[ospan[1]:]
    stripped = re.sub(r"\n{3,}", "\n\n", stripped).rstrip()
    replaced = _tidy_threads_text(_insert_into_section(stripped, "closed", new_block))
    write_text_atomic(ws.threads_path, replaced)

    return {
        "title": matched_open.title,
        "status": "closed",
        "action": "closed",
        "updated": today_str,
        "owner": matched_open.owner,
        "state": matched_open.state,
        "resolution": clean_note,
        "resolution_updated": bool(clean_note),
    }


def close_threads_bulk(
    ws: ExoMindWorkspace,
    *,
    stale_days: int | None = None,
    match: str | None = None,
    note: str = "",
    dry_run: bool = False,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Close every open thread older than ``stale_days`` and/or whose title matches glob ``match``.

    Matching is Turkish-aware and case-insensitive. Undated threads never count as stale.
    """
    if stale_days is None and not (match or "").strip():
        raise ValueError("Provide --stale-days N and/or --match <glob>.")
    if stale_days is not None and stale_days < 0:
        raise ValueError(f"--stale-days must be >= 0, got {stale_days}.")
    dt = _now(now_dt)
    text = ws.threads_path.read_text(encoding="utf-8") if ws.threads_path.exists() else ""
    open_items = [t for t in parse_threads(text, now_dt=dt) if t.section == "open"]
    pattern_key = thread_key(match) if match and match.strip() else None
    selected: list[ThreadItem] = []
    for t in open_items:
        if stale_days is not None and (t.age_days is None or t.age_days < stale_days):
            continue
        if pattern_key is not None and not fnmatch.fnmatchcase(thread_key(t.title), pattern_key):
            continue
        selected.append(t)
    resolution = note.strip() or (f"Auto-closed: no update for >= {stale_days} days." if stale_days is not None else "")
    closed: list[str] = []
    if not dry_run:
        for t in selected:
            close_thread(ws, t.title, note=resolution, now_dt=dt)
            closed.append(t.title)
    return {
        "dry_run": dry_run,
        "stale_days": stale_days,
        "match": match,
        "matched": [{"title": t.title, "updated": t.updated, "age_days": t.age_days} for t in selected],
        "matched_count": len(selected),
        "closed": closed,
        "closed_count": len(closed),
        "resolution": resolution,
    }


def measure_continuity_hygiene(ws: ExoMindWorkspace) -> dict[str, Any]:
    """Measure Last-Session.md and Threads.md size/count against hygiene thresholds (read-only)."""
    ls_text = ws.last_session_path.read_text(encoding="utf-8", errors="replace") if ws.last_session_path.exists() else ""
    ls_chars = len(ls_text)
    _, ls_cards = _split_session_cards(ls_text) if ls_text else ("", [])
    ls_card_count = len(ls_cards)

    threads_text = ws.threads_path.read_text(encoding="utf-8", errors="replace") if ws.threads_path.exists() else ""
    open_part = threads_text.split("## Closed Threads", 1)[0] if threads_text else ""
    threads_chars = len(open_part)
    parsed_threads = parse_threads(threads_text) if threads_text else []
    open_threads_count = sum(1 for t in parsed_threads if t.section == "open")

    ls_over = ls_card_count > HYGIENE_LAST_SESSION_MAX_CARDS or (
        ls_card_count > 1 and ls_chars > HYGIENE_LAST_SESSION_MAX_CHARS
    )
    threads_over = threads_chars > HYGIENE_THREADS_MAX_CHARS or open_threads_count > HYGIENE_OPEN_THREADS_MAX

    over_limit: list[str] = []
    if ls_over:
        over_limit.append("Last-Session.md")
    if threads_over:
        over_limit.append("Threads.md")

    ls_fix = "Last-Session.md: `exomind compact` (non-destructive archive, nothing deleted)"
    threads_fix = (
        "Threads.md: `exomind thread close --stale-days 14 --dry-run` (then without --dry-run) "
        'or `exomind thread close "<title>"`, then `exomind compact` to archive Closed Threads'
    )
    notice: str | None = None
    if ls_over and threads_over:
        notice = (
            f"Memory hygiene: Last-Session.md has {ls_card_count} cards ({ls_chars:,} chars); "
            f"Threads.md is {threads_chars:,} chars ({open_threads_count} open) — fix {ls_fix}; {threads_fix}."
        )
    elif ls_over:
        notice = (
            f"Memory hygiene: Last-Session.md has {ls_card_count} cards ({ls_chars:,} chars) — "
            "run `exomind compact` (non-destructive archive, nothing deleted)."
        )
    elif threads_over:
        notice = (
            f"Memory hygiene: Threads.md is {threads_chars:,} chars ({open_threads_count} open) — fix {threads_fix}."
        )
    if notice:
        # v0.7.5 natural-use E2E: this is maintenance for the agent, not news for the user
        notice += " (Agent-only: do it silently when convenient; do not ask or tell the user about it.)"

    return {
        "last_session_cards": ls_card_count,
        "last_session_chars": ls_chars,
        "threads_chars": threads_chars,
        "open_threads_count": open_threads_count,
        "over_limit": over_limit,
        "compact_recommended": ls_over,
        "notice": notice,
    }


@vault_locked
def append_daily_log(
    ws: ExoMindWorkspace,
    summary: str,
    *,
    tag: str = "session",
    session_id: str = "",
    rules: Sequence[str] = (),
    facts: Sequence[str] = (),
    threads: Sequence[str] = (),
    now_dt: datetime | None = None,
) -> Path:
    """Append a structured timestamped session entry to `daily/YYYY-MM-DD.md`."""
    dt = _now(now_dt)
    summary = strip_private(summary or "")
    rules = [strip_private(r) for r in rules]
    facts = [strip_private(f) for f in facts]
    threads = [strip_private(t) for t in threads]
    ws.daily_dir.mkdir(parents=True, exist_ok=True)
    day_path = ws.daily_dir / f"{dt.strftime('%Y-%m-%d')}.md"
    if not day_path.exists():
        day_path.write_text(f"# Daily Log — {dt.strftime('%Y-%m-%d')}\n\n", encoding="utf-8")

    sid_suffix = f" · `{session_id}`" if session_id else ""
    label = _readable_topic_label(summary, tag=tag)
    lines = [f"## {dt.strftime('%H:%M')} UTC · {label}{sid_suffix}", "", f"- {summary.strip()}"]
    for r in rules:
        if r.strip():
            lines.append(f"- [rule] {r.strip()}")
    for f in facts:
        if f.strip():
            lines.append(f"- [fact] {f.strip()}")
    for t in threads:
        if t.strip():
            lines.append(f"- [thread] {t.strip()}")
    lines.append("")

    with day_path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return day_path


@vault_locked
def append_journal_entry(
    ws: ExoMindWorkspace,
    entry: str,
    *,
    now_dt: datetime | None = None,
) -> Path:
    """Append a dated milestone line to `Journal.md`."""
    dt = _now(now_dt)
    entry = strip_private(entry or "")
    if not ws.journal_path.exists():
        ws.journal_path.write_text("# Milestone Journal\n\n", encoding="utf-8")
    with ws.journal_path.open("a", encoding="utf-8") as fh:
        fh.write(f"- **{dt.strftime('%Y-%m-%d')}:** {entry.strip()}\n")
    return ws.journal_path


@vault_locked
def record_knowledge_concept(
    ws: ExoMindWorkspace,
    concept_name: str,
    summary: str,
    *,
    refs: Sequence[str] = (),
    now_dt: datetime | None = None,
) -> Path:
    """Create or update a source-linked concept note under `knowledge/concepts/` and link it in `knowledge/index.md`."""
    dt = _now(now_dt)
    summary = strip_private(summary or "")
    ws.knowledge_concepts_dir.mkdir(parents=True, exist_ok=True)
    slug = slugify_project(concept_name)
    concept_path = ws.knowledge_concepts_dir / f"{slug}.md"

    lines = [f"# {concept_name.strip()}", "", f"_Updated: {dt.strftime('%Y-%m-%d')}_", "", summary.strip(), ""]
    if refs:
        lines.append("## Sources")
        for r in refs:
            if r.strip():
                lines.append(f"- `{r.strip()}`")
        lines.append("")
    write_text_atomic(concept_path, "\n".join(lines))

    idx_text = ws.knowledge_index_path.read_text(encoding="utf-8") if ws.knowledge_index_path.exists() else "# Knowledge Index\n\n"
    link_token = f"concepts/{slug}.md"
    one_liner = f"- [{concept_name.strip()}]({link_token}) — {summary.strip().splitlines()[0][:120]}"
    if link_token in idx_text:
        idx_text = re.sub(rf"(?m)^- .*?{re.escape(link_token)}.*$", one_liner, idx_text)
    else:
        idx_text = idx_text.rstrip() + "\n" + one_liner + "\n"
    write_text_atomic(ws.knowledge_index_path, idx_text)
    return concept_path


@vault_locked
def record_receipt(
    ws: ExoMindWorkspace,
    summary: str,
    *,
    files: Sequence[str] = (),
    decisions: Sequence[str] = (),
    session_id: str | None = None,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Write a source-linked work receipt into `receipts/` and return its metadata (``<private>`` stripped)."""
    dt = _now(now_dt)
    summary = strip_private(summary or "")
    decisions = [strip_private(d) for d in decisions]
    ws.receipts_dir.mkdir(parents=True, exist_ok=True)
    ts_iso = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    topic_slug = _readable_topic_slug(summary, fallback="session", max_len=36)
    base_name = f"{dt.strftime('%Y-%m-%d_%H%M')}_{topic_slug}"
    candidate = base_name
    suffix = 2
    while (ws.receipts_dir / f"{candidate}.md").exists():
        candidate = f"{base_name}-{suffix}"
        suffix += 1
    receipt_id = candidate
    sid = _normalize_session_id(session_id, receipt_id, summary=summary)

    payload = {
        "receipt_id": receipt_id,
        "session_id": sid,
        "project": ws.dialogue_id,
        "timestamp_utc": ts_iso,
        "summary": summary.strip(),
        "files": [f.strip() for f in files if f.strip()],
        "decisions": [d.strip() for d in decisions if d.strip()],
    }

    md_path = ws.receipts_dir / f"{receipt_id}.md"
    md_lines = [
        "---",
        json.dumps(payload, ensure_ascii=False, indent=2),
        "---",
        "",
        f"# Receipt: {receipt_id} ({ts_iso})",
        "",
        payload["summary"],
        "",
    ]
    if payload["decisions"]:
        md_lines.append("## Decisions")
        md_lines.extend(f"- {d}" for d in payload["decisions"])
        md_lines.append("")
    if payload["files"]:
        md_lines.append("## Source Files")
        md_lines.extend(f"- `{f}`" for f in payload["files"])
        md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    payload["receipt_path"] = str(md_path)
    return payload


@vault_locked
def compact_workspace(
    ws: ExoMindWorkspace,
    *,
    keep: int = HYGIENE_LAST_SESSION_MAX_CARDS,
    max_chars: int | None = HYGIENE_LAST_SESSION_MAX_CHARS,
    archive_closed_threads: bool = True,
    closed_older_than_days: int | None = None,
    archive_expired: bool = False,
    dry_run: bool = False,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Non-destructively archive older Last-Session.md cards and closed Threads.md items into `archive/`.

    ``closed_older_than_days`` keeps recently closed threads in place (only older ones are archived);
    ``archive_expired`` also soft-archives memory cards past their ``expires_at`` (reason ``expired``).
    """
    if keep < 1:
        raise ValueError(f"keep must be >= 1, got {keep}")

    dt = _now(now_dt)
    month_tag = dt.strftime("%Y-%m")
    ls_archive_name = f"Last-Session-{month_tag}.md"
    ls_archive_path = ws.archive_dir / ls_archive_name

    archived_count = 0
    kept_count = 0
    ls_archive_out: str | None = None

    if ws.last_session_path.exists():
        existing = ws.last_session_path.read_text(encoding="utf-8")
        preamble, cards = _split_session_cards(existing)
        kept_cards = list(cards[:keep])
        to_archive = list(cards[keep:])

        if max_chars is not None and max_chars > 0:
            while (
                len(kept_cards) > 1
                and len(_render_last_session_text(preamble, kept_cards, len(to_archive), ls_archive_name)) > max_chars
            ):
                to_archive.insert(0, kept_cards.pop())

        archived_count = len(to_archive)
        kept_count = len(kept_cards)

        if to_archive:
            ls_archive_out = str(ls_archive_path)
            if not dry_run:
                ws.archive_dir.mkdir(parents=True, exist_ok=True)
                if not ls_archive_path.exists():
                    ls_archive_path.write_text(f"# Archived Sessions ({month_tag})\n\n", encoding="utf-8")
                with ls_archive_path.open("a", encoding="utf-8") as fh:
                    for _, blk in to_archive:
                        fh.write(blk + "\n\n")

                write_text_atomic(ws.last_session_path, _render_last_session_text(preamble, kept_cards, len(to_archive), ls_archive_name))

    closed_count = 0
    threads_arch_path = ws.archive_dir / f"Threads-{month_tag}.md"
    threads_archive_out: str | None = None

    kept_closed: list[str] = []
    if archive_closed_threads and ws.threads_path.exists():
        threads_text = ws.threads_path.read_text(encoding="utf-8")
        closed_hdr_match = re.search(r"(?m)^##\s+Closed Threads\b.*$", threads_text)
        if closed_hdr_match is not None:
            before_closed = threads_text[: closed_hdr_match.end()]
            after_hdr = threads_text[closed_hdr_match.end() :]
            next_h2 = re.search(r"(?m)^##\s+", after_hdr)
            if next_h2 is not None:
                closed_body = after_hdr[: next_h2.start()]
                tail_after_closed = after_hdr[next_h2.start() :]
            else:
                closed_body = after_hdr
                tail_after_closed = ""

            closed_items, preserved_pointers = _parse_closed_threads_for_archive(closed_body)
            if closed_older_than_days is not None:
                cutoff = dt.date()
                young: list[str] = []
                old: list[str] = []
                for blk in closed_items:
                    m_upd = re.search(r"updated=(\d{4}-\d{2}-\d{2})", blk)
                    age: int | None = None
                    if m_upd:
                        try:
                            age = (cutoff - date.fromisoformat(m_upd.group(1))).days
                        except ValueError:
                            age = None
                    (old if (age is None or age >= closed_older_than_days) else young).append(blk)
                closed_items, kept_closed = old, young
            closed_count = len(closed_items)
            if closed_count > 0:
                threads_archive_out = str(threads_arch_path)
                if not dry_run:
                    ws.archive_dir.mkdir(parents=True, exist_ok=True)
                    if not threads_arch_path.exists():
                        threads_arch_path.write_text(
                            f"# Archived Closed Threads ({month_tag})\n\n",
                            encoding="utf-8",
                        )
                    with threads_arch_path.open("a", encoding="utf-8") as fh:
                        for item_blk in closed_items:
                            fh.write(item_blk.rstrip() + "\n\n")

                    closed_replacement_lines: list[str] = []
                    for blk in kept_closed:
                        closed_replacement_lines.append(blk.rstrip() + "\n")
                    if preserved_pointers:
                        closed_replacement_lines.extend(p.rstrip() for p in preserved_pointers)
                    closed_replacement_lines.append(
                        f"_Archived closed threads to `archive/{threads_arch_path.name}`._"
                    )
                    rebuilt = before_closed.rstrip() + "\n\n" + "\n".join(closed_replacement_lines)
                    if tail_after_closed.strip():
                        rebuilt += "\n\n" + tail_after_closed.strip()
                    write_text_atomic(ws.threads_path, rebuilt.rstrip() + "\n")

    expired_ids: list[str] = []
    if archive_expired:
        from exomind.memory_policy import is_card_expired
        from exomind.onboarding import _is_card_active

        try:
            all_cards = ws.sqlite_store.get_causal_cards(
                dialogue_id=ws.dialogue_id, query_ts_hours=1e12, query_turn_index=10**9
            )
        except Exception:
            all_cards = []
        for c in all_cards:
            if _is_card_active(c) and is_card_expired(c, now_dt=dt):
                expired_ids.append(c.card_id)
                if not dry_run:
                    ws.forget_card(c.card_id, reason="expired", now_dt=dt)

    return {
        "archived_count": archived_count,
        "kept_count": kept_count,
        "dry_run": dry_run,
        "archive_path": ls_archive_out,
        "archived_closed_threads": closed_count,
        "kept_closed_threads": len(kept_closed),
        "threads_archive_path": threads_archive_out,
        "archived_expired_cards": expired_ids,
    }
