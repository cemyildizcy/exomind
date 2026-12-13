"""Companion continuity layer: Last-Session cards, in-place Threads, daily logs, receipts, knowledge, and compaction."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from exomind.onboarding import ExoMindWorkspace, slugify_project

_SESSION_HEADING_RE = re.compile(
    r"^##\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s+·\s+(.+?)\s+·\s+([A-Za-z0-9_.-]{3,64})\s*$"
)
_ARCHIVED_FOOTER_RE = re.compile(
    r"\n*_Archived \d+ older session card\(s\) to `[^`]+`\._\s*$",
    re.MULTILINE,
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
    first_clause = re.split(r"[.\r\n!?]+", (summary or "").strip(), maxsplit=1)[0].strip()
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
    ws.last_session_path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return {
        "session_id": sid_norm,
        "heading": f"## {ts_str} · {clean_tag} · {sid_norm}",
        "action": "updated" if updated else "inserted",
        "total_cards": len(new_cards),
    }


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
    """Update an existing thread in-place in Threads.md or insert/move it under Open/Closed Threads."""
    dt = _now(now_dt)
    clean_title = title.strip()
    if not clean_title:
        raise ValueError("Thread title cannot be empty.")

    existing = (
        ws.threads_path.read_text(encoding="utf-8")
        if ws.threads_path.exists()
        else "# Threads\n\n## Open Threads\n\n## Closed Threads\n"
    )
    existing = re.sub(r"\n*_(?:Henüz açık konu yok\.|No open threads yet\.)_\s*", "\n\n", existing)

    entry_lines = [f"### {clean_title}"]
    meta_bits = [f"status={status}", f"updated={dt.strftime('%Y-%m-%d')}"]
    if owner.strip():
        meta_bits.append(f"owner={owner.strip()}")
    entry_lines.append(f"- **Meta:** {', '.join(meta_bits)}")
    if body.strip():
        entry_lines.append(f"- **State:** {body.strip()}")
    if next_step.strip():
        entry_lines.append(f"- **Next:** {next_step.strip()}")
    new_block = "\n".join(entry_lines)

    pattern = re.compile(
        rf"(?ms)^###\s+{re.escape(clean_title)}\s*$.*?(?=^##\s+|^###\s+|\Z)"
    )
    section_header = "## Closed Threads" if status.lower() == "closed" else "## Open Threads"

    if pattern.search(existing):
        if status.lower() == "closed":
            # Move thread from Open Threads to Closed Threads cleanly
            stripped = pattern.sub("", existing, count=1)
            stripped = re.sub(r"\n{3,}", "\n\n", stripped).rstrip()
            if section_header in stripped:
                replaced = stripped.replace(section_header, f"{section_header}\n\n{new_block}", 1)
            else:
                replaced = stripped + f"\n\n{section_header}\n\n{new_block}"
        else:
            replaced = pattern.sub(new_block + "\n\n", existing, count=1)
        replaced = re.sub(r"\n{3,}", "\n\n", replaced).rstrip() + "\n"
        ws.threads_path.write_text(replaced, encoding="utf-8")
        return {"title": clean_title, "status": status, "action": "updated"}

    if section_header in existing:
        replaced = existing.replace(section_header, f"{section_header}\n\n{new_block}\n", 1)
    else:
        replaced = existing.rstrip() + f"\n\n{section_header}\n\n{new_block}"
    replaced = re.sub(r"\n{3,}", "\n\n", replaced).rstrip() + "\n"
    ws.threads_path.write_text(replaced, encoding="utf-8")
    return {"title": clean_title, "status": status, "action": "inserted"}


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


def append_journal_entry(
    ws: ExoMindWorkspace,
    entry: str,
    *,
    now_dt: datetime | None = None,
) -> Path:
    """Append a dated milestone line to `Journal.md`."""
    dt = _now(now_dt)
    if not ws.journal_path.exists():
        ws.journal_path.write_text("# Milestone Journal\n\n", encoding="utf-8")
    with ws.journal_path.open("a", encoding="utf-8") as fh:
        fh.write(f"- **{dt.strftime('%Y-%m-%d')}:** {entry.strip()}\n")
    return ws.journal_path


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
    concept_path.write_text("\n".join(lines), encoding="utf-8")

    idx_text = ws.knowledge_index_path.read_text(encoding="utf-8") if ws.knowledge_index_path.exists() else "# Knowledge Index\n\n"
    link_token = f"concepts/{slug}.md"
    one_liner = f"- [{concept_name.strip()}]({link_token}) — {summary.strip().splitlines()[0][:120]}"
    if link_token in idx_text:
        idx_text = re.sub(rf"(?m)^- .*?{re.escape(link_token)}.*$", one_liner, idx_text)
    else:
        idx_text = idx_text.rstrip() + "\n" + one_liner + "\n"
    ws.knowledge_index_path.write_text(idx_text, encoding="utf-8")
    return concept_path


def record_receipt(
    ws: ExoMindWorkspace,
    summary: str,
    *,
    files: Sequence[str] = (),
    decisions: Sequence[str] = (),
    session_id: str | None = None,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Write a source-linked work receipt into `receipts/` and return its metadata."""
    dt = _now(now_dt)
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


def compact_workspace(
    ws: ExoMindWorkspace,
    *,
    keep: int = 5,
    dry_run: bool = False,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Archive older Last-Session.md cards into `archive/` without deleting any text."""
    if keep < 1:
        raise ValueError(f"keep must be >= 1, got {keep}")
    if not ws.last_session_path.exists():
        return {"archived_count": 0, "kept_count": 0, "dry_run": dry_run, "archive_path": None}

    existing = ws.last_session_path.read_text(encoding="utf-8")
    preamble, cards = _split_session_cards(existing)
    if len(cards) <= keep:
        return {
            "archived_count": 0,
            "kept_count": len(cards),
            "dry_run": dry_run,
            "archive_path": None,
        }

    kept_cards = cards[:keep]
    to_archive = cards[keep:]
    dt = _now(now_dt)
    archive_path = ws.archive_dir / f"Last-Session-{dt.strftime('%Y-%m')}.md"

    if not dry_run:
        ws.archive_dir.mkdir(parents=True, exist_ok=True)
        if not archive_path.exists():
            archive_path.write_text(f"# Archived Sessions ({dt.strftime('%Y-%m')})\n\n", encoding="utf-8")
        with archive_path.open("a", encoding="utf-8") as fh:
            for _, blk in to_archive:
                fh.write(blk + "\n\n")

        parts = [preamble] if preamble else []
        parts.extend(blk for _, blk in kept_cards)
        parts.append(f"_Archived {len(to_archive)} older session card(s) to `archive/{archive_path.name}`._")
        ws.last_session_path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")

    return {
        "archived_count": len(to_archive),
        "kept_count": len(kept_cards),
        "dry_run": dry_run,
        "archive_path": str(archive_path),
    }
