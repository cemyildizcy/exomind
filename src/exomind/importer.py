"""First-60-second PLG auto-importer for existing AI instruction files (`exomind import`).

Scans project instruction files (`CLAUDE.md`, `AGENTS.md`, `.cursorrules`,
`.cursor/rules/*.mdc`, `.windsurfrules`, `.clinerules`,
`.github/copilot-instructions.md`), strips YAML frontmatter and ExoMind's own
managed hook blocks, classifies constraint statements as pinned `RULE` cards
(respecting the workspace's configured rule lane, `profile.rule_lane_tokens`, default
unlimited; status-shaped text is kept out of the rule tier by the rule-shape lint) and substantive context bullets as
`SEMANTIC` cards, deduplicates idempotently against active workspace cards, and
estimates per-turn token savings vs. ExoMind's `<=1,000`-token budgeted recall.

An instruction file does not say when a line was written, so an import never replaces a stored memory: contradictions
are returned in `conflicts` for the user to decide, and a line that was already superseded is not brought back.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Sequence

from exomind.contracts import MemoryTier
from exomind.tokenization import TiktokenCounter
from exomind.memory_policy import lint_rule_text, resolve_rule_lane_tokens
from exomind.onboarding import ExoMindWorkspace, _card_raw_rule_text
from exomind.vault_index import resolve_file_in_root

STANDARD_INSTRUCTION_FILES: tuple[str, ...] = (
    "CLAUDE.md",
    "AGENTS.md",
    ".cursorrules",
    ".windsurfrules",
    ".clinerules",
    ".github/copilot-instructions.md",
)

#: Deprecated alias: the importer now follows ``profile.rule_lane_tokens`` (``None`` = unlimited).
DEFAULT_RULE_TOKEN_CAP: int | None = None
DEFAULT_RECALL_BUDGET: int = 1000
MIN_ITEM_CHARS: int = 15

_YAML_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n.*?\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_EXOMIND_HOOKS_BLOCK_RE = re.compile(
    r"<!--\s*exomind:hooks:start\s*-->.*?<!--\s*exomind:hooks:end\s*-->",
    re.IGNORECASE | re.DOTALL,
)
_FENCED_CODE_BLOCK_RE = re.compile(r"^[ \t]*```.*?^[ \t]*```[ \t]*$", re.MULTILINE | re.DOTALL)
_BULLET_LINE_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+(?:\[[ xX]\][ \t]+)?(.+?)[ \t]*$")
_CONSTRAINT_KEYWORD_RE = re.compile(
    r"(?:\b(?:always|never|must|do\s+not|don['’]t|forbid\w*|strictly|asla|her\s+zaman|kullanma\w*|zorunlu\w*)\b)",
    re.IGNORECASE,
)


def discover_instruction_files(base_dir: Path | str) -> list[Path]:
    """Return existing project instruction files in deterministic order."""
    root = Path(base_dir).resolve()
    found: list[Path] = []
    seen: set[Path] = set()

    for rel in STANDARD_INSTRUCTION_FILES:
        cand = root / rel
        resolved = resolve_file_in_root(cand, root)
        if resolved is not None and resolved not in seen:
            seen.add(resolved)
            found.append(cand)

    cursor_rules_dir = root / ".cursor" / "rules"
    if cursor_rules_dir.is_dir():
        for mdc in sorted(cursor_rules_dir.glob("*.mdc"), key=lambda p: p.name.lower()):
            resolved = resolve_file_in_root(mdc, root)
            if resolved is not None and resolved not in seen:
                seen.add(resolved)
                found.append(mdc)

    return found


def strip_frontmatter_and_exomind_hooks(text: str) -> str:
    """Strip YAML frontmatter and any `<!-- exomind:hooks:start -->...<!-- exomind:hooks:end -->` blocks."""
    cleaned = _YAML_FRONTMATTER_RE.sub("", text, count=1)
    cleaned = _EXOMIND_HOOKS_BLOCK_RE.sub("", cleaned)
    return cleaned


def extract_instruction_items(text: str, *, min_chars: int = MIN_ITEM_CHARS) -> list[str]:
    """Extract substantive bullet and numbered list items from stripped instruction text."""
    stripped = strip_frontmatter_and_exomind_hooks(text)
    stripped = _FENCED_CODE_BLOCK_RE.sub("", stripped)

    items: list[str] = []
    for raw_line in stripped.splitlines():
        m = _BULLET_LINE_RE.match(raw_line)
        if not m:
            continue
        item = re.sub(r"\s+", " ", m.group(1)).strip()
        if not item:
            continue
        # Ignore heading-only or divider-like fragments
        if item.startswith("#") or set(item) <= {"-", "*", "_", "=", " "}:
            continue
        if len(item) < min_chars:
            continue
        items.append(item)
    return items


def is_constraint_item(text: str) -> bool:
    """Return True if ``text`` has an EN/TR normative keyword AND passes the rule-shape lint.

    Long, multi-sentence, or status-like items (dates, versions, PASS, bullet lists) are imported as
    SEMANTIC context instead of pinned rules.
    """
    return bool(_CONSTRAINT_KEYWORD_RE.search(text)) and lint_rule_text(text).ok


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def _card_plain_text(card: Any) -> str:
    if card.tier == MemoryTier.RULE:
        return _card_raw_rule_text(card)
    txt = str(card.text).strip()
    speaker = str(card.metadata.get("speaker", "")).strip()
    if speaker and txt.lower().startswith(f"{speaker.lower()}:"):
        return txt.split(":", 1)[1].strip()
    if ":" in txt:
        prefix, rest = txt.split(":", 1)
        if len(prefix.strip()) <= 24 and " " not in prefix.strip():
            return rest.strip()
    return txt


def _resolve_explicit_file(path: Path, root: Path) -> Path | None:
    """Accept a file the user named outside ``root``; a path inside it must not lead out through a symlink."""
    absolute = Path(os.path.abspath(path))
    lexical_root = Path(os.path.abspath(root))
    resolved_root = root.resolve()
    if absolute.is_relative_to(lexical_root) or absolute.is_relative_to(resolved_root):
        return resolve_file_in_root(path, resolved_root)
    return path.resolve() if path.is_file() else None


def import_existing_rules(
    ws: ExoMindWorkspace,
    *,
    base_dir: Path | str | None = None,
    files: Sequence[Path | str] | None = None,
    dry_run: bool = False,
    rule_token_cap: int | None = None,
    recall_budget: int = DEFAULT_RECALL_BUDGET,
) -> dict[str, Any]:
    """Scan existing agent instruction files and import rules + context into ``ws`` idempotently.

    ``rule_token_cap=None`` follows the workspace rule lane (``profile.rule_lane_tokens``; None = unlimited).
    """
    if rule_token_cap is None:
        rule_token_cap = resolve_rule_lane_tokens(ws.profile)
    base = Path(base_dir) if base_dir is not None else ws.project_root
    root = base.resolve()
    counter = TiktokenCounter()

    target_files: list[Path] = []
    missing_files: list[str] = []
    if files:
        seen_paths: set[Path] = set()
        for raw_p in files:
            p = Path(raw_p)
            if not p.is_absolute():
                p = root / p
            res_p = _resolve_explicit_file(p, base)
            if res_p is None:
                missing_files.append(str(raw_p))
                continue
            if res_p not in seen_paths:
                seen_paths.add(res_p)
                target_files.append(p)
    else:
        target_files = discover_instruction_files(root)

    active_cards = ws.list_cards(include_inactive=False)
    existing_norm: set[str] = {_normalize_for_dedup(_card_plain_text(c)) for c in active_cards}
    existing_rule_tokens = sum(
        counter.count_tokens(f"- {_card_raw_rule_text(c)}")
        for c in active_cards
        if c.tier == MemoryTier.RULE
    )

    replaced_norm: set[str] = {
        _normalize_for_dedup(_card_plain_text(c))
        for c in ws.list_cards(include_inactive=True)
        if (c.rule_prop is not None and c.rule_prop.superseded_by)
        or str(c.metadata.get("archived_reason") or "").startswith("superseded_by:")
    } - existing_norm

    raw_tokens_total = 0
    scanned_labels: list[str] = []
    candidates: list[tuple[str, str]] = []  # (item_text, source_label)

    for fp in target_files:
        resolved = _resolve_explicit_file(fp, base) if files else resolve_file_in_root(fp, root)
        if resolved is None:
            continue
        raw_text = resolved.read_text(encoding="utf-8", errors="replace")
        # Exclude ExoMind's own managed hook section from both raw token count and extraction
        user_only_text = _EXOMIND_HOOKS_BLOCK_RE.sub("", raw_text)
        raw_tokens_total += counter.count_tokens(user_only_text)
        label = resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else resolved.name
        scanned_labels.append(label)
        for item in extract_instruction_items(raw_text):
            candidates.append((item, label))

    rules_imported: list[dict[str, Any]] = []
    context_imported: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    skipped_duplicates = 0
    skipped_replaced = 0
    rule_cap_demoted = 0
    seen_this_run: set[str] = set()
    running_rule_tokens = existing_rule_tokens

    for item_text, src_label in candidates:
        norm = _normalize_for_dedup(item_text)
        if not norm or norm in existing_norm or norm in seen_this_run:
            skipped_duplicates += 1
            continue
        seen_this_run.add(norm)
        if norm in replaced_norm:
            skipped_replaced += 1
            continue

        wants_rule = is_constraint_item(item_text)
        item_tok = counter.count_tokens(f"- {item_text}")
        as_rule = False
        if wants_rule:
            if rule_token_cap is None or running_rule_tokens + item_tok <= rule_token_cap:
                as_rule = True
                running_rule_tokens += item_tok
            else:
                rule_cap_demoted += 1
                as_rule = False

        if dry_run:
            entry = {
                "card_id": None,
                "tier": "rule" if as_rule else "semantic",
                "tokens": item_tok,
                "source": f"import:{src_label}",
                "text": item_text,
            }
        else:
            if as_rule:
                card = ws.remember(
                    item_text,
                    speaker="user",
                    force_rule=True,
                    auto_supersede=False,
                    source=f"import:{src_label}",
                )
            else:
                card = ws.remember(
                    item_text,
                    speaker="user",
                    force_semantic=True,
                    auto_supersede=False,
                    source=f"import:{src_label}",
                )
            clash_ids = [
                *card.metadata.get("conflict_warning_card_ids", []),
                *card.metadata.get("possible_conflict_card_ids", []),
            ]
            for other_id in clash_ids:
                other = ws.sqlite_store.get_card(other_id)
                if other is not None:
                    conflicts.append(
                        {
                            "card_id": card.card_id,
                            "text": item_text,
                            "source": f"import:{src_label}",
                            "existing_card_id": other_id,
                            "existing_text": _card_plain_text(other),
                        }
                    )
            entry = {
                "card_id": card.card_id,
                "tier": card.tier.value,
                "tokens": card.token_count,
                "source": f"import:{src_label}",
                "text": item_text,
            }

        if as_rule:
            rules_imported.append(entry)
        else:
            context_imported.append(entry)

    if raw_tokens_total > recall_budget:
        est_savings_pct = round((1.0 - (recall_budget / raw_tokens_total)) * 100.0, 1)
    else:
        est_savings_pct = 0.0

    return {
        "project": ws.dialogue_id,
        "dry_run": bool(dry_run),
        "files_scanned": scanned_labels,
        "files_scanned_count": len(scanned_labels),
        "missing_files": missing_files,
        "rules_pinned": len(rules_imported),
        "context_cards_indexed": len(context_imported),
        "skipped_duplicates": skipped_duplicates,
        "skipped_replaced": skipped_replaced,
        "conflicts": conflicts,
        "rule_cap_demoted": rule_cap_demoted,
        "rule_tokens_used": running_rule_tokens,
        "rule_token_cap": rule_token_cap,
        "raw_file_tokens": raw_tokens_total,
        "recall_budget_tokens": recall_budget,
        "estimated_savings_pct": est_savings_pct,
        "imported_rules": rules_imported,
        "imported_context": context_imported,
    }
