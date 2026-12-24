"""UTF-8 Markdown card persistence for human-inspectable MemoryCard storage."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from exomind.locking import write_text_atomic
from exomind.contracts import MemoryCard, MemoryTier, RuleProposition
from exomind.vault_index import resolve_workspace_path

_FRONTMATTER_DELIM = "---"
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_filename(name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", name.strip())
    return cleaned or "unnamed"


def _dialogue_folder(dialogue_id: str) -> str:
    name = _safe_filename(dialogue_id)
    if name in (".", ".."):
        # Percent escapes cannot collide with sanitized names.
        return "%2E" * len(name)
    return name


def card_to_dict(card: MemoryCard) -> dict[str, Any]:
    """Serialize a MemoryCard (including optional RuleProposition) to a JSON-safe dict."""
    rule_dict: dict[str, Any] | None = None
    if card.rule_prop is not None:
        rp = card.rule_prop
        rule_dict = {
            "rule_id": rp.rule_id,
            "entity_key": rp.entity_key,
            "condition": rp.condition,
            "consequence": rp.consequence,
            "mandatory_terms": list(rp.mandatory_terms),
            "forbidden_terms": list(rp.forbidden_terms),
            "polarity": rp.polarity,
            "raw_text": rp.raw_text,
            "omega": float(rp.omega),
            "created_ts_hours": float(rp.created_ts_hours),
            "last_triggered_ts_hours": float(rp.last_triggered_ts_hours),
            "active": bool(rp.active),
            "superseded_by": rp.superseded_by,
            "source_turn_id": rp.source_turn_id,
        }
    return {
        "card_id": card.card_id,
        "dialogue_id": card.dialogue_id,
        "tier": card.tier.value,
        "text": card.text,
        "token_count": int(card.token_count),
        "created_ts_hours": float(card.created_ts_hours),
        "last_access_ts_hours": float(card.last_access_ts_hours),
        "retrieval_count": int(card.retrieval_count),
        "omega": float(card.omega),
        "entities": list(card.entities),
        "concept_roots": list(card.concept_roots),
        "source_turn_ids": list(card.source_turn_ids),
        "rule_prop": rule_dict,
        "metadata": dict(card.metadata),
    }


def card_from_dict(data: dict[str, Any]) -> MemoryCard:
    """Deserialize a MemoryCard from a dict."""
    rule_raw = data.get("rule_prop")
    rule_prop: RuleProposition | None = None
    if rule_raw is not None:
        rule_prop = RuleProposition(
            rule_id=str(rule_raw["rule_id"]),
            entity_key=str(rule_raw["entity_key"]),
            condition=str(rule_raw["condition"]),
            consequence=str(rule_raw["consequence"]),
            mandatory_terms=tuple(rule_raw.get("mandatory_terms", ())),
            forbidden_terms=tuple(rule_raw.get("forbidden_terms", ())),
            polarity=rule_raw["polarity"],
            raw_text=str(rule_raw["raw_text"]),
            omega=float(rule_raw["omega"]),
            created_ts_hours=float(rule_raw["created_ts_hours"]),
            last_triggered_ts_hours=float(rule_raw["last_triggered_ts_hours"]),
            active=bool(rule_raw.get("active", True)),
            superseded_by=rule_raw.get("superseded_by"),
            source_turn_id=str(rule_raw.get("source_turn_id", "")),
        )
    return MemoryCard(
        card_id=str(data["card_id"]),
        dialogue_id=str(data["dialogue_id"]),
        tier=MemoryTier(data["tier"]),
        text=str(data["text"]),
        token_count=int(data["token_count"]),
        created_ts_hours=float(data["created_ts_hours"]),
        last_access_ts_hours=float(data["last_access_ts_hours"]),
        retrieval_count=int(data.get("retrieval_count", 0)),
        omega=float(data.get("omega", 1.0)),
        entities=tuple(data.get("entities", ())),
        concept_roots=tuple(data.get("concept_roots", ())),
        source_turn_ids=tuple(data.get("source_turn_ids", ())),
        rule_prop=rule_prop,
        metadata=dict(data.get("metadata", {})),
    )


class CardIdCollisionError(ValueError):
    """Raised when saving a card would overwrite a DIFFERENT card file that has the same card_id."""


def _same_card_identity(a: MemoryCard, b: MemoryCard) -> bool:
    """Same logical card: identical creation timestamp and tier (text may be hand-edited in place).

    Episodic and semantic count as one tier: up to 0.7.5, recall promoted a card in SQLite but not in its file.
    """
    facts = (MemoryTier.EPISODIC, MemoryTier.SEMANTIC)
    return (a.tier == b.tier or (a.tier in facts and b.tier in facts)) and abs(float(a.created_ts_hours) - float(b.created_ts_hours)) < 1e-6


class MarkdownCardStore:
    """Persists MemoryCard instances as UTF-8 Markdown files with JSON frontmatter.

    With ``guard_card_ids=True`` (product workspaces), :meth:`save_card` refuses to overwrite an existing
    file whose card has the same id but a different identity (tier / created_ts_hours), e.g. a legacy
    ``card_<project>_t<N>`` id minted independently on two machines.
    """

    def __init__(
        self, cards_dir: Path | str, *, guard_card_ids: bool = False, project_root: Path | None = None,
    ) -> None:
        self.cards_dir = Path(cards_dir)
        self.project_root = project_root
        self.cards_dir.mkdir(parents=True, exist_ok=True)
        self.guard_card_ids = guard_card_ids

    def _card_path(self, dialogue_id: str, card_id: str) -> Path:
        return self.cards_dir / _dialogue_folder(dialogue_id) / f"{_safe_filename(card_id)}.md"

    def save_card(self, card: MemoryCard) -> Path:
        path = self._card_path(card.dialogue_id, card.card_id)
        self._resolve_path(path)
        if self.guard_card_ids and path.exists():
            try:
                existing = self.load_path(path)
            except Exception:
                existing = None  # unreadable file: allow repair
            if existing is not None and not _same_card_identity(existing, card):
                raise CardIdCollisionError(
                    f"Refusing to overwrite {path.name}: it holds a different card with the same id "
                    f"({existing.text[:60]!r} vs {card.text[:60]!r}). Run `exomind sync` to re-key it."
                )
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = card_to_dict(card)
        body = meta.pop("text")
        header = json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True)
        content = f"{_FRONTMATTER_DELIM}\n{header}\n{_FRONTMATTER_DELIM}\n\n{body}\n"
        write_text_atomic(path, content)
        return path

    def _resolve_path(self, path: Path) -> Path:
        if self.project_root is None:
            return path
        target = resolve_workspace_path(path, self.project_root)
        if target is None:
            raise ValueError(f"Refusing card path outside the project or .exomind: {path}")
        return target

    def load_path(self, path: Path) -> MemoryCard:
        raw = self._resolve_path(path).read_text(encoding="utf-8")
        if not raw.startswith(f"{_FRONTMATTER_DELIM}\n"):
            raise ValueError(f"Invalid Markdown card frontmatter in {path}")
        parts = raw.split(f"\n{_FRONTMATTER_DELIM}\n", maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"Unterminated frontmatter in {path}")
        header_str = parts[0][len(_FRONTMATTER_DELIM) + 1 :]
        body = parts[1].lstrip("\n")
        if body.endswith("\n"):
            body = body[:-1]
        data = json.loads(header_str)
        data["text"] = body
        return card_from_dict(data)

    def load_card(self, dialogue_id: str, card_id: str) -> MemoryCard | None:
        path = self._card_path(dialogue_id, card_id)
        if not path.exists():
            return None
        return self.load_path(path)

    def load_dialogue_cards(self, dialogue_id: str) -> list[MemoryCard]:
        cards = [self.load_path(p) for p in self.list_card_paths(dialogue_id)]
        cards.sort(key=lambda c: (c.created_ts_hours, c.card_id))
        return cards

    def delete_card(self, dialogue_id: str, card_id: str) -> bool:
        path = self._card_path(dialogue_id, card_id)
        self._resolve_path(path)
        if path.exists():
            path.unlink()
            return True
        return False

    def list_card_paths(self, dialogue_id: str | None = None) -> list[Path]:
        self._resolve_path(self.cards_dir)
        folders = (self.cards_dir / _dialogue_folder(dialogue_id),) if dialogue_id is not None else self.cards_dir.glob("*")
        if self.project_root is None:
            return sorted(path for folder in folders for path in folder.glob("*.md"))
        return sorted(
            path for folder in folders if resolve_workspace_path(folder, self.project_root) is not None
            for path in folder.glob("*.md") if resolve_workspace_path(path, self.project_root) is not None
        )
