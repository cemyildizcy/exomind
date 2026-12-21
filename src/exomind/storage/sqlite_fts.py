"""SQLite + FTS5 card store enforcing strict causal filtering (created_ts_hours < query_ts_hours AND turn_index < query.turn_index)."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Sequence

from exomind.contracts import MemoryCard, MemoryTier
from exomind.storage.markdown_cards import card_from_dict, card_to_dict

_TURN_IDX_RE = re.compile(r"(?:^|[_:\-])t(?:urn)?[_:\-]?(\d+)$", re.IGNORECASE)
_FTS_TOKEN_RE = re.compile(r"[^\w\u00c0-\u024f\u011e\u011f\u0130\u0131\u015e\u015f]+", re.UNICODE)


def infer_card_turn_index(card: MemoryCard, explicit_turn_index: int | None = None) -> int:
    """Resolve the causal turn_index for a MemoryCard."""
    if explicit_turn_index is not None:
        return int(explicit_turn_index)
    if "turn_index" in card.metadata and card.metadata["turn_index"] is not None:
        return int(card.metadata["turn_index"])
    if "max_turn_index" in card.metadata and card.metadata["max_turn_index"] is not None:
        return int(card.metadata["max_turn_index"])
    parsed: list[int] = []
    for tid in card.source_turn_ids:
        m = _TURN_IDX_RE.search(tid)
        if m:
            parsed.append(int(m.group(1)))
    if parsed:
        return max(parsed)
    return -1


def _build_fts_query(query_text: str) -> str:
    from exomind.vault_index import fold_turkish_ascii

    tokens = [t for t in _FTS_TOKEN_RE.split(query_text.strip()) if len(t) >= 2]
    if not tokens:
        return ""
    expanded: list[str] = []
    for tok in tokens:
        expanded.append(tok)
        folded = fold_turkish_ascii(tok)
        if len(folded) >= 2 and folded != tok.lower():
            expanded.append(folded)
    unique = list(dict.fromkeys(expanded))[:48]
    return " OR ".join(f'"{tok}"' for tok in unique)


class CorruptIndexError(ValueError):
    """``memory.sqlite`` is damaged. It is a rebuildable index, so no memory is lost."""


def is_corruption_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return isinstance(exc, sqlite3.DatabaseError) and ("not a database" in msg or "malformed" in msg)


def describe_database_error(exc: BaseException, name: str = "memory.sqlite") -> str:
    """One-line, actionable text for a SQLite error."""
    if is_corruption_error(exc):
        return (
            f"The search index {name} is damaged ({exc}). Your memories are safe in the Markdown files. "
            "Run `exomind doctor --fix` to rebuild the index."
        )
    return f"The search index {name} could not be used: {exc}"


class SQLiteFTSStore:
    """SQLite + FTS5 persistent store with strict causal visibility enforcement."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._init_db()
        except sqlite3.DatabaseError as exc:
            if is_corruption_error(exc):
                raise CorruptIndexError(describe_database_error(exc, self.db_path.name)) from exc
            raise

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cards (
                    card_id TEXT PRIMARY KEY,
                    dialogue_id TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    text TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    created_ts_hours REAL NOT NULL,
                    last_access_ts_hours REAL NOT NULL,
                    retrieval_count INTEGER NOT NULL,
                    omega REAL NOT NULL,
                    turn_index INTEGER NOT NULL,
                    active_rule INTEGER NOT NULL,
                    rule_id TEXT,
                    card_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_cards_causal
                ON cards (dialogue_id, created_ts_hours, turn_index, tier)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_cards_rule_id
                ON cards (rule_id)
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS cards_fts
                USING fts5(
                    card_id UNINDEXED,
                    dialogue_id UNINDEXED,
                    text,
                    entities,
                    concept_roots,
                    tokenize='unicode61'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vault_docs (
                    doc_path TEXT PRIMARY KEY,
                    dialogue_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    headings TEXT NOT NULL,
                    body_preview TEXT NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    size_bytes INTEGER NOT NULL
                )
                """
            )
            # v0.7.0+: tiny key/value table (vault sync TTL across hook processes). Additive and ignored by
            # older ExoMind versions sharing the same memory.sqlite.
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS exomind_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_vault_docs_dlg
                ON vault_docs (dialogue_id)
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS vault_docs_fts
                USING fts5(
                    doc_path UNINDEXED,
                    dialogue_id UNINDEXED,
                    title,
                    headings,
                    body,
                    folded_text,
                    tokenize='unicode61 remove_diacritics 2'
                )
                """
            )
            conn.commit()

    def get_meta(self, key: str) -> str | None:
        """Read a value from the ``exomind_meta`` key/value table (``None`` when absent)."""
        try:
            with closing(self._connect()) as conn:
                row = conn.execute("SELECT value FROM exomind_meta WHERE key = ?", (key,)).fetchone()
        except sqlite3.Error:
            return None
        return str(row["value"]) if row is not None else None

    def set_meta(self, values: dict[str, str]) -> None:
        """Upsert one or more ``exomind_meta`` entries in a single transaction (fail-open on locked DB)."""
        if not values:
            return
        try:
            with closing(self._connect()) as conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO exomind_meta (key, value) VALUES (?, ?)",
                    [(k, str(v)) for k, v in values.items()],
                )
                conn.commit()
        except sqlite3.Error:
            pass

    def upsert_card(self, card: MemoryCard, turn_index: int | None = None) -> int:
        resolved_turn_idx = infer_card_turn_index(card, explicit_turn_index=turn_index)
        if "turn_index" not in card.metadata and resolved_turn_idx >= 0:
            card.metadata["turn_index"] = resolved_turn_idx
        active_rule = 1 if (card.rule_prop is not None and card.rule_prop.active) else 0
        rule_id = card.rule_prop.rule_id if card.rule_prop is not None else None
        payload = json.dumps(card_to_dict(card), ensure_ascii=False)
        entities_str = " ".join(card.entities)
        roots_str = " ".join(card.concept_roots)

        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO cards (
                    card_id, dialogue_id, tier, text, token_count,
                    created_ts_hours, last_access_ts_hours, retrieval_count,
                    omega, turn_index, active_rule, rule_id, card_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    card.card_id,
                    card.dialogue_id,
                    card.tier.value,
                    card.text,
                    int(card.token_count),
                    float(card.created_ts_hours),
                    float(card.last_access_ts_hours),
                    int(card.retrieval_count),
                    float(card.omega),
                    resolved_turn_idx,
                    active_rule,
                    rule_id,
                    payload,
                ),
            )
            conn.execute("DELETE FROM cards_fts WHERE card_id = ?", (card.card_id,))
            conn.execute(
                """
                INSERT INTO cards_fts (card_id, dialogue_id, text, entities, concept_roots)
                VALUES (?, ?, ?, ?, ?)
                """,
                (card.card_id, card.dialogue_id, card.text, entities_str, roots_str),
            )
            conn.commit()
        return resolved_turn_idx

    def upsert_cards(self, cards: Sequence[MemoryCard]) -> None:
        for card in cards:
            self.upsert_card(card)

    def get_card(self, card_id: str) -> MemoryCard | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT card_json FROM cards WHERE card_id = ?",
                (card_id,),
            ).fetchone()
        if row is None:
            return None
        return card_from_dict(json.loads(row["card_json"]))

    def get_card_by_id_or_rule_id(self, identifier: str) -> MemoryCard | None:
        """Look up a card by exact ``card_id`` or ``rule_id``."""
        cleaned = identifier.strip()
        if not cleaned:
            return None
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT card_json FROM cards WHERE card_id = ? OR rule_id = ? LIMIT 1",
                (cleaned, cleaned),
            ).fetchone()
        if row is None:
            return None
        return card_from_dict(json.loads(row["card_json"]))

    def rebuild_fts(self, dialogue_id: str | None = None) -> int:
        """Rebuild FTS5 rows from the authoritative ``cards`` table."""
        with closing(self._connect()) as conn:
            if dialogue_id is None:
                rows = conn.execute("SELECT card_json FROM cards").fetchall()
                conn.execute("DELETE FROM cards_fts")
            else:
                rows = conn.execute(
                    "SELECT card_json FROM cards WHERE dialogue_id = ?",
                    (dialogue_id,),
                ).fetchall()
                conn.execute("DELETE FROM cards_fts WHERE dialogue_id = ?", (dialogue_id,))
            rebuilt = 0
            for row in rows:
                card = card_from_dict(json.loads(row["card_json"]))
                conn.execute(
                    """
                    INSERT INTO cards_fts (card_id, dialogue_id, text, entities, concept_roots)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        card.card_id,
                        card.dialogue_id,
                        card.text,
                        " ".join(card.entities),
                        " ".join(card.concept_roots),
                    ),
                )
                rebuilt += 1
            conn.commit()
        return rebuilt

    def get_causal_cards(
        self,
        dialogue_id: str,
        query_ts_hours: float,
        query_turn_index: int,
        tiers: Sequence[MemoryTier] | None = None,
        active_rules_only: bool = False,
    ) -> list[MemoryCard]:
        """Return cards strictly satisfying created_ts_hours < query_ts_hours AND turn_index < query_turn_index."""
        clauses = [
            "dialogue_id = ?",
            "created_ts_hours < ?",
            "turn_index < ?",
        ]
        params: list[object] = [dialogue_id, float(query_ts_hours), int(query_turn_index)]
        if tiers:
            placeholders = ",".join("?" for _ in tiers)
            clauses.append(f"tier IN ({placeholders})")
            params.extend(t.value for t in tiers)
        if active_rules_only:
            clauses.append("active_rule = 1")

        sql = f"""
            SELECT card_json FROM cards
            WHERE {' AND '.join(clauses)}
            ORDER BY created_ts_hours ASC, turn_index ASC, card_id ASC
        """
        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [card_from_dict(json.loads(r["card_json"])) for r in rows]

    def search_fts(
        self,
        dialogue_id: str,
        query_text: str,
        query_ts_hours: float,
        query_turn_index: int,
        limit: int = 20,
        tiers: Sequence[MemoryTier] | None = None,
    ) -> list[tuple[MemoryCard, float]]:
        """BM25 lexical search strictly filtered by causal timestamp and turn_index."""
        fts_query = _build_fts_query(query_text)
        if not fts_query:
            return []
        clauses = [
            "c.dialogue_id = ?",
            "c.created_ts_hours < ?",
            "c.turn_index < ?",
            "cards_fts MATCH ?",
        ]
        params: list[object] = [
            dialogue_id,
            float(query_ts_hours),
            int(query_turn_index),
            fts_query,
        ]
        if tiers:
            placeholders = ",".join("?" for _ in tiers)
            clauses.append(f"c.tier IN ({placeholders})")
            params.extend(t.value for t in tiers)
        params.append(int(limit))

        sql = f"""
            SELECT c.card_json, -bm25(cards_fts) AS score
            FROM cards_fts
            JOIN cards c ON c.card_id = cards_fts.card_id
            WHERE {' AND '.join(clauses)}
            ORDER BY score DESC, c.created_ts_hours DESC
            LIMIT ?
        """
        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [(card_from_dict(json.loads(r["card_json"])), float(r["score"])) for r in rows]

    def update_access(self, card_id: str, access_ts_hours: float) -> None:
        card = self.get_card(card_id)
        if card is None:
            return
        card.retrieval_count += 1
        card.last_access_ts_hours = float(access_ts_hours)
        self.upsert_card(card)

    def deactivate_rule(self, rule_id: str, superseded_by: str | None = None) -> int:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT card_json FROM cards WHERE rule_id = ?",
                (rule_id,),
            ).fetchall()
        updated = 0
        for row in rows:
            card = card_from_dict(json.loads(row["card_json"]))
            if card.rule_prop is not None:
                card.rule_prop.active = False
                card.rule_prop.superseded_by = superseded_by
                self.upsert_card(card)
                updated += 1
        return updated

    def count(self, dialogue_id: str | None = None) -> int:
        with closing(self._connect()) as conn:
            if dialogue_id is None:
                row = conn.execute("SELECT COUNT(*) FROM cards").fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) FROM cards WHERE dialogue_id = ?",
                    (dialogue_id,),
                ).fetchone()
        return int(row[0]) if row else 0
