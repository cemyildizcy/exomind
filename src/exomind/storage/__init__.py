"""Storage layer: Markdown cards, SQLite FTS5 with causal filtering, and FAISS HNSW index."""

from __future__ import annotations

from typing import Any

from exomind.storage.markdown_cards import MarkdownCardStore
from exomind.storage.sqlite_fts import SQLiteFTSStore


def __getattr__(name: str) -> Any:
    if name == "CausalHNSWIndex":
        from exomind.storage.hnsw_index import CausalHNSWIndex

        return CausalHNSWIndex
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MarkdownCardStore",
    "SQLiteFTSStore",
    "CausalHNSWIndex",
]
