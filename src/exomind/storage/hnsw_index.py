"""FAISS IndexHNSWFlat (inner-product / cosine over L2-normalized vectors) with strict causal ID filtering.

Falls back to exact NumPy inner-product search when ``faiss-cpu`` is not installed
(lean core installation without ``exomind[dense]``).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from exomind.contracts import MemoryCard, MemoryTier
from exomind.embeddings.bge_m3 import l2_normalize
from exomind.storage.sqlite_fts import infer_card_turn_index


def _try_import_faiss() -> Any:
    try:
        import faiss

        return faiss
    except Exception:
        return None


@dataclass
class _IndexedEntry:
    faiss_id: int
    card_id: str
    dialogue_id: str
    tier: str
    created_ts_hours: float
    turn_index: int


class CausalHNSWIndex:
    """HNSW inner-product index with strict causal visibility filtering."""

    def __init__(
        self,
        dim: int,
        m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
    ) -> None:
        self.dim = int(dim)
        self.m = int(m)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)

        self._faiss = _try_import_faiss()
        self._vectors: list[np.ndarray] = []
        if self._faiss is not None:
            self._index: Any = self._faiss.IndexHNSWFlat(
                self.dim, self.m, self._faiss.METRIC_INNER_PRODUCT
            )
            self._index.hnsw.efConstruction = self.ef_construction
            self._index.hnsw.efSearch = self.ef_search
        else:
            self._index = None

        self._entries: list[_IndexedEntry] = []
        self._card_to_latest_fid: dict[str, int] = {}

    @property
    def ntotal(self) -> int:
        if self._index is not None:
            return int(self._index.ntotal)
        return len(self._entries)

    def add_cards(
        self,
        cards: Sequence[MemoryCard],
        vectors: np.ndarray,
        turn_indices: Sequence[int] | None = None,
    ) -> None:
        if not cards:
            return
        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        if vecs.shape[0] != len(cards):
            raise ValueError(f"Card count ({len(cards)}) != vector count ({vecs.shape[0]})")
        if vecs.shape[1] != self.dim:
            raise ValueError(f"Vector dim ({vecs.shape[1]}) != index dim ({self.dim})")

        norm_vecs = np.ascontiguousarray(l2_normalize(vecs), dtype=np.float32)
        start_fid = len(self._entries)
        if self._index is not None:
            self._index.add(norm_vecs)
        else:
            self._vectors.append(norm_vecs)

        for i, card in enumerate(cards):
            fid = start_fid + i
            explicit_tidx = turn_indices[i] if turn_indices is not None else None
            tidx = infer_card_turn_index(card, explicit_turn_index=explicit_tidx)
            entry = _IndexedEntry(
                faiss_id=fid,
                card_id=card.card_id,
                dialogue_id=card.dialogue_id,
                tier=card.tier.value,
                created_ts_hours=float(card.created_ts_hours),
                turn_index=tidx,
            )
            self._entries.append(entry)
            self._card_to_latest_fid[card.card_id] = fid

    def _eligible_faiss_ids(
        self,
        dialogue_id: str,
        query_ts_hours: float,
        query_turn_index: int,
        tiers: Iterable[MemoryTier] | None = None,
        allowed_card_ids: set[str] | None = None,
    ) -> list[int]:
        allowed_tiers = {t.value for t in tiers} if tiers is not None else None
        eligible: list[int] = []
        for card_id, fid in self._card_to_latest_fid.items():
            if allowed_card_ids is not None and card_id not in allowed_card_ids:
                continue
            entry = self._entries[fid]
            if entry.dialogue_id != dialogue_id:
                continue
            if not (entry.created_ts_hours < query_ts_hours and entry.turn_index < query_turn_index):
                continue
            if allowed_tiers is not None and entry.tier not in allowed_tiers:
                continue
            eligible.append(fid)
        return eligible

    def search_causal(
        self,
        query_vector: np.ndarray,
        dialogue_id: str,
        query_ts_hours: float,
        query_turn_index: int,
        top_k: int = 10,
        tiers: Iterable[MemoryTier] | None = None,
        allowed_card_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Search HNSW strictly within causal cards (created_ts_hours < query_ts_hours AND turn_index < query_turn_index).

        Returns list of (card_id, cosine_similarity) sorted descending by score.
        """
        if self.ntotal == 0 or top_k <= 0:
            return []

        eligible_fids = self._eligible_faiss_ids(
            dialogue_id=dialogue_id,
            query_ts_hours=query_ts_hours,
            query_turn_index=query_turn_index,
            tiers=tiers,
            allowed_card_ids=allowed_card_ids,
        )
        if not eligible_fids:
            return []

        q = np.ascontiguousarray(l2_normalize(np.asarray(query_vector, dtype=np.float32)).reshape(1, self.dim))
        k = min(int(top_k), len(eligible_fids))

        if self._index is not None and self._faiss is not None:
            # Use FAISS IDSelectorBatch + SearchParametersHNSW for exact in-graph causal filtering
            selector = self._faiss.IDSelectorBatch(np.array(eligible_fids, dtype=np.int64))
            params = self._faiss.SearchParametersHNSW()
            params.efSearch = max(self.ef_search, k * 2)
            params.sel = selector

            scores, indices = self._index.search(q, k, params=params)
            eligible_set = set(eligible_fids)
            results: list[tuple[str, float]] = []
            seen_cards: set[str] = set()
            for score, fid in zip(scores[0], indices[0]):
                if fid < 0 or int(fid) not in eligible_set:
                    continue
                entry = self._entries[int(fid)]
                if entry.card_id in seen_cards:
                    continue
                seen_cards.add(entry.card_id)
                results.append((entry.card_id, float(score)))
            return results

        # Pure NumPy fallback (lean core install without faiss-cpu)
        mat = np.vstack(self._vectors) if len(self._vectors) > 1 else self._vectors[0]
        sub = mat[eligible_fids]
        sims = (sub @ q[0]).astype(np.float64)
        order = np.argsort(-sims)[:k]
        return [(self._entries[eligible_fids[int(pos)]].card_id, float(sims[int(pos)])) for pos in order]

    def save(self, prefix_path: Path | str) -> None:
        prefix = Path(prefix_path)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        index_path = prefix.with_suffix(".faiss")
        npy_path = prefix.with_suffix(".npy")
        meta_path = prefix.with_suffix(".meta.json")
        backend = "faiss" if (self._index is not None and self._faiss is not None) else "numpy"
        if backend == "faiss":
            self._faiss.write_index(self._index, str(index_path))
        else:
            mat = (
                np.vstack(self._vectors)
                if self._vectors
                else np.empty((0, self.dim), dtype=np.float32)
            )
            np.save(str(npy_path), mat)
        meta = {
            "backend": backend,
            "dim": self.dim,
            "m": self.m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "entries": [asdict(e) for e in self._entries],
            "card_to_latest_fid": self._card_to_latest_fid,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, prefix_path: Path | str) -> CausalHNSWIndex:
        prefix = Path(prefix_path)
        index_path = prefix.with_suffix(".faiss")
        npy_path = prefix.with_suffix(".npy")
        meta_path = prefix.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        obj = cls(
            dim=int(meta["dim"]),
            m=int(meta["m"]),
            ef_construction=int(meta["ef_construction"]),
            ef_search=int(meta["ef_search"]),
        )
        backend = meta.get("backend", "faiss")
        if backend == "faiss" and obj._faiss is not None and index_path.exists():
            obj._index = obj._faiss.read_index(str(index_path))
            obj._index.hnsw.efSearch = obj.ef_search
        elif npy_path.exists():
            obj._index = None
            mat = np.load(str(npy_path), allow_pickle=False)
            obj._vectors = [mat] if mat.size > 0 else []
        obj._entries = [_IndexedEntry(**e) for e in meta["entries"]]
        obj._card_to_latest_fid = {str(k): int(v) for k, v in meta["card_to_latest_fid"].items()}
        return obj
