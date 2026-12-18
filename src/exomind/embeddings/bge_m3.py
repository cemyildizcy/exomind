"""BAAI/bge-m3 FP16 CUDA batch encoder with L2-normalization and deterministic SHA-256 disk cache."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 vectors of shape (N, D) or (D,)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, 1e-12)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (arr / norms).astype(np.float32, copy=False)


def text_sha256(model_name: str, text: str) -> str:
    """Deterministic SHA-256 cache key scoped to model name and exact UTF-8 text."""
    payload = f"{model_name}\x00{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@runtime_checkable
class EmbeddingProvider(Protocol):
    @property
    def dimension(self) -> int: ...

    def encode(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray: ...

    def encode_one(self, text: str) -> np.ndarray: ...


class EmbeddingCache:
    """Deterministic SHA-256 SQLite (+ optional NPZ export) embedding cache."""

    def __init__(self, cache_dir: Path | str, db_filename: str = "embeddings_cache.db") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / db_filename
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    cache_key TEXT PRIMARY KEY,
                    dim INTEGER NOT NULL,
                    vec BLOB NOT NULL
                )
                """
            )
            conn.commit()

    def get_many(self, keys: Sequence[str]) -> dict[str, np.ndarray]:
        if not keys:
            return {}
        unique_keys = list(dict.fromkeys(keys))
        found: dict[str, np.ndarray] = {}
        chunk_size = 500
        with closing(self._connect()) as conn:
            for start in range(0, len(unique_keys), chunk_size):
                chunk = unique_keys[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT cache_key, dim, vec FROM embedding_cache WHERE cache_key IN ({placeholders})",
                    chunk,
                ).fetchall()
                for key, dim, blob in rows:
                    vec = np.frombuffer(blob, dtype=np.float32).copy()
                    if vec.shape[0] == dim:
                        found[key] = vec
        return found

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        if not items:
            return
        rows = []
        for key, vec in items.items():
            arr = np.asarray(vec, dtype=np.float32).reshape(-1)
            rows.append((key, int(arr.shape[0]), arr.tobytes()))
        with closing(self._connect()) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO embedding_cache (cache_key, dim, vec) VALUES (?, ?, ?)",
                rows,
            )
            conn.commit()

    def export_npz(self, npz_path: Path | str) -> int:
        """Export all cached vectors to a compressed NPZ archive."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT cache_key, dim, vec FROM embedding_cache ORDER BY cache_key"
            ).fetchall()
        if not rows:
            np.savez_compressed(str(npz_path), keys=np.array([], dtype=str), vectors=np.empty((0, 0), dtype=np.float32))
            return 0
        keys = np.array([r[0] for r in rows], dtype=str)
        vectors = np.vstack([np.frombuffer(r[2], dtype=np.float32).copy() for r in rows])
        np.savez_compressed(str(npz_path), keys=keys, vectors=vectors)
        return len(rows)

    def import_npz(self, npz_path: Path | str) -> int:
        """Import vectors from an NPZ archive into the SQLite cache."""
        with np.load(str(npz_path), allow_pickle=False) as data:
            keys = data["keys"]
            vectors = data["vectors"]
            items = {str(k): vectors[i] for i, k in enumerate(keys)}
        self.put_many(items)
        return len(items)

    def count(self) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) FROM embedding_cache").fetchone()
        return int(row[0]) if row else 0


class BGEM3Encoder:
    """BAAI/bge-m3 FP16 CUDA batch encoder with L2-normalized outputs and SHA-256 disk cache."""

    DEFAULT_DIM = 1024

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str | None = None,
        use_fp16: bool = True,
        batch_size: int = 32,
        max_length: int = 512,
        cache_dir: Path | str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.use_fp16 = use_fp16
        self.batch_size = batch_size
        self.max_length = max_length
        self._cache = EmbeddingCache(cache_dir) if cache_dir is not None else None
        self._model: Any = None
        self._dim: int = self.DEFAULT_DIM

    @property
    def dimension(self) -> int:
        return self._dim

    def _resolve_device(self) -> str:
        if self.device is not None:
            return self.device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        import torch
        from sentence_transformers import SentenceTransformer

        target_device = self._resolve_device()
        model_kwargs: dict[str, Any] = {}
        if self.use_fp16 and target_device.startswith("cuda"):
            model_kwargs["torch_dtype"] = torch.float16

        model = SentenceTransformer(
            self.model_name,
            device=target_device,
            model_kwargs=model_kwargs if model_kwargs else None,
        )
        model.max_seq_length = self.max_length
        dim = model.get_sentence_embedding_dimension()
        if dim is not None:
            self._dim = int(dim)
        self._model = model
        return self._model

    def encode(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)

        keys = [text_sha256(self.model_name, t) for t in texts]
        cached: dict[str, np.ndarray] = self._cache.get_many(keys) if self._cache is not None else {}

        missing_texts: list[str] = []
        missing_keys: list[str] = []
        seen_missing: set[str] = set()
        for t, k in zip(texts, keys):
            if k not in cached and k not in seen_missing:
                seen_missing.add(k)
                missing_texts.append(t)
                missing_keys.append(k)

        if missing_texts:
            model = self._ensure_model()
            eff_batch = batch_size or self.batch_size
            raw_vecs = model.encode(
                missing_texts,
                batch_size=eff_batch,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            norm_vecs = l2_normalize(np.asarray(raw_vecs, dtype=np.float32))
            if norm_vecs.ndim == 1:
                norm_vecs = norm_vecs.reshape(1, -1)
            self._dim = int(norm_vecs.shape[1])

            newly_computed = {k: norm_vecs[i] for i, k in enumerate(missing_keys)}
            cached.update(newly_computed)
            if self._cache is not None:
                self._cache.put_many(newly_computed)

        stacked = np.vstack([cached[k] for k in keys]).astype(np.float32, copy=False)
        self._dim = int(stacked.shape[1])
        return l2_normalize(stacked)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


class HashEmbeddingProvider:
    """Deterministic lightweight L2-normalized character/word n-gram hash encoder for fast offline tests."""

    def __init__(self, dim: int = 128, cache_dir: Path | str | None = None) -> None:
        self._dim = dim
        self.model_name = f"hash-ngram-{dim}"
        self._cache = EmbeddingCache(cache_dir) if cache_dir is not None else None

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed_single(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        lowered = text.lower().strip()
        tokens = lowered.split()
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            h = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "little") % self._dim
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            vec[idx] += sign
            # character trigrams for Turkish morphological overlap
            padded = f"<{tok}>"
            for i in range(max(0, len(padded) - 2)):
                tri = padded[i : i + 3]
                th = hashlib.sha256(tri.encode("utf-8")).digest()
                tidx = int.from_bytes(th[:4], "little") % self._dim
                tsign = 0.5 if (th[4] & 1) == 0 else -0.5
                vec[tidx] += tsign
        return l2_normalize(vec)

    def encode(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        keys = [text_sha256(self.model_name, t) for t in texts]
        cached = self._cache.get_many(keys) if self._cache is not None else {}
        to_put: dict[str, np.ndarray] = {}
        for t, k in zip(texts, keys):
            if k not in cached:
                v = self._embed_single(t)
                cached[k] = v
                to_put[k] = v
        if to_put and self._cache is not None:
            self._cache.put_many(to_put)
        return l2_normalize(np.vstack([cached[k] for k in keys]))

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]
