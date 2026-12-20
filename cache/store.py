"""Vector cache store supporting FAISS IndexFlatIP with exact NumPy fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    import faiss  # type: ignore

    _HAS_FAISS = True
except ImportError:
    faiss = None
    _HAS_FAISS = False


@dataclass
class CacheEntry:
    """Single cached prompt-answer entry with embedding and timestamp."""

    entry_id: str
    prompt: str
    answer: str
    embedding: np.ndarray
    created_at_s: float = 0.0
    category: str = "static"
    source_question_id: str = ""
    cost_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorCacheStore:
    """Exact cosine-similarity store over L2-normalized float32 embeddings."""

    def __init__(self, dim: int, *, use_faiss: bool = True) -> None:
        self.dim = int(dim)
        self.use_faiss = bool(use_faiss and _HAS_FAISS)
        self._entries: list[CacheEntry] = []
        self._vectors: list[np.ndarray] = []
        self._index = faiss.IndexFlatIP(self.dim) if self.use_faiss else None

    @property
    def backend_name(self) -> str:
        return "faiss" if self.use_faiss else "numpy"

    def __len__(self) -> int:
        return len(self._entries)

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(arr))
        if norm > 1e-12:
            arr = arr / norm
        return arr

    def add(self, entry: CacheEntry) -> None:
        """Insert a new entry into the cache store."""
        vec = self._normalize(entry.embedding)
        if vec.shape[0] != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {vec.shape[0]}")
        entry.embedding = vec
        self._entries.append(entry)
        self._vectors.append(vec)
        if self._index is not None:
            self._index.add(vec[None, :])

    def search_top1(self, query_vec: np.ndarray) -> tuple[CacheEntry | None, float]:
        """Return `(closest_entry, cosine_similarity)`, or `(None, -1.0)` if empty."""
        if not self._entries:
            return None, -1.0
        q = self._normalize(query_vec)
        if self._index is not None:
            scores, idxs = self._index.search(q[None, :], 1)
            idx = int(idxs[0, 0])
            sim = float(scores[0, 0])
            return self._entries[idx], sim

        mat = np.stack(self._vectors, axis=0)
        sims = mat @ q
        idx = int(np.argmax(sims))
        return self._entries[idx], float(sims[idx])
