"""Embedding encoding with automatic device selection and SHA-256 disk caching.

Includes:
- `EmbeddingEncoder`: wraps `sentence-transformers` (default `BAAI/bge-small-en-v1.5`)
  and caches L2-normalized float32 vectors in `results/embeddings/<model_slug>.npz`.
- `HashTfidfEncoder`: deterministic, zero-download local encoder strictly for
  unit tests, CI, and `--offline-smoke` runs (NOT for paper results).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np


class TextEncoder(Protocol):
    """Protocol implemented by all prompt encoders."""

    model_name: str
    dim: int

    def encode(self, texts: Iterable[str]) -> np.ndarray: ...


def get_device(preferred: str | None = None) -> str:
    """Select best available torch device (`cuda`, `mps`, or `cpu`)."""
    if preferred:
        return preferred
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def model_slug(model_name: str) -> str:
    """Convert a Hugging Face model ID into a safe filename slug."""
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name).strip("_")


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / norms).astype(np.float32)


class HashTfidfEncoder:
    """Deterministic feature-hashing encoder for offline tests & smoke runs.

    Uses signed word + character 3-gram hashing into a fixed-dimensional vector,
    L2-normalized so dot product equals cosine similarity. Mimics real dense
    embedding failure modes (high similarity on minimal negation/number edits)
    without requiring any model download.
    """

    is_mock: bool = True

    def __init__(self, dim: int = 256, model_name: str = "hash-tfidf-offline") -> None:
        self.dim = int(dim)
        self.model_name = model_name

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        norm = re.sub(r"\s+", " ", text.lower().strip())
        tokens = re.findall(r"[a-z0-9]+", norm)
        # Word unigrams (weighted strongly to reflect topical overlap).
        for tok in tokens:
            h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * 2.0
        # Word bigrams (lighter weight).
        for i in range(len(tokens) - 1):
            bg = f"{tokens[i]}_{tokens[i+1]}"
            h = int(hashlib.blake2b(bg.encode("utf-8"), digest_size=8).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * 0.6
        # Character 3-grams for morphological overlap.
        compact = f" {norm} "
        for i in range(max(0, len(compact) - 2)):
            ng = compact[i : i + 3]
            h = int(hashlib.blake2b(ng.encode("utf-8"), digest_size=8).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * 0.2
        return vec

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self.dim), dtype=np.float32)
        mat = np.stack([self._encode_one(t) for t in text_list], axis=0)
        return _l2_normalize(mat)


class EmbeddingEncoder:
    """Sentence-transformers encoder with persistent SHA-256 `.npz` disk cache."""

    is_mock: bool = False

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        cache_dir: str | Path = "results/embeddings",
        device: str | None = None,
        batch_size: int = 64,
        backend: object | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / f"{model_slug(model_name)}.npz"
        self.device = get_device(device)
        self.batch_size = batch_size
        self._backend = backend
        self._cache: dict[str, np.ndarray] = {}
        self.dim: int = 0
        self._load_cache()

    def _load_cache(self) -> None:
        if not self.cache_file.exists():
            return
        data = np.load(self.cache_file, allow_pickle=False)
        keys = data["keys"].tolist()
        vecs = data["vectors"].astype(np.float32)
        for k, v in zip(keys, vecs):
            self._cache[str(k)] = v
        if len(vecs) > 0:
            self.dim = int(vecs.shape[1])

    def _save_cache(self) -> None:
        if not self._cache:
            return
        keys = np.array(sorted(self._cache.keys()))
        vectors = np.stack([self._cache[k] for k in keys], axis=0).astype(np.float32)
        np.savez_compressed(self.cache_file, keys=keys, vectors=vectors)

    def _ensure_backend(self):
        if self._backend is not None:
            return self._backend
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for EmbeddingEncoder. "
                "Install it with `pip install sentence-transformers`."
            ) from exc
        self._backend = SentenceTransformer(self.model_name, device=self.device)
        return self._backend

    def encode(self, texts: Iterable[str], *, persist: bool = True) -> np.ndarray:
        """Encode texts to L2-normalized float32 embeddings, hitting disk cache first."""
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self.dim or 0), dtype=np.float32)

        hashes = [_text_hash(t) for t in text_list]
        missing_idx: list[int] = []
        missing_texts: list[str] = []
        seen_missing: dict[str, str] = {}

        for i, (h, t) in enumerate(zip(hashes, text_list)):
            if h not in self._cache and h not in seen_missing:
                seen_missing[h] = t
                missing_idx.append(i)
                missing_texts.append(t)

        if missing_texts:
            backend = self._ensure_backend()
            raw = backend.encode(
                missing_texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vecs = _l2_normalize(np.asarray(raw, dtype=np.float32))
            self.dim = int(vecs.shape[1])
            for h, vec in zip(seen_missing.keys(), vecs):
                self._cache[h] = vec
            if persist:
                self._save_cache()

        out = np.stack([self._cache[h] for h in hashes], axis=0).astype(np.float32)
        if self.dim == 0 and out.ndim == 2:
            self.dim = int(out.shape[1])
        return out
