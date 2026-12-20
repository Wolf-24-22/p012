"""Tests for cache.store."""

from __future__ import annotations

import numpy as np

from cache.store import CacheEntry, VectorCacheStore


def test_vector_cache_store_top1_exact_cosine() -> None:
    store = VectorCacheStore(dim=4, use_faiss=False)
    e, sim = store.search_top1(np.array([1, 0, 0, 0], dtype=np.float32))
    assert e is None and sim == -1.0

    store.add(CacheEntry("1", "a", "ans_a", np.array([1, 0, 0, 0], dtype=np.float32)))
    store.add(CacheEntry("2", "b", "ans_b", np.array([0, 1, 0, 0], dtype=np.float32)))
    best, sim = store.search_top1(np.array([0.9, 0.1, 0, 0], dtype=np.float32))
    assert best is not None and best.entry_id == "1"
    assert sim > 0.99
