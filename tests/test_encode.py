"""Tests for embed.encode (offline — zero model downloads)."""

from __future__ import annotations

import numpy as np

from embed.encode import EmbeddingEncoder, HashTfidfEncoder, get_device, model_slug


def test_hash_tfidf_encoder_normalized_and_deterministic() -> None:
    enc = HashTfidfEncoder(dim=128)
    v1 = enc.encode(["How do I sort a list?", "How do I not sort a list?"])
    v2 = enc.encode(["How do I sort a list?", "How do I not sort a list?"])
    assert v1.shape == (2, 128)
    assert np.allclose(v1, v2)
    norms = np.linalg.norm(v1, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    cos = float(np.dot(v1[0], v1[1]))
    assert 0.5 < cos < 1.0


def test_embedding_encoder_disk_cache_avoids_recompute(tmp_path) -> None:
    class FakeBackend:
        def __init__(self) -> None:
            self.calls = 0

        def encode(self, texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False):
            self.calls += len(texts)
            rng = np.random.default_rng(0)
            return rng.normal(size=(len(texts), 8)).astype(np.float32)

    backend = FakeBackend()
    enc = EmbeddingEncoder("org/test-model", cache_dir=tmp_path, backend=backend)
    a = enc.encode(["alpha", "beta"])
    b = enc.encode(["alpha", "gamma"])
    assert a.shape == (2, 8)
    assert b.shape == (2, 8)
    assert backend.calls == 3  # alpha served from cache on second call
    assert (tmp_path / f"{model_slug('org/test-model')}.npz").exists()
    assert get_device() in {"cpu", "cuda", "mps"}
