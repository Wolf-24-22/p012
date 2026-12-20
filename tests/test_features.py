"""Tests for verifier.features."""

from __future__ import annotations

import numpy as np

from verifier.features import FEATURE_MODES, build_pair_features, feature_dim


def test_feature_modes_and_dimensions() -> None:
    u = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    for mode in FEATURE_MODES:
        vec = build_pair_features(u, v, mode=mode)
        assert vec.shape == (feature_dim(4, mode),)
        assert np.isclose(vec[-1], 0.0, atol=1e-6)  # orthogonal cosine

    batch = build_pair_features(np.stack([u, v]), np.stack([u, u]), mode="full")
    assert batch.shape == (2, 17)
    assert np.isclose(batch[0, -1], 1.0, atol=1e-6)
    assert np.isclose(batch[1, -1], 0.0, atol=1e-6)
