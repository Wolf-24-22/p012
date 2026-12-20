"""Tests for cache.policy (3-band logic and modes)."""

from __future__ import annotations

import numpy as np

from cache.policy import CachePolicy
from cache.store import CacheEntry
from cache.ttl import TTLPolicy
from models.config import PolicyConfig, TimeSensitivityConfig


class _ConstVerifier:
    def __init__(self, prob: float) -> None:
        self.prob = prob

    def predict_proba(self, a: str, b: str) -> float:
        return self.prob


def test_three_band_borderline_policy() -> None:
    entry = CacheEntry("1", "cached", "ans", np.array([1.0, 0.0], dtype=np.float32))
    policy = CachePolicy(
        PolicyConfig(t_low=0.70, t_high=0.92, verifier_threshold=0.5, mode="borderline"),
        verifier=_ConstVerifier(0.2),
    )

    low = policy.decide("q", np.array([0.0, 1.0], dtype=np.float32), entry, 0.50)
    assert not low.accepted and not low.verifier_called and low.reason == "miss_low_sim"

    mid = policy.decide("q", np.array([0.8, 0.6], dtype=np.float32), entry, 0.85)
    assert not mid.accepted and mid.verifier_called and mid.reason == "rejected_by_verifier"

    high = policy.decide("q", np.array([1.0, 0.0], dtype=np.float32), entry, 0.96)
    assert high.accepted and not high.verifier_called and high.reason == "hit_fast_accept"


def test_verify_all_and_ttl_expiry() -> None:
    entry = CacheEntry("1", "cached", "ans", np.array([1.0, 0.0], dtype=np.float32), created_at_s=0.0, category="volatile")
    policy = CachePolicy(
        PolicyConfig(t_low=0.70, t_high=0.92, verifier_threshold=0.5, mode="verify_all"),
        verifier=_ConstVerifier(0.9),
        ttl_policy=TTLPolicy(TimeSensitivityConfig(enabled=True, ttl_seconds_volatile=60.0)),
    )
    fresh = policy.decide("q", np.array([1.0, 0.0], dtype=np.float32), entry, 0.99, query_time_s=10.0)
    assert fresh.accepted and fresh.verifier_called

    stale = policy.decide("q", np.array([1.0, 0.0], dtype=np.float32), entry, 0.99, query_time_s=300.0)
    assert not stale.accepted and stale.expired and stale.reason == "miss_ttl_expired"

    # Low similarity unrelated entry must be miss_low_sim, NOT miss_ttl_expired.
    unrelated = policy.decide("q", np.array([0.0, 1.0], dtype=np.float32), entry, 0.30, query_time_s=300.0)
    assert not unrelated.accepted and not unrelated.expired and unrelated.reason == "miss_low_sim"
