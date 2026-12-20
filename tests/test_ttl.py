"""Tests for cache.ttl."""

from __future__ import annotations

from cache.ttl import TTLPolicy, classify_time_category
from models.config import TimeSensitivityConfig


def test_classify_time_category() -> None:
    assert classify_time_category("What is the current stock price of AAPL?") == "volatile"
    assert classify_time_category("What is the latest LTS version of Python?") == "slow"
    assert classify_time_category("Define the Pythagorean theorem.") == "static"


def test_ttl_policy_enabled_vs_disabled() -> None:
    on = TTLPolicy(TimeSensitivityConfig(enabled=True, ttl_seconds_volatile=60.0))
    off = TTLPolicy(TimeSensitivityConfig(enabled=False, ttl_seconds_volatile=60.0))
    assert on.is_expired(category="volatile", cached_at_s=0.0, query_time_s=120.0) is True
    assert off.is_expired(category="volatile", cached_at_s=0.0, query_time_s=120.0) is False
    assert on.threshold_boost("volatile") > 0.0
    assert off.threshold_boost("volatile") == 0.0
