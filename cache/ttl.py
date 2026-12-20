"""Time-sensitivity classification, category thresholds, and TTL expiry (D2).

Can be cleanly turned off by passing `TimeSensitivityConfig(enabled=False)`.
"""

from __future__ import annotations

import re

from models.config import TimeSensitivityConfig

_VOLATILE_PAT = re.compile(
    r"\b(price|stock|weather|live|right now|today|breaking|news|score|exchange rate|"
    r"flight status|traffic|aqi|air quality|open right now|current .* rate)\b",
    re.I,
)
_SLOW_PAT = re.compile(
    r"\b(latest|current|this year|lts|stable release|ceo|tax bracket|minimum wage|"
    r"interest rate|recommended .* version|major version|renewal fee)\b",
    re.I,
)


def classify_time_category(prompt: str) -> str:
    """Heuristically classify a prompt into `volatile`, `slow`, or `static`."""
    if _VOLATILE_PAT.search(prompt):
        return "volatile"
    if _SLOW_PAT.search(prompt):
        return "slow"
    return "static"


class TTLPolicy:
    """Applies category-based TTL expiry and threshold boosts when D2 is enabled."""

    def __init__(self, config: TimeSensitivityConfig | None = None) -> None:
        self.config = config or TimeSensitivityConfig(enabled=True)

    def ttl_for(self, category: str) -> float:
        if category == "volatile":
            return self.config.ttl_seconds_volatile
        if category == "slow":
            return self.config.ttl_seconds_slow
        return self.config.ttl_seconds_static

    def threshold_boost(self, category: str) -> float:
        if not self.config.enabled:
            return 0.0
        if category == "volatile":
            return self.config.threshold_boost_volatile
        if category == "slow":
            return self.config.threshold_boost_slow
        return self.config.threshold_boost_static

    def should_bypass(self, category: str) -> bool:
        return bool(
            self.config.enabled and self.config.bypass_volatile and category == "volatile"
        )

    def is_expired(self, *, category: str, cached_at_s: float, query_time_s: float) -> bool:
        """Return True if the cached answer exceeds its category TTL (when D2 enabled)."""
        if not self.config.enabled:
            return False
        age = max(0.0, query_time_s - cached_at_s)
        return age > self.ttl_for(category)
