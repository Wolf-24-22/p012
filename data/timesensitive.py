"""Time-sensitive benchmark set (Differentiator D2).

Each item records a time category (`static`, `slow`, `volatile`), the timestamp
when the cached response was stored (`cached_at_s`), the timestamp of the new
query (`query_time_s`), and the gold expiration time (`valid_until_s`), enabling
exact computation of stale-hit rates with and without TTL expiry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TimeCategory = Literal["static", "slow", "volatile"]


@dataclass(frozen=True)
class TimeSensitiveItem:
    """Single cached/queried prompt pair with gold temporal validity."""

    item_id: str
    prompt: str
    category: TimeCategory
    cached_at_s: float
    query_time_s: float
    valid_until_s: float
    gold_stale: bool


_TEMPLATES: dict[TimeCategory, list[str]] = {
    "static": [
        "Explain the time complexity of binary search.",
        "What is the Pythagorean theorem?",
        "Define HTTP status code 404.",
        "How does garbage collection differ from manual memory management?",
        "What is the boiling point of water at sea level?",
        "Summarize Newton's second law of motion.",
        "What is the difference between TCP and UDP?",
        "Explain what a primary key does in SQL.",
        "How do you reverse a list in Python?",
        "What is Big-O notation used for?",
    ],
    "slow": [
        "What is the latest LTS version of Python?",
        "What is the current stable release of Node.js?",
        "What are the federal standard deduction tax brackets this year?",
        "Who is the current CEO of Microsoft?",
        "What is the minimum wage in California this year?",
        "What is the current PyTorch stable release version?",
        "Which TLS version is recommended for new APIs?",
        "What is the current interest rate policy of the Federal Reserve?",
        "What is the current standard passport renewal fee?",
        "What is the latest major version of PostgreSQL?",
    ],
    "volatile": [
        "What is the current stock price of AAPL?",
        "What is the weather in Bengaluru right now?",
        "What is the live BTC to USD exchange rate?",
        "What are today's breaking technology news headlines?",
        "Is the London Stock Exchange open right now?",
        "What is the current flight status for AI 101?",
        "What is the live traffic delay on I-95 right now?",
        "What is the latest live score of the NBA finals game?",
        "What is the current USD to INR exchange rate?",
        "What is the air quality index in New Delhi right now?",
    ],
}

# Gold validity windows (in seconds) for each category.
GOLD_VALIDITY_S: dict[TimeCategory, float] = {
    "static": 365 * 24 * 3600.0,
    "slow": 24 * 3600.0,
    "volatile": 300.0,
}


def build_timesensitive_set(
    *,
    enabled: bool = True,
    base_time_s: float = 1_700_000_000.0,
) -> list[TimeSensitiveItem]:
    """Generate categorized prompts with fresh and expired query timestamps.

    Returns an empty list cleanly when Differentiator D2 is disabled by config.
    """
    if not enabled:
        return []

    items: list[TimeSensitiveItem] = []
    # Probe ages in seconds covering both fresh and stale windows.
    ages_by_cat: dict[TimeCategory, tuple[float, float]] = {
        "static": (3600.0, 7200.0),          # never stale within 1 year
        "slow": (3600.0, 48 * 3600.0),       # fresh at 1h, stale at 48h
        "volatile": (60.0, 1200.0),          # fresh at 1m, stale at 20m
    }

    for category, prompts in _TEMPLATES.items():
        validity = GOLD_VALIDITY_S[category]
        fresh_age, stale_age = ages_by_cat[category]
        for idx, prompt in enumerate(prompts):
            for age_label, age in (("fresh", fresh_age), ("aged", stale_age)):
                valid_until = base_time_s + validity
                query_time = base_time_s + age
                items.append(
                    TimeSensitiveItem(
                        item_id=f"ts_{category}_{idx}_{age_label}",
                        prompt=prompt,
                        category=category,
                        cached_at_s=base_time_s,
                        query_time_s=query_time,
                        valid_until_s=valid_until,
                        gold_stale=query_time > valid_until,
                    )
                )
    return items
