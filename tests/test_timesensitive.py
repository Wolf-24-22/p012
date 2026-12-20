"""Tests for data.timesensitive."""

from __future__ import annotations

from data.timesensitive import build_timesensitive_set


def test_timesensitive_disabled_returns_empty() -> None:
    assert build_timesensitive_set(enabled=False) == []


def test_timesensitive_enabled_has_fresh_and_stale() -> None:
    items = build_timesensitive_set(enabled=True)
    assert len(items) == 60
    assert {i.category for i in items} == {"static", "slow", "volatile"}
    assert any(i.gold_stale for i in items if i.category == "volatile")
    assert any(not i.gold_stale for i in items if i.category == "volatile")
    assert all(not i.gold_stale for i in items if i.category == "static")
