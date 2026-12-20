"""Tests for eval.tune (strictly DEV-only guard)."""

from __future__ import annotations

import pytest

from eval.tune import tune_similarity_threshold, tune_three_band_thresholds


def test_tune_refuses_test_and_handwritten_splits() -> None:
    with pytest.raises(ValueError, match="DEV only"):
        tune_similarity_threshold([0, 1], [0.2, 0.9], split_name="test")
    with pytest.raises(ValueError, match="DEV only"):
        tune_three_band_thresholds([0, 1], [0.8, 0.9], [0.1, 0.9], split_name="handwritten")


def test_tune_three_band_returns_ordered_thresholds() -> None:
    res = tune_three_band_thresholds(
        [0, 0, 1, 1],
        [0.82, 0.88, 0.85, 0.96],
        [0.1, 0.2, 0.9, 0.95],
        split_name="dev",
    )
    assert res["t_low"] < res["t_high"]
    assert 0.05 <= res["verifier_threshold"] <= 0.95
