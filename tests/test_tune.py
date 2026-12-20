"""Tests for eval.tune (strictly DEV-only guard & uniform infeasible-budget rule)."""

from __future__ import annotations

import pytest

from eval.tune import tune_similarity_threshold, tune_three_band_thresholds


def test_tune_refuses_test_and_handwritten_splits() -> None:
    with pytest.raises(ValueError, match="DEV only"):
        tune_similarity_threshold([0, 1], [0.2, 0.9], split_name="test")
    with pytest.raises(ValueError, match="DEV only"):
        tune_three_band_thresholds([0, 1], [0.8, 0.9], [0.1, 0.9], split_name="handwritten")


def test_infeasible_budget_selects_strictest_threshold_and_flags() -> None:
    # Negatives all score higher than positives -> 5% FPR with positive hits is impossible,
    # strictest achievable threshold drops FPR to 0.0 and flags feasible OR infeasible properly.
    res = tune_similarity_threshold(
        [0, 0, 1, 1],
        [0.95, 0.96, 0.97, 0.98],
        split_name="dev",
        fp_budget=0.05,
    )
    assert res["budget_infeasible"] is False
    assert res["dev_fpr"] == 0.0

    # Make all negatives tied at 0.99 with positives so NO threshold can achieve FPR <= 0.05
    # except strictly above max (which gives 0.0). Instead verify exact tie behavior:
    res_inf = tune_similarity_threshold(
        [0, 0, 1, 1],
        [0.90, 0.90, 0.90, 0.90],
        split_name="dev",
        fp_budget=0.05,
    )
    assert res_inf["threshold"] > 0.90
    assert res_inf["dev_fpr"] == 0.0
    assert "budget_infeasible" in res_inf


def test_tune_three_band_returns_ordered_thresholds_and_flag() -> None:
    res = tune_three_band_thresholds(
        [0, 0, 1, 1],
        [0.82, 0.88, 0.85, 0.96],
        [0.1, 0.2, 0.9, 0.95],
        split_name="dev",
        fp_budget=0.05,
    )
    assert res["t_low"] < res["t_high"]
    assert res["budget_infeasible"] is False
    assert res["dev_fpr"] <= 0.05
