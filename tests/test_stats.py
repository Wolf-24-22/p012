"""Tests for eval.stats."""

from __future__ import annotations

from eval.stats import bootstrap_ci, mcnemar_test, seed_mean_ci, wilson_ci


def test_wilson_ci_bounds() -> None:
    p, lo, hi = wilson_ci(8, 10)
    assert 0.0 <= lo <= p <= hi <= 1.0
    assert wilson_ci(0, 0) == (0.0, 0.0, 0.0)


def test_bootstrap_ci_bounds() -> None:
    est, lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], seed=42)
    assert lo <= est <= hi


def test_seed_mean_ci_across_three_seeds() -> None:
    res = seed_mean_ci([0.80, 0.82, 0.84])
    assert res["ci_type"] == "across_seeds_t_interval"
    assert res["n_seeds"] == 3
    assert res["ci_low"] < res["mean"] < res["ci_high"]


def test_mcnemar_test_exact_and_chi2() -> None:
    a = [1] * 12 + [0] * 2
    b = [0] * 12 + [1] * 2
    res = mcnemar_test(a, b)
    assert res["method"] == "exact_binomial"
    assert res["p_value"] < 0.05

    a2 = [1] * 30 + [0] * 10
    b2 = [0] * 30 + [1] * 10
    res2 = mcnemar_test(a2, b2)
    assert res2["method"] == "chi2_continuity_corrected"
    assert res2["p_value"] < 0.01
