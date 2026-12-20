"""Statistical confidence intervals and paired hypothesis tests.

Includes:
  - `wilson_ci`     : Wilson score 95% CI for binomial proportions (FPR, hit rate).
  - `bootstrap_ci`  : Non-parametric percentile bootstrap CI for means/ratios.
  - `mcnemar_test`  : Paired McNemar test comparing correctness of two systems on
                      the exact same test pairs (exact binomial fallback for small
                      discordant counts b + c < 25).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
from scipy.stats import binomtest, chi2, t as student_t


def wilson_ci(
    successes: int,
    total: int,
    *,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Return `(proportion, ci_low, ci_high)` using the Wilson score interval."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    z_map = {0.90: 1.6448536269514722, 0.95: 1.959963984540054, 0.99: 2.5758293035489004}
    z = z_map.get(round(confidence, 2), 1.959963984540054)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return float(p), float(max(0.0, center - half)), float(min(1.0, center + half))


def bootstrap_ci(
    values: Sequence[float],
    *,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return `(estimate, ci_low, ci_high)` via non-parametric bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    point = float(stat_fn(arr))
    if arr.size == 1:
        return point, point, point
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    samples = np.array([stat_fn(arr[row]) for row in idx], dtype=np.float64)
    alpha = (1.0 - confidence) / 2.0
    lo = float(np.quantile(samples, alpha))
    hi = float(np.quantile(samples, 1.0 - alpha))
    return point, lo, hi


def seed_mean_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute mean, sample std, and 95% Student-t CI across random seeds.

    Explicitly tagged `ci_type="across_seeds_t_interval"` so it is never confused
    with pooled-over-pairs Wilson binomial intervals (`pooled_pairs_wilson_95`).
    """
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "n_seeds": 0,
            "values": [],
            "ci_type": "across_seeds_t_interval",
        }
    mean = float(np.mean(arr))
    if n == 1:
        return {
            "mean": mean,
            "std": 0.0,
            "ci_low": mean,
            "ci_high": mean,
            "n_seeds": 1,
            "values": arr.tolist(),
            "ci_type": "across_seeds_t_interval",
        }
    std = float(np.std(arr, ddof=1))
    alpha = 1.0 - confidence
    t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df=n - 1))
    half = t_crit * (std / math.sqrt(n))
    return {
        "mean": mean,
        "std": std,
        "ci_low": float(mean - half),
        "ci_high": float(mean + half),
        "n_seeds": n,
        "values": arr.tolist(),
        "ci_type": "across_seeds_t_interval",
    }


def mcnemar_test(
    correct_a: Sequence[bool | int],
    correct_b: Sequence[bool | int],
) -> dict[str, Any]:
    """Run paired McNemar test between system A and system B correctness vectors."""
    a = np.asarray(correct_a, dtype=int)
    b = np.asarray(correct_b, dtype=int)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Mismatched McNemar shapes: {a.shape} vs {b.shape}")

    n01 = int(np.sum((a == 0) & (b == 1)))  # B right, A wrong
    n10 = int(np.sum((a == 1) & (b == 0)))  # A right, B wrong
    disc = n01 + n10

    if disc == 0:
        return {
            "n_a_only_correct": n10,
            "n_b_only_correct": n01,
            "statistic": 0.0,
            "p_value": 1.0,
            "method": "exact_trivial",
        }
    if disc < 25:
        p_val = float(binomtest(n10, disc, 0.5).pvalue)
        return {
            "n_a_only_correct": n10,
            "n_b_only_correct": n01,
            "statistic": float(n10),
            "p_value": p_val,
            "method": "exact_binomial",
        }
    # Edwards continuity-corrected chi-squared approximation.
    stat = ((abs(n10 - n01) - 1.0) ** 2) / disc
    p_val = float(1.0 - chi2.cdf(stat, df=1))
    return {
        "n_a_only_correct": n10,
        "n_b_only_correct": n01,
        "statistic": float(stat),
        "p_value": p_val,
        "method": "chi2_continuity_corrected",
    }
