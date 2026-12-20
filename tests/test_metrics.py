"""Tests for eval.metrics (family n<50 suppression, matched-error frontier, bootstrap gap)."""

from __future__ import annotations

from eval.metrics import (
    compute_binary_cache_metrics,
    compute_fp_vs_hit_curve,
    compute_frontier_gap_bootstrap,
    compute_generalization_gap,
    compute_matched_error_frontier,
    hit_rate_at_fp_budget,
)


def test_metrics_curves_and_family_suppression() -> None:
    y = [1, 1, 0, 0]
    pred = [1, 0, 0, 1]
    scores = [0.9, 0.4, 0.1, 0.6]
    m = compute_binary_cache_metrics(
        y,
        pred,
        scores,
        families=["small_a", "small_a", "small_b", "small_b"],
        min_family_n=50,
        latencies_ms=[1.0, 2.0, 1.5, 2.5],
        verifier_calls=[0, 1, 1, 0],
        llm_cost_total_usd=0.002,
        baseline_llm_cost_usd=0.010,
        judge_cost_usd=0.001,
    )
    assert m["false_positive_hit_rate"] == 0.5
    assert m["true_hit_retention"] == 0.5
    assert m["total_cost_usd"] == 0.003
    assert abs(m["cost_saved_usd"] - 0.007) < 1e-9
    # Req 2: refuse to report per-family rates when n < 50
    assert m["per_family"]["small_a"]["suppressed"] is True
    assert m["per_family"]["small_a"]["fpr"] is None

    curve = compute_fp_vs_hit_curve(y, scores)
    assert len(curve) == 41
    at1 = hit_rate_at_fp_budget(y, scores, fp_budget=0.01)
    assert at1["fpr"] <= 0.01

    frontier = compute_matched_error_frontier(y, scores)
    assert {"at_1pct", "at_2pct", "at_5pct"} == set(frontier["at_budgets"].keys())

    gap = compute_frontier_gap_bootstrap(y * 10, scores * 10, [0.5] * 40, n_resamples=50, seed=42)
    assert gap["at_5pct"]["ci_type"] == "paired_bootstrap_95"
    assert len(gap["at_5pct"]["hit_rate_gap_ci"]) == 2

    gen_gap = compute_generalization_gap(m, {"negation": m, "numeric": m})
    assert gen_gap["n_folds"] == 2
