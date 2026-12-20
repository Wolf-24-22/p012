"""Tests for eval.metrics."""

from __future__ import annotations

from eval.metrics import (
    compute_binary_cache_metrics,
    compute_fp_vs_hit_curve,
    compute_generalization_gap,
    hit_rate_at_fp_budget,
)


def test_metrics_and_curves() -> None:
    y = [1, 1, 0, 0]
    pred = [1, 0, 0, 1]
    scores = [0.9, 0.4, 0.1, 0.6]
    m = compute_binary_cache_metrics(
        y,
        pred,
        scores,
        families=["a", "a", "b", "b"],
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

    curve = compute_fp_vs_hit_curve(y, scores)
    assert len(curve) == 41
    at1 = hit_rate_at_fp_budget(y, scores, fp_budget=0.01)
    assert at1["fpr"] <= 0.01

    gap = compute_generalization_gap(m, {"negation": m, "numeric": m})
    assert gap["n_folds"] == 2
