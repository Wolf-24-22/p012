"""Tests for eval.run_stream."""

from __future__ import annotations

from eval.run_stream import run_stream_evaluation


def test_run_stream_dry_run_and_offline_smoke(tmp_path) -> None:
    dry = run_stream_evaluation(output_dir=tmp_path, dry_run=True, limit=30)
    assert dry["dry_run"] is True

    res = run_stream_evaluation(output_dir=tmp_path, offline_smoke=True, limit=30, resume=False)
    assert "sim_only_no_ttl" in res["stream_systems"]
    assert "stream_frontiers" in res
    assert "stream_frontier_gap_vs_sim_only" in res
    assert "at_1pct" in res["stream_frontiers"]["sim_only_no_ttl"]["at_budgets"]
    assert res["timesensitive_d2"]["enabled"] is True
    assert res["timesensitive_d2"]["stale_hits_with_ttl"] == 0
    assert res["timesensitive_d2"]["stale_hits_without_ttl"] > 0
