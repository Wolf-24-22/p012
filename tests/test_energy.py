"""Tests for eval.energy."""

from __future__ import annotations

from eval.energy import EnergyTracker


def test_energy_tracker_fallback_reports_method_and_limits() -> None:
    with EnergyTracker(n_requests=50, tdp_watts=45.0, prefer_codecarbon=False) as tr:
        _ = sum(range(1000))
    assert tr.report["method"] == "tdp_wall_time_estimate"
    assert tr.report["energy_kwh"] > 0.0
    assert "limitations" in tr.report
