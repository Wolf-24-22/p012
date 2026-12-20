"""Tests for demo.app (GatewayDemoController & backend loading without Streamlit UI)."""

from __future__ import annotations

from demo.app import DEFAULT_PRESETS, GatewayDemoController, load_real_backend


def test_demo_controller_side_by_side_comparison() -> None:
    ctrl = GatewayDemoController(t_low=0.55, t_high=0.98, verifier_threshold=0.5, enable_ttl=True)

    r1 = ctrl.submit("How do I configure a 30 second timeout in Nginx?")
    assert r1["sim_only"]["accepted"] is False
    assert r1["verified"]["accepted"] is False

    # Numeric hard negative: sim-only accepts, verifier rejects!
    r2 = ctrl.submit("How do I configure a 60 second timeout in Nginx?")
    assert r2["sim_only"]["accepted"] is True
    assert r2["verified"]["accepted"] is False
    assert r2["verified"]["reason"] == "rejected_by_verifier"

    # Volatile prompt TTL check
    ctrl.submit("What is the current stock price of AAPL right now?", advance_seconds=10.0)
    r4 = ctrl.submit("What is the current stock price of AAPL right now?", advance_seconds=600.0)
    assert r4["verified"]["expired"] is True
    assert r4["verified"]["reason"] == "miss_ttl_expired"


def test_demo_presets_and_missing_checkpoint_fallback(tmp_path) -> None:
    assert len(DEFAULT_PRESETS) == 6
    probe = load_real_backend(checkpoint_dir=tmp_path / "missing_ckpt")
    assert probe["loaded"] is False
