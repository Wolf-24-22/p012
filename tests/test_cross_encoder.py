"""Tests for verifier.cross_encoder (offline mock scorer)."""

from __future__ import annotations

from verifier.cross_encoder import CrossEncoderVerifier


def test_cross_encoder_with_injected_scorer() -> None:
    ce = CrossEncoderVerifier(scorer_fn=lambda pairs: [3.0 if "same" in a else -3.0 for a, _ in pairs])
    assert ce.predict_proba("same intent", "same intent") > 0.9
    assert ce.predict_proba("diff intent", "opposite intent") < 0.1
