"""Tests for verifier.rule_baseline."""

from __future__ import annotations

from verifier.rule_baseline import RuleBaselineVerifier


def test_rule_baseline_accepts_spelled_numbers_and_unit_conversions() -> None:
    rb = RuleBaselineVerifier()
    assert rb.predict_proba("Give me 3 tips for sleep.", "Give me three tips for sleep.") > 0.5
    assert rb.predict_proba("How many miles is 1 km?", "How many miles is 1000 m?") > 0.5
    assert rb.predict_proba("Simmer for 2 hours.", "Simmer for 120 minutes.") > 0.5
    assert rb.predict_proba("Is it safe to swim?", "Is it not unsafe to swim?") > 0.5


def test_rule_baseline_rejects_real_perturbations() -> None:
    rb = RuleBaselineVerifier()
    assert rb.predict_proba("Set timeout to 30 seconds.", "Set timeout to 60 seconds.") < 0.5
    assert rb.predict_proba("Convert 10 km to miles.", "Convert 10 cm to miles.") < 0.5
    assert rb.predict_proba("Enable HTTPS redirects.", "Do not enable HTTPS redirects.") < 0.5
    assert rb.predict_proba("Do all lists keep order?", "Do some lists keep order?") < 0.5
    assert rb.predict_proba("Deploy on AWS S3.", "Deploy on Google Cloud.") < 0.5
