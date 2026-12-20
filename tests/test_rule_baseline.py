"""Tests for verifier.rule_baseline (`strict` content-word set and `legacy` modes)."""

from __future__ import annotations

from verifier.rule_baseline import RuleBaselineVerifier


def test_strict_rule_baseline_content_sets_and_spelled_numbers() -> None:
    rb = RuleBaselineVerifier(mode="strict")
    # Order-invariant content word sets + spelled-out numbers + stopword allowance
    assert rb.predict_proba("Give me 3 tips for sleep.", "Give me three tips for sleep.") > 0.5
    assert rb.predict_proba("For beginners, explain recursion in Python.", "Explain recursion in Python for beginners.") > 0.5

    # Unmatched content word, number, or negation cue -> mismatch (< 0.5)
    assert rb.predict_proba("Set timeout to 30 seconds.", "Set timeout to 60 seconds.") < 0.5
    assert rb.predict_proba("Convert 10 km to miles.", "Convert 10 cm to miles.") < 0.5
    assert rb.predict_proba("Enable HTTPS redirects.", "Do not enable HTTPS redirects.") < 0.5
    assert rb.predict_proba("Should staff log warnings?", "Should staff skip logging warnings?") < 0.5
    assert rb.predict_proba("Side effects of ibuprofen.", "Side effects of naproxen.") < 0.5
    assert rb.predict_proba("Do all lists keep order?", "Do some lists keep order?") < 0.5


def test_legacy_rule_baseline_still_supported() -> None:
    rb_old = RuleBaselineVerifier(mode="legacy")
    assert rb_old.predict_proba("How many miles is 1 km?", "How many miles is 1000 m?") > 0.5
    assert rb_old.predict_proba("Is it safe to swim?", "Is it not unsafe to swim?") > 0.5
    assert rb_old.predict_proba("Deploy on AWS S3.", "Deploy on Google Cloud.") < 0.5
