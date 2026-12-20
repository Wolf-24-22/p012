"""Tests for verifier.nli_baseline (dynamic id2label & bidirectional entailment)."""

from __future__ import annotations

import pytest

from verifier.nli_baseline import NLIBaselineVerifier, bidirectional_score, find_entailment_index


def test_dynamic_id2label_lookup() -> None:
    assert find_entailment_index({0: "contradiction", 1: "neutral", 2: "entailment"}) == 2
    assert find_entailment_index({0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"}) == 0
    with pytest.raises(ValueError):
        find_entailment_index({0: "yes", 1: "no"})


def test_bidirectional_entailment_asymmetry() -> None:
    assert bidirectional_score(0.95, 0.20, agg="min") == pytest.approx(0.20)
    assert bidirectional_score(0.95, 0.20, agg="geom_mean") == pytest.approx((0.95 * 0.20) ** 0.5)

    def fake_entail(pairs):
        return [0.95 if a.startswith("Specific") else 0.15 for a, _ in pairs]

    nli = NLIBaselineVerifier(agg="min", entailment_fn=fake_entail)
    assert nli.predict_proba("Specific dog runs", "General dog runs") == pytest.approx(0.15)
