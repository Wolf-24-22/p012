"""Tests for data.splits (Union-Find, LOFO, leakage guards, mock-blocked difficulty check)."""

from __future__ import annotations

import pytest

from data import PromptPair
from data.perturb import generate_perturbation_pairs
from data.splits import (
    DataLeakageError,
    assert_no_leakage,
    compute_component_ids,
    make_all_lofo_splits,
    make_in_distribution_splits,
    make_lofo_splits,
    run_difficulty_check,
)
from embed.encode import HashTfidfEncoder


def test_union_find_transitive_qqp_components() -> None:
    p1 = PromptPair("1", "Q1 text", "Q2 text", 1, "qqp", "qqp_paraphrase", "s1", "q1", "q2")
    p2 = PromptPair("2", "Q2 text", "Q3 text", 0, "qqp", "qqp_negative", "s2", "q2", "q3")
    p3 = PromptPair("3", "Other A", "Other B", 1, "qqp", "qqp_paraphrase", "s3", "q9", "q10")
    comps = compute_component_ids([p1, p2, p3])
    assert comps["1"] == comps["2"]
    assert comps["1"] != comps["3"]


def test_in_distribution_and_lofo_splits_no_leakage() -> None:
    pairs = generate_perturbation_pairs(seed=7)
    ind = make_in_distribution_splits(pairs, seed=7)
    assert_no_leakage(ind.train, ind.dev, ind.test)

    lofo = make_lofo_splits(pairs, "negation", seed=7)
    assert_no_leakage(lofo.train, lofo.dev, lofo.test, heldout_family="negation")
    assert all(p.family != "negation" for p in lofo.train + lofo.dev)
    assert any(p.family == "negation" for p in lofo.test)

    all_lofo = make_all_lofo_splits(pairs, seed=7)
    assert len(all_lofo) == 7


def test_assert_no_leakage_catches_violation() -> None:
    a = PromptPair("a", "Hello world", "Hi world", 1, "perturb", "eq_word_order", "s1")
    b = PromptPair("b", "Hello world", "Bye world", 0, "perturb", "negation", "s2")
    with pytest.raises(DataLeakageError):
        assert_no_leakage([a], [], [b])


def test_difficulty_check_refuses_mock_and_labels_when_allowed() -> None:
    pairs = generate_perturbation_pairs(seed=42)
    split = make_in_distribution_splits(pairs, seed=42)

    with pytest.raises(ValueError, match="Refusing to run difficulty check"):
        run_difficulty_check(split.test, dev_pairs=split.dev)

    with pytest.raises(ValueError, match="mock/fake embedder"):
        run_difficulty_check(split.test, dev_pairs=split.dev, encoder=HashTfidfEncoder())

    report = run_difficulty_check(
        split.test, dev_pairs=split.dev, encoder=HashTfidfEncoder(), allow_mock=True
    )
    assert report["is_mock"] is True
    assert report["status"] == "MOCK - not valid"
    assert any("MOCK - not valid" in w for w in report["warnings"])
    assert 0.0 <= report["plain_fpr"] <= 1.0
    assert 0.0 <= report["rule_accuracy"] <= 1.0
    assert len(report["per_family"]) >= 1
