"""Tests for data.splits (Union-Find, LOFO, hard-neg mining, DEV-only difficulty check)."""

from __future__ import annotations

import numpy as np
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
    mine_qqp_hard_negatives,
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


def test_mine_qqp_hard_negatives_separates_hard_and_easy() -> None:
    class _StubEnc:
        model_name = "stub"

        def encode(self, texts):
            vecs = []
            for t in texts:
                if "python" in t.lower():
                    v = np.array([1.0, 0.1 if "b" in t.lower() else 0.0], dtype=np.float32)
                else:
                    v = np.array([0.0, 1.0], dtype=np.float32)
                vecs.append(v / np.linalg.norm(v))
            return np.stack(vecs, axis=0)

    qqp_pairs = [
        PromptPair("p1", "python alpha", "unrelated zebra", 0, "qqp", "qqp_negative", "q1", "q1", "q2"),
        PromptPair("p2", "python beta", "unrelated whale", 0, "qqp", "qqp_negative", "q3", "q3", "q4"),
    ]
    hard, easy = mine_qqp_hard_negatives(qqp_pairs, _StubEnc(), split_name="train", min_cosine=0.80)
    assert len(hard) >= 1
    assert all(p.family == "qqp_hard_negative" for p in hard)
    assert all(p.metadata["mined_cosine"] > 0.80 for p in hard)
    assert len(easy) == 2
    assert all(p.source == "qqp_easy_neg" for p in easy)


def test_difficulty_check_is_dev_only_refuses_mock_and_flags_trivial() -> None:
    pairs = generate_perturbation_pairs(seed=42)
    split = make_in_distribution_splits(pairs, seed=42)

    with pytest.raises(ValueError, match="DEV only"):
        run_difficulty_check(split.test, split_name="test", encoder=HashTfidfEncoder(), allow_mock=True)

    with pytest.raises(ValueError, match="Refusing to run difficulty check"):
        run_difficulty_check(split.dev)

    with pytest.raises(ValueError, match="mock/fake embedder"):
        run_difficulty_check(split.dev, encoder=HashTfidfEncoder())

    report = run_difficulty_check(
        split.dev,
        split_name="dev",
        encoder=HashTfidfEncoder(),
        allow_mock=True,
        min_family_n=2,
    )
    assert report["split_checked"] == "dev"
    assert report["is_mock"] is True
    assert report["status"] == "MOCK - not valid"
    assert "template_trivial_families" in report
    assert "headline_lofo_families" in report
    assert len(report["per_family"]) >= 1
