"""Tests for data.perturb."""

from __future__ import annotations

from data import EQUIVALENT_REWRITE_FAMILIES, NON_EQUIVALENT_FAMILIES
from data.perturb import generate_perturbation_pairs, perturb_external_prompt


def test_generate_perturbation_pairs_covers_all_families() -> None:
    pairs = generate_perturbation_pairs(seed=42)
    fams = {p.family for p in pairs}
    for fam in NON_EQUIVALENT_FAMILIES:
        assert fam in fams
        assert all(p.label == 0 for p in pairs if p.family == fam)
    for fam in EQUIVALENT_REWRITE_FAMILIES:
        assert fam in fams
        assert all(p.label == 1 for p in pairs if p.family == fam)
    assert all(p.prompt_a != p.prompt_b for p in pairs)


def test_perturb_external_prompt_generates_hard_negatives() -> None:
    out = perturb_external_prompt("Should I enable all 5 retries in 10 km tests?", "ext_1")
    fams = {p.family for p in out}
    assert {"negation", "numeric", "unit", "quantifier", "antonym"}.issubset(fams)
    assert all(p.source_question_id == "ext_1" for p in out)
