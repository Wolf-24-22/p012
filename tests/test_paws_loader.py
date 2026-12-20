"""Tests for data.paws_loader."""

from __future__ import annotations

import pytest

from data.paws_loader import load_paws


def test_load_paws_missing_file_gives_instructions(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="PAWS file not found"):
        load_paws(tmp_path / "missing_paws.tsv")


def test_load_paws_tsv(tmp_path) -> None:
    tsv = tmp_path / "paws.tsv"
    tsv.write_text(
        "id\tsentence1\tsentence2\tlabel\n"
        "1\tAlice saw Bob in Paris.\tBob saw Alice in Paris.\t0\n"
        "2\tThe cat sat on the mat.\tOn the mat sat the cat.\t1\n",
        encoding="utf-8",
    )
    pairs = load_paws(tsv)
    assert len(pairs) == 2
    assert pairs[0].family == "paws_adversarial_swap"
    assert pairs[1].family == "paws_paraphrase"
