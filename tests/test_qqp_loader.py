"""Tests for data.qqp_loader."""

from __future__ import annotations

import pytest

from data.qqp_loader import load_qqp


def test_load_qqp_missing_file_gives_instructions(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="QQP file not found"):
        load_qqp(tmp_path / "missing_qqp.tsv")


def test_load_qqp_tsv_preserves_qids(tmp_path) -> None:
    tsv = tmp_path / "qqp.tsv"
    tsv.write_text(
        "id\tqid1\tqid2\tquestion1\tquestion2\tis_duplicate\n"
        "0\t10\t11\tHow to learn Python?\tWhat is the best way to learn Python?\t1\n"
        "1\t11\t12\tWhat is the best way to learn Python?\tWhat is Java?\t0\n",
        encoding="utf-8",
    )
    pairs = load_qqp(tsv)
    assert len(pairs) == 2
    assert pairs[0].qid_a == "qqp_10"
    assert pairs[0].qid_b == "qqp_11"
    assert pairs[0].label == 1
    assert pairs[1].label == 0
