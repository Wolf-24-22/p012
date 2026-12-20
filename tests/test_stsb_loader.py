"""Tests for data.stsb_loader."""

from __future__ import annotations

import pytest

from data.stsb_loader import load_stsb, map_stsb_score


def test_map_stsb_score_drops_gray_zone() -> None:
    assert map_stsb_score(4.8) == 1
    assert map_stsb_score(4.5) == 1
    assert map_stsb_score(3.7) is None
    assert map_stsb_score(3.0) == 0
    assert map_stsb_score(1.2) == 0


def test_load_stsb_missing_file_gives_instructions(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="STS-B file not found"):
        load_stsb(tmp_path / "missing_stsb.tsv")


def test_load_stsb_filters_middle_scores(tmp_path) -> None:
    tsv = tmp_path / "stsb.tsv"
    tsv.write_text(
        "index\tsentence1\tsentence2\tscore\n"
        "0\tA dog runs.\tA dog is running.\t4.8\n"
        "1\tA dog runs.\tA cat sleeps.\t0.4\n"
        "2\tA man eats.\tA man cooks.\t3.6\n",
        encoding="utf-8",
    )
    pairs = load_stsb(tsv)
    assert len(pairs) == 2
    assert {p.label for p in pairs} == {0, 1}
