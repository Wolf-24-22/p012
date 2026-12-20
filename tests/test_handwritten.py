"""Tests for data.handwritten (blind audit sheet & two-annotator kappa)."""

from __future__ import annotations

import csv

from data.handwritten import (
    BLIND_AUDIT_COLUMNS,
    compute_human_agreement,
    compute_inter_annotator_agreement,
    export_blind_audit_sheet,
    load_annotator_sheet,
    load_handwritten_pairs,
)


def test_handwritten_file_valid_and_has_200_plus_pairs() -> None:
    pairs = load_handwritten_pairs()
    assert len(pairs) >= 200
    assert any(p.label == 0 for p in pairs)
    assert any(p.label == 1 for p in pairs)


def test_blind_audit_sheet_hides_draft_labels_and_includes_public_sample(tmp_path) -> None:
    from data import PromptPair

    pairs = load_handwritten_pairs()
    public_pairs = [
        PromptPair(f"qqp_{i}", f"Pub Q1 {i}", f"Pub Q2 {i}", i % 2, "qqp", "qqp_paraphrase" if i % 2 else "qqp_negative", f"s_{i}")
        for i in range(120)
    ]
    out_csv = tmp_path / "blind.csv"
    export_blind_audit_sheet(
        pairs, out_csv, sample_size=40, public_pairs=public_pairs, public_sample_size=100, seed=42
    )

    with out_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == BLIND_AUDIT_COLUMNS
        assert "label" not in (reader.fieldnames or [])
        assert "family" not in (reader.fieldnames or [])
        assert "source" not in (reader.fieldnames or [])
        rows = list(reader)
        assert len(rows) == 140
        assert sum(1 for r in rows if r["pair_id"].startswith("qqp_")) == 100
        assert all(r["annotator_label"] == "" for r in rows)


def test_two_annotator_sheet_load_and_kappa(tmp_path) -> None:
    pairs = load_handwritten_pairs()[:20]
    a_csv = tmp_path / "ann_a.csv"
    b_csv = tmp_path / "ann_b.csv"
    for path, flip_idx in ((a_csv, None), (b_csv, 0)):
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(BLIND_AUDIT_COLUMNS))
            writer.writeheader()
            for i, p in enumerate(pairs):
                lbl = (1 - p.label) if i == flip_idx else p.label
                writer.writerow(
                    {
                        "pair_id": p.pair_id,
                        "prompt_a": p.prompt_a,
                        "prompt_b": p.prompt_b,
                        "annotator_label": str(lbl),
                        "notes": "",
                    }
                )

    la = load_annotator_sheet(a_csv)
    lb = load_annotator_sheet(b_csv)
    report = compute_inter_annotator_agreement(la, lb, pairs=pairs)
    assert report["n_checked"] == 20
    assert report["raw_agreement"] == 19 / 20
    assert report["disagreement_count"] == 1
    assert report["disagreement_pair_ids"] == [pairs[0].pair_id]
    assert "per_family" in report
    assert -1.0 <= report["cohens_kappa"] <= 1.0


def test_compute_human_agreement() -> None:
    pairs = load_handwritten_pairs()[:20]
    labels = {p.pair_id: p.label for p in pairs}
    labels[pairs[0].pair_id] = 1 - pairs[0].label
    report = compute_human_agreement(pairs, labels)
    assert report["n_checked"] == 20
    assert report["raw_agreement"] == 19 / 20
    assert 0.0 <= report["cohens_kappa"] <= 1.0
