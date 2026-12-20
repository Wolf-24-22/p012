"""Tests for embed.finetune_embedding (resumable per fold & seed)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data.perturb import generate_perturbation_pairs
from data.splits import DataLeakageError, make_lofo_splits
from embed.finetune_embedding import build_contrastive_examples, finetune_embedding_model


def test_dry_run_and_leakage_guard(tmp_path) -> None:
    pairs = generate_perturbation_pairs(seed=42)
    split = make_lofo_splits(pairs, "negation", seed=42)

    examples = build_contrastive_examples(split.train)
    assert len(examples) == len(split.train)

    manifest = finetune_embedding_model(
        split.train,
        split.dev,
        split.test,
        output_dir=tmp_path / "ft",
        heldout_family="negation",
        dry_run=True,
    )
    assert manifest["dry_run"] is True
    assert manifest["heldout_family"] == "negation"
    assert "protocol_sha256" in manifest
    assert "job_fingerprint" in manifest

    # Injecting held-out family into train must trigger DataLeakageError.
    with pytest.raises(DataLeakageError):
        finetune_embedding_model(
            split.train + split.test[:1],
            split.dev,
            split.test[1:],
            output_dir=tmp_path / "ft2",
            heldout_family="negation",
            dry_run=True,
        )


def test_finetune_resumes_completed_manifest(tmp_path) -> None:
    pairs = generate_perturbation_pairs(seed=42)
    split = make_lofo_splits(pairs, "numeric", seed=42)
    dry = finetune_embedding_model(
        split.train,
        split.dev,
        split.test,
        output_dir=tmp_path / "ft_res",
        heldout_family="numeric",
        seed=42,
        dry_run=True,
    )
    # Simulate a previously completed training run matching job_fingerprint.
    fold_dir = Path(dry["output_dir"])
    fold_dir.mkdir(parents=True, exist_ok=True)
    completed = dict(dry, status="completed", dry_run=False)
    (fold_dir / "manifest.json").write_text(json.dumps(completed), encoding="utf-8")

    resumed = finetune_embedding_model(
        split.train,
        split.dev,
        split.test,
        output_dir=tmp_path / "ft_res",
        heldout_family="numeric",
        seed=42,
        dry_run=False,
        resume=True,
    )
    assert resumed["resumed"] is True
    assert resumed["job_fingerprint"] == dry["job_fingerprint"]
