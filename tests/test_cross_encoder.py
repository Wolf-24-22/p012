"""Tests for verifier.cross_encoder (offline mock scorer + resumable fine-tune manifest)."""

from __future__ import annotations

import json
from pathlib import Path

from data.perturb import generate_perturbation_pairs
from data.splits import make_lofo_splits
from verifier.cross_encoder import CrossEncoderVerifier, finetune_cross_encoder


def test_cross_encoder_with_injected_scorer() -> None:
    ce = CrossEncoderVerifier(scorer_fn=lambda pairs: [3.0 if "same" in a else -3.0 for a, _ in pairs])
    assert ce.predict_proba("same intent", "same intent") > 0.9
    assert ce.predict_proba("diff intent", "opposite intent") < 0.1


def test_finetune_cross_encoder_dry_run_and_resume(tmp_path) -> None:
    pairs = generate_perturbation_pairs(seed=42)
    split = make_lofo_splits(pairs, "negation", seed=42)
    dry = finetune_cross_encoder(
        split.train,
        split.dev,
        split.test,
        output_dir=tmp_path / "ce_ft",
        heldout_family="negation",
        seed=42,
        dry_run=True,
    )
    assert dry["dry_run"] is True
    assert "protocol_sha256" in dry
    assert "job_fingerprint" in dry

    fold_dir = Path(dry["output_dir"])
    fold_dir.mkdir(parents=True, exist_ok=True)
    completed = dict(dry, status="completed", dry_run=False)
    (fold_dir / "manifest.json").write_text(json.dumps(completed), encoding="utf-8")

    resumed = finetune_cross_encoder(
        split.train,
        split.dev,
        split.test,
        output_dir=tmp_path / "ce_ft",
        heldout_family="negation",
        seed=42,
        dry_run=False,
        resume=True,
    )
    assert resumed["resumed"] is True
