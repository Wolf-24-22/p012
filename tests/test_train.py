"""Tests for verifier.train (3-seed offline training + per-seed/fold resumability)."""

from __future__ import annotations

from data.perturb import generate_perturbation_pairs
from data.splits import make_in_distribution_splits
from embed.encode import HashTfidfEncoder
from verifier.train import train_multi_seed


def test_train_multi_seed_saves_and_resumes_checkpoints(tmp_path) -> None:
    pairs = generate_perturbation_pairs(seed=42)
    split = make_in_distribution_splits(pairs, seed=42)
    enc = HashTfidfEncoder(dim=64)

    res = train_multi_seed(
        split.train,
        split.dev,
        split.test,
        enc,
        seeds=(42, 1337, 2026),
        epochs=2,
        batch_size=16,
        hidden_dim=32,
        output_dir=tmp_path / "bi_enc",
        resume=False,
    )
    assert len(res["runs"]) == 3
    assert res["summary"]["resumed_seeds"] == []
    assert (tmp_path / "bi_enc" / "summary.json").exists()
    for s in (42, 1337, 2026):
        assert (tmp_path / "bi_enc" / f"seed_{s}" / "model.pt").exists()
        assert (tmp_path / "bi_enc" / f"seed_{s}" / "history.json").exists()

    # Second run with resume=True must reload all 3 seeds from disk without retraining.
    res2 = train_multi_seed(
        split.train,
        split.dev,
        split.test,
        enc,
        seeds=(42, 1337, 2026),
        epochs=2,
        batch_size=16,
        hidden_dim=32,
        output_dir=tmp_path / "bi_enc",
        resume=True,
    )
    assert res2["summary"]["resumed_seeds"] == [42, 1337, 2026]
