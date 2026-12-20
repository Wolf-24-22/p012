"""Tests for verifier.bi_encoder."""

from __future__ import annotations

import numpy as np
import torch

from embed.encode import HashTfidfEncoder
from verifier.bi_encoder import BiEncoderVerifier, ContrastiveHardNegativeLoss


def test_contrastive_loss_upweights_high_cosine_negatives() -> None:
    loss_fn = ContrastiveHardNegativeLoss(hard_neg_alpha=2.0, use_hard_negative_weighting=True)
    logits = torch.tensor([0.5, 0.5], dtype=torch.float32)
    labels = torch.tensor([0.0, 0.0], dtype=torch.float32)
    loss_easy = loss_fn(logits, labels, torch.tensor([0.1, 0.1]))
    loss_hard = loss_fn(logits, labels, torch.tensor([0.95, 0.95]))
    assert float(loss_hard.item()) > float(loss_easy.item())


def test_bi_encoder_save_load_roundtrip(tmp_path) -> None:
    enc = HashTfidfEncoder(dim=32)
    v = BiEncoderVerifier(embed_dim=32, encoder=enc, feature_mode="full", hidden_dim=32)
    p_before = v.predict_proba("How to bake bread?", "How not to bake bread?")
    assert 0.0 <= p_before <= 1.0

    ckpt = v.save(tmp_path / "ckpt", metadata={"seed": 42})
    v2 = BiEncoderVerifier.load(ckpt, encoder=enc)
    p_after = v2.predict_proba("How to bake bread?", "How not to bake bread?")
    assert np.isclose(p_before, p_after, atol=1e-6)
