"""Lightweight bi-encoder equivalence verifier (Stage-2 core contribution).

Why a bi-encoder verifier with precomputed embeddings?
  - Stage 1 already computes the query embedding `u` and stores cached embedding `v`.
  - Stage 2 only runs a tiny 2-layer MLP on `[u, v, |u-v|, u*v, cosine]`, taking
    microseconds on CPU instead of running a full cross-encoder transformer pass.
  - Training uses `ContrastiveHardNegativeLoss`, combining binary cross-entropy
    with a margin-based contrastive term that upweights high-cosine hard negatives
    (pairs where plain embedding similarity fails most badly).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from verifier.features import build_pair_features, feature_dim


class BiEncoderMLP(nn.Module):
    """Compact MLP classification head over pairwise embedding features."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(max(16, hidden_dim // 2), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ContrastiveHardNegativeLoss(nn.Module):
    """BCE loss plus hard-negative-focused contrastive margin penalty.

    When `use_hard_negative_weighting=True`, negative pairs (`y=0`) whose raw
    cosine similarity is high (the exact false-positive danger zone) receive a
    higher sample weight `1 + hard_neg_alpha * clamp(cosine, 0, 1)`.
    """

    def __init__(
        self,
        *,
        hard_neg_alpha: float = 2.0,
        margin: float = 0.25,
        margin_weight: float = 0.35,
        use_hard_negative_weighting: bool = True,
    ) -> None:
        super().__init__()
        self.hard_neg_alpha = hard_neg_alpha
        self.margin = margin
        self.margin_weight = margin_weight
        self.use_hard_negative_weighting = use_hard_negative_weighting
        self._bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        cosines: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bce_vec = self._bce(logits, labels)
        if self.use_hard_negative_weighting and cosines is not None:
            neg_mask = 1.0 - labels
            weights = 1.0 + self.hard_neg_alpha * neg_mask * torch.clamp(cosines, 0.0, 1.0)
            bce_loss = torch.mean(bce_vec * weights)
        else:
            bce_loss = torch.mean(bce_vec)

        probs = torch.sigmoid(logits)
        # Encourage positives above (1 - margin) and negatives below margin.
        pos_pen = labels * torch.relu((1.0 - self.margin) - probs) ** 2
        neg_pen = (1.0 - labels) * torch.relu(probs - self.margin) ** 2
        margin_loss = torch.mean(pos_pen + neg_pen)

        return bce_loss + self.margin_weight * margin_loss


class BiEncoderVerifier:
    """Wrapper exposing uniform `predict_proba` API and checkpoint persistence."""

    def __init__(
        self,
        embed_dim: int,
        *,
        encoder: Any | None = None,
        feature_mode: str = "full",
        hidden_dim: int = 128,
        dropout: float = 0.2,
        device: str = "cpu",
    ) -> None:
        self.embed_dim = int(embed_dim)
        self.encoder = encoder
        self.feature_mode = feature_mode
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.device = device
        self.model = BiEncoderMLP(
            in_dim=feature_dim(self.embed_dim, self.feature_mode),
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        ).to(self.device)
        self.model.eval()

    def predict_proba_from_embeddings(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Predict P(equivalent) directly from precomputed embedding arrays."""
        feats = build_pair_features(u, v, mode=self.feature_mode)
        if feats.ndim == 1:
            feats = feats[None, :]
        self.model.eval()
        with torch.no_grad():
            x = torch.from_numpy(feats).to(self.device)
            probs = torch.sigmoid(self.model(x)).cpu().numpy()
        return probs.astype(np.float32)

    def predict_proba(self, prompt_a: str, prompt_b: str) -> float:
        """Predict P(equivalent) for a single prompt pair."""
        if self.encoder is None:
            raise RuntimeError("BiEncoderVerifier requires an encoder for text prediction.")
        vecs = self.encoder.encode([prompt_a, prompt_b])
        return float(self.predict_proba_from_embeddings(vecs[0], vecs[1])[0])

    def predict_proba_batch(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        """Predict P(equivalent) for a batch of (prompt_a, prompt_b) pairs."""
        if not pairs:
            return np.zeros((0,), dtype=np.float32)
        if self.encoder is None:
            raise RuntimeError("BiEncoderVerifier requires an encoder for text prediction.")
        texts = [t for a, b in pairs for t in (a, b)]
        vecs = self.encoder.encode(texts)
        return self.predict_proba_from_embeddings(vecs[0::2], vecs[1::2])

    def save(self, directory: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        """Save model weights and architecture metadata to a directory."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), out / "model.pt")
        meta = {
            "embed_dim": self.embed_dim,
            "feature_mode": self.feature_mode,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            **(metadata or {}),
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        encoder: Any | None = None,
        device: str = "cpu",
    ) -> "BiEncoderVerifier":
        """Restore a saved BiEncoderVerifier checkpoint."""
        in_dir = Path(directory)
        meta = json.loads((in_dir / "meta.json").read_text(encoding="utf-8"))
        verifier = cls(
            embed_dim=int(meta["embed_dim"]),
            encoder=encoder,
            feature_mode=str(meta["feature_mode"]),
            hidden_dim=int(meta["hidden_dim"]),
            dropout=float(meta["dropout"]),
            device=device,
        )
        state = torch.load(in_dir / "model.pt", map_location=device, weights_only=True)
        verifier.model.load_state_dict(state)
        verifier.model.eval()
        return verifier
