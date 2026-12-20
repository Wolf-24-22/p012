"""Cross-encoder verifier comparison baseline.

Supports lazy loading of `sentence_transformers.CrossEncoder` or an injectable
scorer callable so unit tests run completely offline.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


class CrossEncoderVerifier:
    """Pairwise cross-encoder returning P(equivalent) in [0, 1]."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        device: str | None = None,
        backend: object | None = None,
        scorer_fn: Callable[[Sequence[tuple[str, str]]], Sequence[float]] | None = None,
        apply_sigmoid: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._backend = backend
        self._scorer_fn = scorer_fn
        self.apply_sigmoid = apply_sigmoid

    def _ensure_backend(self):
        if self._backend is not None:
            return self._backend
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for CrossEncoderVerifier. "
                "Install it with `pip install sentence-transformers`."
            ) from exc
        kwargs = {"device": self.device} if self.device else {}
        self._backend = CrossEncoder(self.model_name, **kwargs)
        return self._backend

    def predict_proba_batch(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        """Score a batch of prompt pairs and return probabilities in [0, 1]."""
        if not pairs:
            return np.zeros((0,), dtype=np.float32)
        if self._scorer_fn is not None:
            raw = np.asarray(self._scorer_fn(pairs), dtype=np.float32)
        else:
            backend = self._ensure_backend()
            raw = np.asarray(backend.predict(list(pairs)), dtype=np.float32)
        probs = _sigmoid(raw) if self.apply_sigmoid else np.clip(raw, 0.0, 1.0)
        return probs.astype(np.float32)

    def predict_proba(self, prompt_a: str, prompt_b: str) -> float:
        """Score a single prompt pair."""
        return float(self.predict_proba_batch([(prompt_a, prompt_b)])[0])
