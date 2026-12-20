"""NLI bidirectional entailment baseline (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`).

CRITICAL:
- Always resolves entailment/neutral/contradiction column indices dynamically from
  `model.config.id2label` (NEVER hardcoded indices!).
- Automatically selects `cuda`, `mps`, or `cpu`.
- Scores equivalence as symmetric bidirectional entailment:
    * "min"       : min(P(A entails B), P(B entails A))   [strict, default]
    * "geom_mean" : sqrt(P(A entails B) * P(B entails A))
"""

from __future__ import annotations

import math
from typing import Callable, Mapping, Sequence

import numpy as np

from embed.encode import get_device

DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


def find_entailment_index(id2label: Mapping[int | str, str]) -> int:
    """Dynamically locate the entailment class index from Hugging Face `id2label`."""
    for raw_idx, label in id2label.items():
        if "entail" in str(label).lower():
            return int(raw_idx)
    raise ValueError(f"Could not find an 'entailment' label in id2label={dict(id2label)}")


def bidirectional_score(p_ab: float, p_ba: float, agg: str = "min") -> float:
    """Combine forward and reverse entailment probabilities into equivalence score."""
    pa = float(np.clip(p_ab, 0.0, 1.0))
    pb = float(np.clip(p_ba, 0.0, 1.0))
    if agg == "min":
        return min(pa, pb)
    if agg == "geom_mean":
        return math.sqrt(pa * pb)
    if agg == "mean":
        return 0.5 * (pa + pb)
    raise ValueError(f"Unknown aggregation '{agg}'. Use 'min', 'geom_mean', or 'mean'.")


class NLIBaselineVerifier:
    """Bidirectional NLI entailment verifier with dynamic id2label lookup."""

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        *,
        device: str | None = None,
        agg: str = "min",
        batch_size: int = 16,
        entailment_fn: Callable[[Sequence[tuple[str, str]]], Sequence[float]] | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = get_device(device)
        self.agg = agg
        self.batch_size = batch_size
        self._entailment_fn = entailment_fn
        self._tokenizer = None
        self._model = None
        self._entail_idx: int | None = None

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Install `transformers` and `torch` to use NLIBaselineVerifier."
            ) from exc

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._entail_idx = find_entailment_index(self._model.config.id2label)
        self._model.to(self.device)
        self._model.eval()
        self._torch = torch

    def _score_directed(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        if self._entailment_fn is not None:
            return np.asarray(self._entailment_fn(pairs), dtype=np.float32)

        self._ensure_model()
        assert self._tokenizer is not None and self._model is not None and self._entail_idx is not None
        scores: list[float] = []
        torch = self._torch
        for start in range(0, len(pairs), self.batch_size):
            chunk = pairs[start : start + self.batch_size]
            premises = [a for a, _ in chunk]
            hypotheses = [b for _, b in chunk]
            enc = self._tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self._model(**enc).logits
                probs = torch.softmax(logits, dim=-1)[:, self._entail_idx]
            scores.extend(probs.cpu().numpy().tolist())
        return np.asarray(scores, dtype=np.float32)

    def predict_proba_batch(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.zeros((0,), dtype=np.float32)
        rev = [(b, a) for a, b in pairs]
        p_ab = self._score_directed(pairs)
        p_ba = self._score_directed(rev)
        return np.array(
            [bidirectional_score(float(a), float(b), agg=self.agg) for a, b in zip(p_ab, p_ba)],
            dtype=np.float32,
        )

    def predict_proba(self, prompt_a: str, prompt_b: str) -> float:
        return float(self.predict_proba_batch([(prompt_a, prompt_b)])[0])
