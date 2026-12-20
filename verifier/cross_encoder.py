"""Cross-encoder verifier baselines: off-the-shelf (`cross_encoder_ots`) & fine-tuned (`cross_encoder_ft`).

Supports lazy loading of `sentence_transformers.CrossEncoder` or an injectable
scorer callable so unit tests run completely offline. Fine-tuning uses plain
PyTorch `BCEWithLogitsLoss` on the sequence-classification head so it works
cleanly across `sentence-transformers` v2–v6 and is resumable per `(fold, seed)`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from data import PromptPair
from data.splits import assert_no_leakage
from embed.encode import get_device
from models.config import compute_fingerprint, get_git_hash, get_protocol_hash, require_git_commit

DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


class CrossEncoderVerifier:
    """Pairwise cross-encoder returning P(equivalent) in [0, 1]."""

    def __init__(
        self,
        model_name: str = DEFAULT_CROSS_ENCODER_MODEL,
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


def finetune_cross_encoder(
    train_pairs: list[PromptPair],
    dev_pairs: list[PromptPair],
    test_pairs: list[PromptPair] | None = None,
    *,
    base_model: str = DEFAULT_CROSS_ENCODER_MODEL,
    output_dir: str | Path = "results/checkpoints/cross_encoder_ft",
    seed: int = 42,
    epochs: int = 1,
    batch_size: int = 64,
    lr: float = 3e-5,
    max_length: int = 128,
    heldout_family: str | None = None,
    device: str | None = None,
    dry_run: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Fine-tune `ms-marco-MiniLM` cross-encoder on training pairs (resumable per fold & seed)."""
    assert_no_leakage(
        train_pairs,
        dev_pairs,
        test_pairs or [],
        heldout_family=heldout_family,
    )
    git_hash = get_git_hash() if dry_run else require_git_commit()
    protocol_sha = get_protocol_hash()
    fold_name = f"lofo_{heldout_family}" if heldout_family else "in_dist"
    out_path = Path(output_dir) / fold_name / f"seed_{seed}"
    data_fp = compute_fingerprint([p.pair_id for p in train_pairs])
    job_fp = compute_fingerprint(
        {
            "type": "cross_encoder_ft",
            "base_model": base_model,
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "max_length": max_length,
            "heldout_family": heldout_family,
            "dataset_fingerprint": data_fp,
            "protocol_sha256": protocol_sha,
        }
    )

    manifest: dict[str, Any] = {
        "base_model": base_model,
        "output_dir": str(out_path),
        "fold": fold_name,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "heldout_family": heldout_family,
        "train_count": len(train_pairs),
        "dev_count": len(dev_pairs),
        "dataset_fingerprint": data_fp,
        "job_fingerprint": job_fp,
        "protocol_sha256": protocol_sha,
        "git_hash": git_hash,
        "dry_run": dry_run,
        "resumed": False,
        "status": "dry_run" if dry_run else "completed",
    }

    if dry_run:
        return manifest

    manifest_path = out_path / "manifest.json"
    if resume and manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("job_fingerprint") == job_fp and existing.get("status") == "completed":
            existing["resumed"] = True
            return existing

    try:
        import torch
        import torch.nn as nn
        from sklearn.metrics import average_precision_score
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Install `torch`, `transformers`, and `scikit-learn` to fine-tune the cross-encoder."
        ) from exc

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev_str = get_device(device)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=1)
    model.to(dev_str)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    rng = random.Random(seed)
    best_auprc = -1.0
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_pairs)))
        rng.shuffle(order)
        tr_losses: list[float] = []
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            batch = [train_pairs[i] for i in idxs]
            enc = tokenizer(
                [p.prompt_a for p in batch],
                [p.prompt_b for p in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(dev_str)
            labels = torch.tensor([float(p.label) for p in batch], dtype=torch.float32, device=dev_str)
            optimizer.zero_grad()
            logits = model(**enc).logits.squeeze(-1)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            tr_losses.append(float(loss.item()))

        # Select best epoch strictly on DEV.
        model.eval()
        dev_probs: list[float] = []
        dev_y = np.array([int(p.label) for p in dev_pairs], dtype=int)
        with torch.no_grad():
            for start in range(0, len(dev_pairs), batch_size):
                chunk = dev_pairs[start : start + batch_size]
                enc = tokenizer(
                    [p.prompt_a for p in chunk],
                    [p.prompt_b for p in chunk],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(dev_str)
                logits = model(**enc).logits.squeeze(-1)
                dev_probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
        auprc = float(average_precision_score(dev_y, dev_probs)) if len(np.unique(dev_y)) > 1 else 0.0
        history.append({"epoch": float(epoch), "train_loss": float(np.mean(tr_losses)), "dev_auprc": auprc})
        if auprc >= best_auprc:
            best_auprc = auprc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))
    manifest["best_epoch"] = best_epoch
    manifest["best_dev_auprc"] = best_auprc
    manifest["history"] = history
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
