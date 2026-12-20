"""LangCache-style contrastive hard-negative embedding fine-tuning baseline.

CRITICAL HYGIENE:
- Runs `assert_no_leakage(train, dev, test)` before training.
- Fine-tunes ONLY on `train` (never sees held-out LOFO families or handwritten test).
- Enforces committed git state (`require_git_commit()`) for non-dry-run jobs.
- Resumable per fold and per seed via deterministic `job_fingerprint` + `protocol_sha256`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from data import PromptPair
from data.splits import assert_no_leakage
from models.config import compute_fingerprint, get_git_hash, get_protocol_hash, require_git_commit


def set_seed(seed: int) -> None:
    """Fix Python and NumPy (and PyTorch when installed) random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def build_contrastive_examples(train_pairs: list[PromptPair]) -> list[tuple[str, str, float]]:
    """Convert PromptPair records into (text_a, text_b, target_cosine) training tuples."""
    return [(p.prompt_a, p.prompt_b, float(p.label)) for p in train_pairs]


def finetune_embedding_model(
    train_pairs: list[PromptPair],
    dev_pairs: list[PromptPair],
    test_pairs: list[PromptPair] | None = None,
    *,
    base_model: str = "BAAI/bge-small-en-v1.5",
    output_dir: str | Path = "results/checkpoints/ft_embedding",
    seed: int = 42,
    epochs: int = 1,
    batch_size: int = 64,
    lr: float = 3e-5,
    margin: float = 0.5,
    max_seq_length: int = 128,
    heldout_family: str | None = None,
    dry_run: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Fine-tune a bi-encoder with OnlineContrastiveLoss (resumable per fold & seed)."""
    assert_no_leakage(
        train_pairs,
        dev_pairs,
        test_pairs or [],
        heldout_family=heldout_family,
    )
    set_seed(seed)

    git_hash = get_git_hash() if dry_run else require_git_commit()
    protocol_sha = get_protocol_hash()
    fold_name = f"lofo_{heldout_family}" if heldout_family else "in_dist"
    out_path = Path(output_dir) / fold_name / f"seed_{seed}"
    n_pos = sum(1 for p in train_pairs if p.label == 1)
    n_neg = sum(1 for p in train_pairs if p.label == 0)
    data_fp = compute_fingerprint([p.pair_id for p in train_pairs])
    job_fp = compute_fingerprint(
        {
            "base_model": base_model,
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "margin": margin,
            "max_seq_length": max_seq_length,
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
        "margin": margin,
        "max_seq_length": max_seq_length,
        "heldout_family": heldout_family,
        "train_count": len(train_pairs),
        "train_pos": n_pos,
        "train_neg": n_neg,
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
        from sentence_transformers import InputExample, SentenceTransformer, losses
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise ImportError(
            "Install `sentence-transformers` and `torch` to run real embedding fine-tuning."
        ) from exc

    out_path.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(base_model)
    model.max_seq_length = max_seq_length
    examples = [
        InputExample(texts=[a, b], label=y) for a, b, y in build_contrastive_examples(train_pairs)
    ]
    loader = DataLoader(examples, shuffle=True, batch_size=batch_size)
    loss_fn = losses.OnlineContrastiveLoss(model=model, margin=margin)

    warmup = max(1, int(0.1 * len(loader) * epochs))
    model.fit(
        train_objectives=[(loader, loss_fn)],
        epochs=epochs,
        warmup_steps=warmup,
        optimizer_params={"lr": lr},
        show_progress_bar=False,
    )
    model.save(str(out_path))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def finetune_multi_seed(
    train_pairs: list[PromptPair],
    dev_pairs: list[PromptPair],
    test_pairs: list[PromptPair] | None = None,
    *,
    seeds: tuple[int, ...] = (42, 1337, 2026),
    output_dir: str | Path = "results/checkpoints/ft_embedding",
    resume: bool = True,
    dry_run: bool = False,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Run resumable hard-negative embedding fine-tuning across all specified seeds."""
    return [
        finetune_embedding_model(
            train_pairs,
            dev_pairs,
            test_pairs,
            output_dir=output_dir,
            seed=s,
            resume=resume,
            dry_run=dry_run,
            **kwargs,
        )
        for s in seeds
    ]


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune embedding baseline (LangCache-style).")
    parser.add_argument("--base-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--output-dir", default="results/checkpoints/ft_embedding")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2026])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    from data.perturb import generate_perturbation_pairs
    from data.splits import make_in_distribution_splits

    pairs = generate_perturbation_pairs(seed=args.seeds[0])
    split = make_in_distribution_splits(pairs, seed=args.seeds[0])
    manifests = finetune_multi_seed(
        split.train,
        split.dev,
        split.test,
        base_model=args.base_model,
        output_dir=args.output_dir,
        seeds=tuple(args.seeds),
        epochs=args.epochs,
        dry_run=args.dry_run,
        resume=not args.no_resume,
    )
    print(json.dumps(manifests, indent=2))


if __name__ == "__main__":
    _cli()
