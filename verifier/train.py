"""3-seed & LOFO resumable training pipeline for the BiEncoderVerifier.

Hygiene invariants:
  - Runs `assert_no_leakage(train, dev, test, heldout_family=...)` before training.
  - Selects the best epoch strictly by DEV AUPRC / BCE loss — NEVER touches test.
  - Saves model checkpoints, per-epoch training curves, `protocol_sha256`, and
    `job_fingerprint` so every `(fold, seed)` resumes cleanly without retraining.
  - Fails loudly if `git_hash` is `'uncommitted'` during CLI / strict real runs.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

from data import PromptPair
from data.splits import assert_no_leakage, make_all_lofo_splits
from embed.encode import EmbeddingEncoder, HashTfidfEncoder, get_device
from models.config import compute_fingerprint, get_git_hash, get_protocol_hash, require_git_commit
from verifier.bi_encoder import BiEncoderVerifier, ContrastiveHardNegativeLoss
from verifier.features import build_pair_features


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _encode_pairs(encoder: Any, pairs: list[PromptPair]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    texts = [t for p in pairs for t in (p.prompt_a, p.prompt_b)]
    vecs = encoder.encode(texts)
    u = vecs[0::2]
    v = vecs[1::2]
    cos = np.sum(u * v, axis=1).astype(np.float32)
    y = np.array([p.label for p in pairs], dtype=np.float32)
    return u, v, cos, y


def train_single_seed(
    train_pairs: list[PromptPair],
    dev_pairs: list[PromptPair],
    test_pairs: list[PromptPair],
    encoder: Any,
    *,
    seed: int = 42,
    feature_mode: str = "full",
    hidden_dim: int = 128,
    dropout: float = 0.2,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    use_hard_negative_weighting: bool = True,
    heldout_family: str | None = None,
    output_dir: str | Path | None = None,
    device: str | None = None,
    resume: bool = True,
    require_committed: bool = False,
) -> dict[str, Any]:
    """Train one BiEncoderVerifier seed with best-dev-epoch checkpointing and resume."""
    assert_no_leakage(train_pairs, dev_pairs, test_pairs, heldout_family=heldout_family)
    git_hash = require_git_commit() if require_committed else get_git_hash()
    protocol_sha = get_protocol_hash()
    data_fp = compute_fingerprint([p.pair_id for p in train_pairs])
    encoder_name = getattr(encoder, "model_name", "unknown")
    job_fp = compute_fingerprint(
        {
            "seed": seed,
            "feature_mode": feature_mode,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "use_hard_negative_weighting": use_hard_negative_weighting,
            "heldout_family": heldout_family,
            "encoder_model": encoder_name,
            "dataset_fingerprint": data_fp,
            "protocol_sha256": protocol_sha,
        }
    )

    dev_str = get_device(device)
    if resume and output_dir is not None:
        save_dir = Path(output_dir)
        meta_path = save_dir / "meta.json"
        model_path = save_dir / "model.pt"
        hist_path = save_dir / "history.json"
        if meta_path.exists() and model_path.exists() and hist_path.exists():
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if existing_meta.get("job_fingerprint") == job_fp:
                loaded_v = BiEncoderVerifier.load(save_dir, encoder=encoder, device=dev_str)
                loaded_hist = json.loads(hist_path.read_text(encoding="utf-8"))
                existing_meta["resumed"] = True
                return {"verifier": loaded_v, "history": loaded_hist, "metadata": existing_meta}

    _seed_everything(seed)

    u_tr, v_tr, c_tr, y_tr = _encode_pairs(encoder, train_pairs)
    u_dv, v_dv, c_dv, y_dv = _encode_pairs(encoder, dev_pairs)

    X_tr = build_pair_features(u_tr, v_tr, mode=feature_mode)
    X_dv = build_pair_features(u_dv, v_dv, mode=feature_mode)

    verifier = BiEncoderVerifier(
        embed_dim=u_tr.shape[1],
        encoder=encoder,
        feature_mode=feature_mode,
        hidden_dim=hidden_dim,
        dropout=dropout,
        device=dev_str,
    )
    optimizer = torch.optim.AdamW(verifier.model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = ContrastiveHardNegativeLoss(
        use_hard_negative_weighting=use_hard_negative_weighting
    )

    ds = TensorDataset(
        torch.from_numpy(X_tr),
        torch.from_numpy(y_tr),
        torch.from_numpy(c_tr),
    )
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)

    X_dv_t = torch.from_numpy(X_dv).to(dev_str)
    y_dv_t = torch.from_numpy(y_dv).to(dev_str)
    c_dv_t = torch.from_numpy(c_dv).to(dev_str)

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        verifier.model.train()
        tr_losses: list[float] = []
        for xb, yb, cb in loader:
            xb, yb, cb = xb.to(dev_str), yb.to(dev_str), cb.to(dev_str)
            optimizer.zero_grad()
            logits = verifier.model(xb)
            loss = loss_fn(logits, yb, cb)
            loss.backward()
            optimizer.step()
            tr_losses.append(float(loss.item()))

        verifier.model.eval()
        with torch.no_grad():
            dv_logits = verifier.model(X_dv_t)
            dv_loss = float(loss_fn(dv_logits, y_dv_t, c_dv_t).item())
            dv_probs = torch.sigmoid(dv_logits).cpu().numpy()

        if len(np.unique(y_dv)) > 1:
            dv_auprc = float(average_precision_score(y_dv, dv_probs))
        else:
            dv_auprc = 0.0
        dv_acc = float(np.mean((dv_probs >= 0.5).astype(np.float32) == y_dv))
        selection_metric = dv_auprc if len(np.unique(y_dv)) > 1 else -dv_loss

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(np.mean(tr_losses)),
                "dev_loss": dv_loss,
                "dev_auprc": dv_auprc,
                "dev_acc": dv_acc,
            }
        )
        if selection_metric >= best_score:
            best_score = selection_metric
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in verifier.model.state_dict().items()}

    if best_state is not None:
        verifier.model.load_state_dict(best_state)
        verifier.model.to(dev_str)
    verifier.model.eval()

    meta = {
        "seed": seed,
        "feature_mode": feature_mode,
        "use_hard_negative_weighting": use_hard_negative_weighting,
        "heldout_family": heldout_family,
        "best_epoch": best_epoch,
        "best_dev_metric": best_score,
        "encoder_model": encoder_name,
        "dataset_fingerprint": data_fp,
        "job_fingerprint": job_fp,
        "protocol_sha256": protocol_sha,
        "git_hash": git_hash,
        "resumed": False,
    }

    if output_dir is not None:
        save_dir = Path(output_dir)
        verifier.save(save_dir, metadata=meta)
        (save_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    return {"verifier": verifier, "history": history, "metadata": meta}


def train_multi_seed(
    train_pairs: list[PromptPair],
    dev_pairs: list[PromptPair],
    test_pairs: list[PromptPair],
    encoder: Any,
    *,
    seeds: tuple[int, ...] = (42, 1337, 2026),
    output_dir: str | Path | None = None,
    resume: bool = True,
    require_committed: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Train across multiple seeds (default 3) with per-seed resumable checkpoints."""
    runs: list[dict[str, Any]] = []
    base = Path(output_dir) if output_dir is not None else None
    for seed in seeds:
        sub = base / f"seed_{seed}" if base is not None else None
        runs.append(
            train_single_seed(
                train_pairs,
                dev_pairs,
                test_pairs,
                encoder,
                seed=seed,
                output_dir=sub,
                resume=resume,
                require_committed=require_committed,
                **kwargs,
            )
        )
    summary = {
        "seeds": list(seeds),
        "dev_metrics": [r["metadata"]["best_dev_metric"] for r in runs],
        "mean_dev_metric": float(np.mean([r["metadata"]["best_dev_metric"] for r in runs])),
        "std_dev_metric": float(np.std([r["metadata"]["best_dev_metric"] for r in runs])),
        "resumed_seeds": [r["metadata"]["seed"] for r in runs if r["metadata"].get("resumed")],
        "protocol_sha256": get_protocol_hash(),
    }
    if base is not None:
        base.mkdir(parents=True, exist_ok=True)
        (base / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"runs": runs, "summary": summary}


def train_lofo_all_seeds(
    pairs: list[PromptPair],
    encoder: Any,
    *,
    seeds: tuple[int, ...] = (42, 1337, 2026),
    output_dir: str | Path = "results/checkpoints/lofo",
    resume: bool = True,
    require_committed: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Train every D1 LOFO fold across all seeds, resumable per `(fold, seed)`."""
    base = Path(output_dir)
    all_lofo = make_all_lofo_splits(pairs, seed=seeds[0])
    folds: dict[str, Any] = {}
    for fam, l_split in all_lofo.items():
        fold_dir = base / f"lofo_{fam}"
        folds[fam] = train_multi_seed(
            l_split.train,
            l_split.dev,
            l_split.test,
            encoder,
            seeds=seeds,
            output_dir=fold_dir,
            heldout_family=fam,
            resume=resume,
            require_committed=require_committed,
            **kwargs,
        )
    return folds


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Train bi-encoder verifier across 3 seeds.")
    parser.add_argument("--output-dir", default="results/checkpoints/bi_encoder")
    parser.add_argument("--feature-mode", default="full")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2026])
    parser.add_argument("--offline-smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--lofo", action="store_true", help="Train all 7 LOFO folds x seeds.")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    args = parser.parse_args()

    from data.perturb import generate_perturbation_pairs
    from data.splits import make_in_distribution_splits

    pairs = generate_perturbation_pairs(seed=args.seeds[0])
    split = make_in_distribution_splits(pairs, seed=args.seeds[0])
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "train": len(split.train),
                    "dev": len(split.dev),
                    "test": len(split.test),
                    "seeds": list(args.seeds),
                    "lofo": args.lofo,
                    "feature_mode": args.feature_mode,
                    "model": "hash-tfidf-offline" if args.offline_smoke else args.model,
                    "protocol_sha256": get_protocol_hash(),
                    "git_hash": get_git_hash(),
                },
                indent=2,
            )
        )
        return

    require_git_commit()
    encoder = HashTfidfEncoder() if args.offline_smoke else EmbeddingEncoder(args.model)
    if args.lofo:
        folds = train_lofo_all_seeds(
            pairs,
            encoder,
            seeds=tuple(args.seeds),
            epochs=args.epochs,
            feature_mode=args.feature_mode,
            output_dir=args.output_dir,
            resume=not args.no_resume,
            require_committed=True,
        )
        print(json.dumps({f: v["summary"] for f, v in folds.items()}, indent=2))
    else:
        result = train_multi_seed(
            split.train,
            split.dev,
            split.test,
            encoder,
            seeds=tuple(args.seeds),
            epochs=args.epochs,
            feature_mode=args.feature_mode,
            output_dir=args.output_dir,
            resume=not args.no_resume,
            require_committed=True,
        )
        print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    _cli()
