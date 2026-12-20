"""DEV-only threshold tuning for similarity-only and 3-band verified policies.

Enforces the strict hygiene rule: NEVER tune thresholds on `test` or `handwritten`.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _guard_split_name(split_name: str) -> None:
    low = split_name.strip().lower()
    if low in {"test", "handwritten", "heldout", "held_out"} or "test" in low:
        raise ValueError(
            f"Refusing to tune thresholds on split '{split_name}'. "
            "Thresholds must be tuned strictly on DEV only!"
        )


def tune_similarity_threshold(
    dev_y: Sequence[int],
    dev_sims: Sequence[float],
    *,
    split_name: str = "dev",
    fp_budget: float | None = None,
) -> float:
    """Tune single similarity cutoff on DEV (maximizing F1, or TPR under FP budget)."""
    _guard_split_name(split_name)
    y = np.asarray(dev_y, dtype=int)
    s = np.asarray(dev_sims, dtype=float)
    n_neg = int(np.sum(y == 0))
    best_t = 0.85
    best_obj = -1.0

    for thr in np.linspace(0.30, 0.99, 139):
        pred = (s >= thr).astype(int)
        fp = int(np.sum((pred == 1) & (y == 0)))
        tp = int(np.sum((pred == 1) & (y == 1)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        fpr = (fp / n_neg) if n_neg else 0.0
        if fp_budget is not None:
            if fpr <= fp_budget:
                n_pos = max(1, tp + fn)
                obj = tp / n_pos
                if obj > best_obj:
                    best_obj = obj
                    best_t = float(thr)
        else:
            denom = 2 * tp + fp + fn
            f1 = (2 * tp) / denom if denom > 0 else 0.0
            if f1 > best_obj:
                best_obj = f1
                best_t = float(thr)
    return best_t


def tune_three_band_thresholds(
    dev_y: Sequence[int],
    dev_sims: Sequence[float],
    dev_verifier_scores: Sequence[float],
    *,
    split_name: str = "dev",
    fp_budget: float = 0.05,
) -> dict[str, float]:
    """Select `(t_low, t_high, verifier_threshold)` strictly on DEV.

    Strategy:
      - `t_low`: 5th percentile of positive cosine similarities (clamped to [0.35, 0.85])
        so nearly all true paraphrases enter the borderline band.
      - `t_high`: highest threshold where false positives above `t_high` stay <= 1%
        (fallback 0.99 so high-cosine hard negatives are still checked!).
      - `verifier_threshold`: maximizes true-hit retention on DEV subject to
        overall FPR <= `fp_budget` (falls back to F1-optimal if infeasible).
    """
    _guard_split_name(split_name)
    y = np.asarray(dev_y, dtype=int)
    sims = np.asarray(dev_sims, dtype=float)
    vscores = np.asarray(dev_verifier_scores, dtype=float)

    pos_sims = sims[y == 1]
    t_low = float(np.clip(np.quantile(pos_sims, 0.05), 0.35, 0.85)) if pos_sims.size else 0.65

    neg_sims = sims[y == 0]
    t_high = 0.99
    if neg_sims.size:
        for cand in np.linspace(0.80, 0.995, 40):
            if float(np.mean(neg_sims >= cand)) <= 0.01:
                t_high = float(cand)
                break
    t_high = max(t_low + 0.02, t_high)

    n_neg = max(1, int(np.sum(y == 0)))
    n_pos = max(1, int(np.sum(y == 1)))
    best_v = 0.5
    best_tpr = -1.0
    best_f1_v = 0.5
    best_f1 = -1.0

    for vt in np.linspace(0.05, 0.95, 91):
        accept = np.where(
            sims < t_low,
            0,
            np.where(sims >= t_high, 1, (vscores >= vt).astype(int)),
        )
        fp = int(np.sum((accept == 1) & (y == 0)))
        tp = int(np.sum((accept == 1) & (y == 1)))
        fn = int(np.sum((accept == 0) & (y == 1)))
        fpr = fp / n_neg
        tpr = tp / n_pos
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_f1_v = float(vt)
        if fpr <= fp_budget and tpr > best_tpr:
            best_tpr = tpr
            best_v = float(vt)

    chosen_v = best_v if best_tpr >= 0 else best_f1_v
    return {
        "t_low": round(t_low, 4),
        "t_high": round(t_high, 4),
        "verifier_threshold": round(chosen_v, 4),
    }
