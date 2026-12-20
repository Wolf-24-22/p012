"""DEV-only threshold tuning for similarity-only and 3-band verified policies.

Enforces two strict hygiene invariants (docs/PROTOCOL.md):
  1. NEVER tune thresholds on `test` or `handwritten` splits.
  2. NO hard-coded default threshold fallbacks anywhere. If `fp_budget` is
     infeasible on DEV, choose the strictest achievable threshold (lowest
     achievable FPR, then highest TPR) and set `budget_infeasible=True`.
     Apply this exact same rule uniformly to every system.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _guard_split_name(split_name: str) -> None:
    low = split_name.strip().lower()
    if low in {"test", "handwritten", "heldout", "held_out"} or "test" in low:
        raise ValueError(
            f"Refusing to tune thresholds on split '{split_name}'. "
            "Thresholds must be tuned strictly on DEV only!"
        )


def _candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    """Build deterministic candidate thresholds covering exact score values and [0, 1] grid."""
    if scores.size == 0:
        return np.array([0.0, 1.0], dtype=np.float64)
    grid = np.linspace(float(np.min(scores)), float(np.max(scores)) + 1e-6, 201)
    # Also include exact quantiles so tightly clustered scores are separated cleanly.
    qs = np.quantile(scores, np.linspace(0.0, 1.0, min(201, max(11, scores.size))))
    return np.unique(np.concatenate([grid, qs]))


def _select_operating_point(
    candidates: np.ndarray,
    stats: list[tuple[float, float, float, float, float]],
    fp_budget: float | None,
) -> dict[str, Any]:
    """Select threshold uniformly across all systems.

    `stats` holds `(thr, fpr, tpr, hit_rate, f1)` for each candidate.
    - If `fp_budget` is provided and feasible: max `(tpr, hit_rate, -fpr, thr)`.
    - If `fp_budget` is provided and infeasible: min `(fpr, -tpr, -thr)` (strictest)
      with `budget_infeasible=True`.
    - If `fp_budget` is None: max `(f1, tpr, -fpr, thr)`.
    """
    if not stats:
        raise ValueError("Cannot select threshold from empty DEV stats.")

    if fp_budget is not None:
        feasible = [row for row in stats if row[1] <= fp_budget]
        if feasible:
            thr, fpr, tpr, hr, f1 = max(feasible, key=lambda r: (r[2], r[3], -r[1], r[0]))
            return {
                "threshold": float(thr),
                "budget_infeasible": False,
                "dev_fpr": float(fpr),
                "dev_tpr": float(tpr),
                "dev_hit_rate": float(hr),
                "dev_f1": float(f1),
                "fp_budget": float(fp_budget),
            }
        # Strictest achievable threshold: lowest FPR, then highest TPR, then highest threshold.
        thr, fpr, tpr, hr, f1 = min(stats, key=lambda r: (r[1], -r[2], -r[0]))
        return {
            "threshold": float(thr),
            "budget_infeasible": True,
            "dev_fpr": float(fpr),
            "dev_tpr": float(tpr),
            "dev_hit_rate": float(hr),
            "dev_f1": float(f1),
            "fp_budget": float(fp_budget),
        }

    thr, fpr, tpr, hr, f1 = max(stats, key=lambda r: (r[4], r[2], -r[1], r[0]))
    return {
        "threshold": float(thr),
        "budget_infeasible": False,
        "dev_fpr": float(fpr),
        "dev_tpr": float(tpr),
        "dev_hit_rate": float(hr),
        "dev_f1": float(f1),
        "fp_budget": None,
    }


def tune_similarity_threshold(
    dev_y: Sequence[int],
    dev_sims: Sequence[float],
    *,
    split_name: str = "dev",
    fp_budget: float | None = 0.05,
) -> dict[str, Any]:
    """Tune a single similarity cutoff strictly on DEV with uniform infeasible-budget rule."""
    _guard_split_name(split_name)
    y = np.asarray(dev_y, dtype=int)
    s = np.asarray(dev_sims, dtype=float)
    n = max(1, int(y.size))
    n_neg = max(1, int(np.sum(y == 0)))
    n_pos = max(1, int(np.sum(y == 1)))

    cands = _candidate_thresholds(s)
    stats: list[tuple[float, float, float, float, float]] = []
    for thr in cands:
        pred = (s >= thr).astype(int)
        fp = int(np.sum((pred == 1) & (y == 0)))
        tp = int(np.sum((pred == 1) & (y == 1)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        fpr = fp / n_neg
        tpr = tp / n_pos
        hr = float(np.sum(pred == 1)) / n
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        stats.append((float(thr), fpr, tpr, hr, f1))

    return _select_operating_point(cands, stats, fp_budget)


def tune_three_band_thresholds(
    dev_y: Sequence[int],
    dev_sims: Sequence[float],
    dev_verifier_scores: Sequence[float],
    *,
    split_name: str = "dev",
    fp_budget: float = 0.05,
    mode: str = "borderline",
) -> dict[str, Any]:
    """Select `(t_low, t_high, verifier_threshold)` strictly on DEV.

    Uses NO hard-coded threshold defaults:
      - `t_low`: 5th percentile of DEV positive similarities (or min DEV similarity
        if no positives exist).
      - `t_high`: in `"verify_all"` mode, `max(dev_sims) + 1e-6` so every candidate
        above `t_low` is verified. In `"borderline"` mode, lowest candidate in
        `[t_low, max(dev_sims) + 1e-6]` where DEV negative rate `>= cand` is
        `<= min(0.01, fp_budget / 2.0)`.
      - `verifier_threshold`: swept over exact DEV score quantiles and grid using
        the EXACT same feasible / infeasible-budget selection rule as
        `tune_similarity_threshold()`.
    """
    _guard_split_name(split_name)
    y = np.asarray(dev_y, dtype=int)
    sims = np.asarray(dev_sims, dtype=float)
    vscores = np.asarray(dev_verifier_scores, dtype=float)
    if y.size == 0:
        raise ValueError("Cannot tune three-band thresholds on empty DEV split.")

    pos_sims = sims[y == 1]
    t_low = float(np.quantile(pos_sims, 0.05)) if pos_sims.size else float(np.min(sims))
    sim_max_plus = float(np.max(sims)) + 1e-6

    if mode == "verify_all":
        t_high = sim_max_plus
    else:
        neg_sims = sims[y == 0]
        high_cap = min(0.01, fp_budget / 2.0) if fp_budget is not None else 0.01
        t_high = sim_max_plus
        if neg_sims.size:
            for cand in np.linspace(t_low, sim_max_plus, 101):
                if float(np.mean(neg_sims >= cand)) <= high_cap:
                    t_high = float(cand)
                    break

    n = max(1, int(y.size))
    n_neg = max(1, int(np.sum(y == 0)))
    n_pos = max(1, int(np.sum(y == 1)))

    cands = _candidate_thresholds(vscores)
    stats: list[tuple[float, float, float, float, float]] = []
    for vt in cands:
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
        hr = float(np.sum(accept == 1)) / n
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        stats.append((float(vt), fpr, tpr, hr, f1))

    sel = _select_operating_point(cands, stats, fp_budget)
    return {
        "t_low": round(t_low, 6),
        "t_high": round(t_high, 6),
        "verifier_threshold": round(sel["threshold"], 6),
        "budget_infeasible": bool(sel["budget_infeasible"]),
        "dev_fpr": sel["dev_fpr"],
        "dev_tpr": sel["dev_tpr"],
        "dev_hit_rate": sel["dev_hit_rate"],
        "dev_f1": sel["dev_f1"],
        "fp_budget": sel["fp_budget"],
    }
