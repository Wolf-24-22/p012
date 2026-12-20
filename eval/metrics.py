"""Comprehensive semantic-cache evaluation metrics, frontiers, and 95% CIs."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import average_precision_score

from eval.stats import wilson_ci

DEFAULT_MIN_FAMILY_N = 50
DEFAULT_ERROR_BUDGETS: tuple[float, ...] = (0.01, 0.02, 0.05)


def compute_binary_cache_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    scores: Sequence[float] | None = None,
    *,
    families: Sequence[str] | None = None,
    min_family_n: int = DEFAULT_MIN_FAMILY_N,
    latencies_ms: Sequence[float] | None = None,
    verifier_calls: Sequence[int | bool] | None = None,
    device: str = "cpu",
    llm_cost_total_usd: float = 0.0,
    baseline_llm_cost_usd: float = 0.0,
    judge_cost_usd: float = 0.0,
) -> dict[str, Any]:
    """Compute core semantic-cache metrics with Wilson 95% confidence intervals.

    Refuses to report per-family rates when a family has `n < min_family_n`
    (default 50), recording `suppressed=True` and `None` for rates instead.
    """
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    n = int(y.size)
    if n == 0:
        return {"n": 0}

    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))

    n_pos = tp + fn
    n_neg = fp + tn
    n_pred_pos = tp + fp

    fpr, fpr_lo, fpr_hi = wilson_ci(fp, n_neg)
    tpr, tpr_lo, tpr_hi = wilson_ci(tp, n_pos)
    hit_rate, hr_lo, hr_hi = wilson_ci(n_pred_pos, n)
    prec, prec_lo, prec_hi = wilson_ci(tp, n_pred_pos)
    acc, acc_lo, acc_hi = wilson_ci(tp + tn, n)
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    auprc = None
    if scores is not None and len(np.unique(y)) > 1:
        auprc = float(average_precision_score(y, np.asarray(scores, dtype=float)))

    per_family: dict[str, dict[str, Any]] = {}
    if families is not None:
        by_fam: dict[str, list[int]] = defaultdict(list)
        for i, fam in enumerate(families):
            by_fam[str(fam)].append(i)
        for fam, idxs in sorted(by_fam.items()):
            fy = y[idxs]
            fp_arr = pred[idxs]
            f_n = len(idxs)
            f_pos = int(np.sum(fy == 1))
            f_neg = int(np.sum(fy == 0))
            if f_n < min_family_n:
                per_family[fam] = {
                    "n": f_n,
                    "n_pos": f_pos,
                    "n_neg": f_neg,
                    "fpr": None,
                    "fpr_ci": None,
                    "true_hit_retention": None,
                    "tpr_ci": None,
                    "accept_rate": None,
                    "suppressed": True,
                    "suppressed_reason": f"n={f_n} < {min_family_n}",
                }
                continue

            f_fp = int(np.sum((fp_arr == 1) & (fy == 0)))
            f_tp = int(np.sum((fp_arr == 1) & (fy == 1)))
            f_fpr, f_fpr_lo, f_fpr_hi = wilson_ci(f_fp, f_neg) if f_neg else (0.0, 0.0, 0.0)
            f_tpr, f_tpr_lo, f_tpr_hi = wilson_ci(f_tp, f_pos) if f_pos else (0.0, 0.0, 0.0)
            per_family[fam] = {
                "n": f_n,
                "n_pos": f_pos,
                "n_neg": f_neg,
                "fpr": f_fpr,
                "fpr_ci": [f_fpr_lo, f_fpr_hi],
                "true_hit_retention": f_tpr,
                "tpr_ci": [f_tpr_lo, f_tpr_hi],
                "accept_rate": float(np.mean(fp_arr == 1)),
                "suppressed": False,
                "suppressed_reason": None,
            }

    lat_med = lat_p95 = throughput = None
    if latencies_ms is not None and len(latencies_ms) > 0:
        lats = np.asarray(latencies_ms, dtype=float)
        lat_med = float(np.median(lats))
        lat_p95 = float(np.percentile(lats, 95))
        total_s = max(1e-9, float(np.sum(lats)) / 1000.0)
        throughput = float(n / total_s)

    v_rate = (
        float(np.mean(np.asarray(verifier_calls, dtype=float)))
        if verifier_calls is not None
        else 0.0
    )
    total_all_cost = llm_cost_total_usd + judge_cost_usd
    cost_saved = baseline_llm_cost_usd - total_all_cost
    cost_saved_pct = (cost_saved / baseline_llm_cost_usd) if baseline_llm_cost_usd > 0 else 0.0

    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "false_positive_hit_rate": fpr,
        "fpr_ci": [fpr_lo, fpr_hi],
        "true_hit_retention": tpr,
        "tpr_ci": [tpr_lo, tpr_hi],
        "overall_hit_rate": hit_rate,
        "hit_rate_ci": [hr_lo, hr_hi],
        "precision": prec,
        "precision_ci": [prec_lo, prec_hi],
        "recall": tpr,
        "f1": float(f1),
        "accuracy": acc,
        "accuracy_ci": [acc_lo, acc_hi],
        "auprc": auprc,
        "min_family_n": min_family_n,
        "per_family": per_family,
        "device": device,
        "median_latency_ms": lat_med,
        "p95_latency_ms": lat_p95,
        "throughput_rps": throughput,
        "verifier_calls_per_req": v_rate,
        "llm_calls": int(n - n_pred_pos),
        "llm_cost_usd": float(llm_cost_total_usd),
        "judge_cost_usd": float(judge_cost_usd),
        "total_cost_usd": float(total_all_cost),
        "cost_saved_usd": float(cost_saved),
        "cost_saved_pct": float(cost_saved_pct),
    }


def _score_sweep(y: np.ndarray, s: np.ndarray, *, n_points: int = 201) -> list[dict[str, float]]:
    if y.size == 0:
        return []
    n_neg = max(1, int(np.sum(y == 0)))
    n_pos = max(1, int(np.sum(y == 1)))
    n = max(1, int(y.size))
    s_min, s_max = float(np.min(s)), float(np.max(s)) + 1e-6
    grid = np.linspace(s_min, s_max, n_points)
    qs = np.quantile(s, np.linspace(0.0, 1.0, min(n_points, max(11, y.size))))
    cands = np.unique(np.concatenate([grid, qs]))

    curve: list[dict[str, float]] = []
    for thr in cands:
        pred = (s >= thr).astype(int)
        fp = int(np.sum((pred == 1) & (y == 0)))
        tp = int(np.sum((pred == 1) & (y == 1)))
        hits = int(np.sum(pred == 1))
        curve.append(
            {
                "threshold": float(thr),
                "fpr": fp / n_neg,
                "error_rate": (fp / hits) if hits > 0 else 0.0,
                "overall_error_rate": fp / n,
                "true_hit_retention": tp / n_pos,
                "overall_hit_rate": hits / n,
            }
        )
    return curve


def compute_fp_vs_hit_curve(
    y_true: Sequence[int],
    scores: Sequence[float],
    *,
    n_points: int = 41,
) -> list[dict[str, float]]:
    """Sweep decision threshold to produce the full FPR-vs-hit-rate curve."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    n_neg = int(np.sum(y == 0))
    n_pos = int(np.sum(y == 1))
    n = max(1, int(y.size))

    curve: list[dict[str, float]] = []
    for thr in np.linspace(0.0, 1.0, n_points):
        pred = (s >= thr).astype(int)
        fp = int(np.sum((pred == 1) & (y == 0)))
        tp = int(np.sum((pred == 1) & (y == 1)))
        hits = int(np.sum(pred == 1))
        curve.append(
            {
                "threshold": float(thr),
                "fpr": (fp / n_neg) if n_neg else 0.0,
                "error_rate": (fp / hits) if hits > 0 else 0.0,
                "true_hit_retention": (tp / n_pos) if n_pos else 0.0,
                "overall_hit_rate": hits / n,
            }
        )
    return curve


def _pick_at_budget(curve: list[dict[str, float]], fp_budget: float) -> dict[str, Any]:
    """Uniform feasible/infeasible selection rule matching `eval.tune`."""
    if not curve:
        return {
            "fp_budget": fp_budget,
            "budget_infeasible": True,
            "threshold": 1.0,
            "fpr": 0.0,
            "error_rate": 0.0,
            "overall_hit_rate": 0.0,
            "true_hit_retention": 0.0,
        }
    feasible = [pt for pt in curve if pt["fpr"] <= fp_budget]
    if feasible:
        best = max(
            feasible,
            key=lambda pt: (pt["true_hit_retention"], pt["overall_hit_rate"], -pt["fpr"], pt["threshold"]),
        )
        return {"fp_budget": float(fp_budget), "budget_infeasible": False, **best}
    strictest = min(curve, key=lambda pt: (pt["fpr"], -pt["true_hit_retention"], -pt["threshold"]))
    return {"fp_budget": float(fp_budget), "budget_infeasible": True, **strictest}


def hit_rate_at_fp_budget(
    y_true: Sequence[int],
    scores: Sequence[float],
    *,
    fp_budget: float = 0.01,
) -> dict[str, Any]:
    """Find highest hit rate at FPR <= fp_budget (or strictest with budget_infeasible=True)."""
    curve = _score_sweep(np.asarray(y_true, dtype=int), np.asarray(scores, dtype=float), n_points=201)
    return _pick_at_budget(curve, fp_budget)


def compute_matched_error_frontier(
    y_true: Sequence[int],
    scores: Sequence[float],
    *,
    budgets: Sequence[float] = DEFAULT_ERROR_BUDGETS,
    n_points: int = 201,
) -> dict[str, Any]:
    """Compute matched-error-rate frontier and hit rate at 1%, 2%, and 5% FPR budgets."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    curve = _score_sweep(y, s, n_points=n_points)
    at_budgets: dict[str, dict[str, Any]] = {}
    for b in budgets:
        key = f"at_{int(round(b * 100))}pct"
        at_budgets[key] = _pick_at_budget(curve, float(b))
    # Compact curve saved in JSON (max ~41 evenly spaced points).
    step = max(1, len(curve) // 41)
    compact = curve[::step] if curve else []
    if curve and compact[-1] != curve[-1]:
        compact.append(curve[-1])
    return {"at_budgets": at_budgets, "curve": compact}


def compute_frontier_gap_bootstrap(
    y_true: Sequence[int],
    system_scores: Sequence[float],
    static_scores: Sequence[float],
    *,
    budgets: Sequence[float] = DEFAULT_ERROR_BUDGETS,
    n_resamples: int = 300,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI for hit-rate & TPR gap vs. the static-threshold frontier."""
    y = np.asarray(y_true, dtype=int)
    sys_s = np.asarray(system_scores, dtype=float)
    sta_s = np.asarray(static_scores, dtype=float)
    n = int(y.size)
    if n == 0:
        return {}

    point_sys = compute_matched_error_frontier(y, sys_s, budgets=budgets, n_points=101)["at_budgets"]
    point_sta = compute_matched_error_frontier(y, sta_s, budgets=budgets, n_points=101)["at_budgets"]

    rng = np.random.default_rng(seed)
    alpha = (1.0 - confidence) / 2.0
    hr_samples: dict[str, list[float]] = {f"at_{int(round(b * 100))}pct": [] for b in budgets}
    tpr_samples: dict[str, list[float]] = {f"at_{int(round(b * 100))}pct": [] for b in budgets}

    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        f_sys = compute_matched_error_frontier(yb, sys_s[idx], budgets=budgets, n_points=51)["at_budgets"]
        f_sta = compute_matched_error_frontier(yb, sta_s[idx], budgets=budgets, n_points=51)["at_budgets"]
        for b in budgets:
            key = f"at_{int(round(b * 100))}pct"
            hr_samples[key].append(f_sys[key]["overall_hit_rate"] - f_sta[key]["overall_hit_rate"])
            tpr_samples[key].append(f_sys[key]["true_hit_retention"] - f_sta[key]["true_hit_retention"])

    out: dict[str, Any] = {}
    for b in budgets:
        key = f"at_{int(round(b * 100))}pct"
        hr_gap = point_sys[key]["overall_hit_rate"] - point_sta[key]["overall_hit_rate"]
        tpr_gap = point_sys[key]["true_hit_retention"] - point_sta[key]["true_hit_retention"]
        hs = hr_samples[key]
        ts = tpr_samples[key]
        out[key] = {
            "fp_budget": float(b),
            "system_hit_rate": point_sys[key]["overall_hit_rate"],
            "static_hit_rate": point_sta[key]["overall_hit_rate"],
            "hit_rate_gap": float(hr_gap),
            "hit_rate_gap_ci": [
                float(np.quantile(hs, alpha)) if hs else float(hr_gap),
                float(np.quantile(hs, 1.0 - alpha)) if hs else float(hr_gap),
            ],
            "tpr_gap": float(tpr_gap),
            "tpr_gap_ci": [
                float(np.quantile(ts, alpha)) if ts else float(tpr_gap),
                float(np.quantile(ts, 1.0 - alpha)) if ts else float(tpr_gap),
            ],
            "system_budget_infeasible": bool(point_sys[key]["budget_infeasible"]),
            "static_budget_infeasible": bool(point_sta[key]["budget_infeasible"]),
            "ci_type": "paired_bootstrap_95",
            "n_resamples": len(hs),
        }
    return out


def compute_generalization_gap(
    in_dist_metrics: dict[str, Any],
    lofo_metrics_by_family: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Quantify D1 generalization gap: LOFO average vs. in-distribution split."""
    if not lofo_metrics_by_family:
        return {"error": "no LOFO folds provided"}
    lofo_fprs = [m["false_positive_hit_rate"] for m in lofo_metrics_by_family.values()]
    lofo_tprs = [m["true_hit_retention"] for m in lofo_metrics_by_family.values()]
    lofo_f1s = [m["f1"] for m in lofo_metrics_by_family.values()]
    return {
        "in_dist_fpr": in_dist_metrics.get("false_positive_hit_rate"),
        "lofo_mean_fpr": float(np.mean(lofo_fprs)),
        "fpr_gap_lofo_minus_ind": float(
            np.mean(lofo_fprs) - in_dist_metrics.get("false_positive_hit_rate", 0.0)
        ),
        "in_dist_tpr": in_dist_metrics.get("true_hit_retention"),
        "lofo_mean_tpr": float(np.mean(lofo_tprs)),
        "tpr_gap_ind_minus_lofo": float(
            in_dist_metrics.get("true_hit_retention", 0.0) - np.mean(lofo_tprs)
        ),
        "in_dist_f1": in_dist_metrics.get("f1"),
        "lofo_mean_f1": float(np.mean(lofo_f1s)),
        "n_folds": len(lofo_metrics_by_family),
    }
