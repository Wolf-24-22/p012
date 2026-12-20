"""Resumable 3-seed pairwise evaluation runner across ALL 10 named semantic-cache systems.

Named systems (ALL_SYSTEMS):
  1.  no_cache
  2.  sim_ots                 (GPTCache-style off-the-shelf embedding)
  3.  sim_ft                  (LangCache-style contrastive fine-tuned embedding)
  4.  rule_verified           (rule-based guard + similarity cache)
  5.  nli_verified            (NLI bidirectional entailment + similarity cache)
  6.  llm_judge_verified      (blocking LLM judge via Groq + similarity cache)
  7.  cross_encoder_ots       (ms-marco-MiniLM cross-encoder off-the-shelf)
  8.  cross_encoder_ft        (ms-marco-MiniLM cross-encoder fine-tuned on train)
  9.  bi_encoder_borderline   (MY two-stage verifier, borderline band only)
  10. bi_encoder_verify_all   (MY two-stage verifier, verify every candidate >= t_low)

Pre-experiment guarantees (docs/PROTOCOL.md):
  - Supports scaled datasets (`--scaled`: >=10k train / >=2k dev / >=2k test from QQP+PAWS+perturbations)
    and explicit benchmark flags (`--qqp-path`, `--paws-path`, `--stsb-path`, `--use-hf`).
  - Uniform DEV threshold tuning with NO hard-coded defaults: infeasible FP budgets choose
    the strictest achievable threshold (lowest FPR, then highest TPR) and set `budget_infeasible=True`.
  - Primary metric: matched-error-rate frontier (`@1%`, `@2%`, `@5%` FPR) + paired bootstrap
    95% CIs for the gap vs. the static-threshold frontier (`sim_ots`).
  - Refuses to report per-family rates when `n < min_family_n` (default 50).
  - Runs 3 seeds `(42, 1337, 2026)` reporting BOTH `across_seeds_t_interval` AND `pooled_pairs_wilson_95`.
  - Fails loudly (`UncommittedGitError`) on non-`--dry-run` runs when `git_hash == "uncommitted"`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from data import PromptPair
from data.handwritten import DEFAULT_HANDWRITTEN_PATH, load_handwritten_pairs
from data.paws_loader import load_paws, load_paws_from_hf
from data.perturb import generate_perturbation_pairs
from data.qqp_loader import load_qqp, load_qqp_from_hf
from data.splits import (
    DatasetSplit,
    assert_no_leakage,
    build_scaled_dataset,
    make_all_lofo_splits,
    make_in_distribution_splits,
    split_counts_report,
)
from data.stsb_loader import load_stsb, load_stsb_from_hf
from embed.encode import EmbeddingEncoder, HashTfidfEncoder, get_device
from eval.energy import EnergyTracker
from eval.metrics import (
    DEFAULT_MIN_FAMILY_N,
    compute_binary_cache_metrics,
    compute_fp_vs_hit_curve,
    compute_frontier_gap_bootstrap,
    compute_generalization_gap,
    compute_matched_error_frontier,
    hit_rate_at_fp_budget,
)
from eval.stats import mcnemar_test, seed_mean_ci, wilson_ci
from eval.tune import tune_similarity_threshold, tune_three_band_thresholds
from models.client import GroqClient
from models.config import (
    compute_fingerprint,
    get_protocol_hash,
    load_config,
    snapshot_config,
)
from verifier.llm_judge import LLMJudgeVerifier
from verifier.rule_baseline import RuleBaselineVerifier
from verifier.train import train_single_seed

ALL_SYSTEMS: tuple[str, ...] = (
    "no_cache",
    "sim_ots",
    "sim_ft",
    "rule_verified",
    "nli_verified",
    "llm_judge_verified",
    "cross_encoder_ots",
    "cross_encoder_ft",
    "bi_encoder_borderline",
    "bi_encoder_verify_all",
)

DEFAULT_SEEDS: tuple[int, ...] = (42, 1337, 2026)
DEFAULT_LLM_COST_PER_CALL = 0.00025


def _load_all_datasets(
    *,
    seed: int,
    scaled: bool = False,
    qqp_path: str | Path | None = None,
    paws_path: str | Path | None = None,
    stsb_path: str | Path | None = None,
    use_hf: bool = False,
    hf_max_rows: int = 1000,
    include_perturb: bool = True,
    encoder: Any | None = None,
) -> tuple[list[PromptPair], list[str], dict[str, Any] | None, DatasetSplit | None]:
    """Combine controlled perturbation pairs with optional public benchmark datasets.

    For `scaled=True` the FROZEN split returned by `build_scaled_dataset` is passed
    back as the 4th value and must be used as-is. Re-splitting the scaled pairs
    would silently move frozen TEST pairs into train/dev and break the protocol.
    """
    if scaled:
        pairs, frozen_split, counts, _ = build_scaled_dataset(
            qqp_path=str(qqp_path) if qqp_path else None,
            paws_path=str(paws_path) if paws_path else None,
            use_hf=use_hf or not (qqp_path and paws_path),
            encoder=encoder,
            mine_qqp_hard_neg=encoder is not None,
            seed=seed,
        )
        return (
            pairs,
            ["scaled(qqp_hard_neg+paws+perturb)"],
            counts.get("easy_negatives"),
            frozen_split,
        )

    pairs = []
    sources: list[str] = []

    if include_perturb:
        pairs.extend(generate_perturbation_pairs(seed=seed))
        sources.append("perturb")

    if qqp_path:
        pairs.extend(load_qqp(qqp_path))
        sources.append(f"qqp:{qqp_path}")
    elif use_hf:
        pairs.extend(load_qqp_from_hf(split="train", max_rows=hf_max_rows))
        sources.append(f"qqp:hf(max_rows={hf_max_rows})")

    if paws_path:
        pairs.extend(load_paws(paws_path))
        sources.append(f"paws:{paws_path}")
    elif use_hf:
        pairs.extend(load_paws_from_hf(split="train", max_rows=hf_max_rows))
        sources.append(f"paws:hf(max_rows={hf_max_rows})")

    if stsb_path:
        pairs.extend(load_stsb(stsb_path))
        sources.append(f"stsb:{stsb_path}")
    elif use_hf:
        pairs.extend(load_stsb_from_hf(split="validation", max_rows=hf_max_rows))
        sources.append(f"stsb:hf(max_rows={hf_max_rows})")

    if not pairs:
        raise ValueError("No datasets selected. Enable perturb or pass benchmark paths/--use-hf.")
    return pairs, sources, None, None


def _eval_decision_system(
    name: str,
    test_pairs: list[PromptPair],
    sims: np.ndarray,
    *,
    t_low: float,
    t_high: float,
    budget_infeasible: bool = False,
    v_scores: np.ndarray | None = None,
    v_thr: float = 0.0,
    mode: str = "borderline",
    v_latencies_ms: np.ndarray | None = None,
    device: str = "cpu",
    min_family_n: int = DEFAULT_MIN_FAMILY_N,
    llm_cost_per_call: float = DEFAULT_LLM_COST_PER_CALL,
    judge_cost_usd: float = 0.0,
) -> dict[str, Any]:
    y = np.array([p.label for p in test_pairs], dtype=int)
    fams = [p.family for p in test_pairs]
    sources = [p.source for p in test_pairs]
    n = len(test_pairs)
    baseline_cost = n * llm_cost_per_call

    preds = np.zeros(n, dtype=int)
    v_called = np.zeros(n, dtype=int)
    lats_ms = np.zeros(n, dtype=float)
    cont_scores = np.zeros(n, dtype=float)

    for i in range(n):
        sim = float(sims[i])
        if mode == "no_cache":
            preds[i] = 0
            cont_scores[i] = 0.0
        elif mode == "no_verifier" or v_scores is None:
            preds[i] = 1 if sim >= t_low else 0
            cont_scores[i] = sim
        elif mode == "verify_all":
            if sim < t_low:
                preds[i] = 0
                cont_scores[i] = sim * 0.05
            else:
                v_called[i] = 1
                vs = float(v_scores[i])
                preds[i] = 1 if vs >= v_thr else 0
                cont_scores[i] = vs
                if v_latencies_ms is not None:
                    lats_ms[i] = float(v_latencies_ms[i])
        else:  # borderline
            if sim < t_low:
                preds[i] = 0
                cont_scores[i] = sim * 0.05
            elif sim >= t_high:
                preds[i] = 1
                cont_scores[i] = 1.0
            else:
                v_called[i] = 1
                vs = float(v_scores[i])
                preds[i] = 1 if vs >= v_thr else 0
                cont_scores[i] = vs
                if v_latencies_ms is not None:
                    lats_ms[i] = float(v_latencies_ms[i])

    stage1_ms = 0.08
    lats_ms = lats_ms + stage1_ms
    llm_cost = float(np.sum(preds == 0)) * llm_cost_per_call

    metrics = compute_binary_cache_metrics(
        y,
        preds,
        cont_scores,
        families=fams,
        min_family_n=min_family_n,
        latencies_ms=lats_ms,
        verifier_calls=v_called,
        device=device,
        llm_cost_total_usd=llm_cost,
        baseline_llm_cost_usd=baseline_cost,
        judge_cost_usd=judge_cost_usd,
    )

    by_source: dict[str, dict[str, Any]] = {}
    for src in sorted(set(sources)):
        idx = [i for i, s in enumerate(sources) if s == src]
        by_source[src] = compute_binary_cache_metrics(
            y[idx],
            preds[idx],
            cont_scores[idx],
            min_family_n=min_family_n,
            device=device,
        )

    frontier = compute_matched_error_frontier(y, cont_scores)
    metrics["name"] = name
    metrics["mode"] = mode
    metrics["by_source"] = by_source
    metrics["budget_infeasible"] = bool(budget_infeasible)
    metrics["thresholds"] = {
        "t_low": float(t_low),
        "t_high": float(t_high),
        "verifier_threshold": float(v_thr),
        "budget_infeasible": bool(budget_infeasible),
    }
    metrics["curve"] = compute_fp_vs_hit_curve(y, cont_scores)
    metrics["matched_error_frontier"] = frontier
    metrics["hit_rate_at_1pct_fp"] = frontier["at_budgets"]["at_1pct"]
    metrics["hit_rate_at_2pct_fp"] = frontier["at_budgets"]["at_2pct"]
    metrics["hit_rate_at_5pct_fp"] = frontier["at_budgets"]["at_5pct"]
    metrics["_correct_vec"] = (preds == y).astype(int).tolist()
    metrics["_cont_scores"] = cont_scores.tolist()

    failures: list[dict[str, Any]] = []
    for i, p in enumerate(test_pairs):
        if preds[i] != y[i]:
            failures.append(
                {
                    "pair_id": p.pair_id,
                    "source": p.source,
                    "family": p.family,
                    "gold_label": int(y[i]),
                    "predicted": int(preds[i]),
                    "similarity": float(sims[i]),
                    "verifier_score": float(v_scores[i]) if v_scores is not None else None,
                    "prompt_a": p.prompt_a,
                    "prompt_b": p.prompt_b,
                    "error_type": "false_positive_hit" if preds[i] == 1 else "false_miss",
                }
            )
    metrics["failures"] = failures
    return metrics


def _cosines(encoder: Any, pairs: list[PromptPair]) -> np.ndarray:
    texts = [t for p in pairs for t in (p.prompt_a, p.prompt_b)]
    vecs = encoder.encode(texts)
    return np.sum(vecs[0::2] * vecs[1::2], axis=1).astype(np.float32)


def _offline_ft_cosines(
    encoder: Any,
    train_pairs: list[PromptPair],
    eval_pairs: list[PromptPair],
    *,
    seed: int = 42,
) -> np.ndarray:
    """Tiny offline linear projection trained ONLY on train pairs for `--offline-smoke`."""
    tr_vecs = encoder.encode([t for p in train_pairs for t in (p.prompt_a, p.prompt_b)])
    u_tr, v_tr = tr_vecs[0::2], tr_vecs[1::2]
    diff = np.abs(u_tr - v_tr)
    y_tr = np.array([float(p.label) for p in train_pairs], dtype=np.float32)
    reg = np.eye(diff.shape[1], dtype=np.float32)
    w = np.linalg.solve(diff.T @ diff + reg, diff.T @ (1.0 - y_tr))
    scale = np.clip(1.0 + np.abs(w), 1.0, 5.0)
    scale = scale / np.mean(scale)
    rng_jitter = np.random.default_rng(seed).normal(0.0, 1e-4, size=scale.shape).astype(np.float32)
    weights = np.clip(scale + rng_jitter, 0.5, 5.0)

    ev_vecs = encoder.encode([t for p in eval_pairs for t in (p.prompt_a, p.prompt_b)])
    u_ev = ev_vecs[0::2] * weights
    v_ev = ev_vecs[1::2] * weights
    u_ev /= np.maximum(1e-12, np.linalg.norm(u_ev, axis=1, keepdims=True))
    v_ev /= np.maximum(1e-12, np.linalg.norm(v_ev, axis=1, keepdims=True))
    return np.sum(u_ev * v_ev, axis=1).astype(np.float32)


def _aggregate_across_seeds(per_seed_systems: dict[int, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Aggregate metrics across seeds AND pool counts over pairs (clearly labeled)."""
    seeds = sorted(per_seed_systems.keys())
    all_names: list[str] = []
    for s in seeds:
        for name in per_seed_systems[s]:
            if name not in all_names:
                all_names.append(name)

    aggregated: dict[str, Any] = {}
    metric_keys = (
        "false_positive_hit_rate",
        "true_hit_retention",
        "overall_hit_rate",
        "precision",
        "recall",
        "f1",
        "accuracy",
        "verifier_calls_per_req",
        "cost_saved_pct",
    )

    for name in all_names:
        entries = [per_seed_systems[s][name] for s in seeds if name in per_seed_systems[s]]
        across = {k: seed_mean_ci([float(e[k]) for e in entries]) for k in metric_keys}
        auprcs = [float(e["auprc"]) for e in entries if e.get("auprc") is not None]
        if auprcs:
            across["auprc"] = seed_mean_ci(auprcs)

        tp = sum(int(e["tp"]) for e in entries)
        fp = sum(int(e["fp"]) for e in entries)
        fn = sum(int(e["fn"]) for e in entries)
        tn = sum(int(e["tn"]) for e in entries)
        n_total = tp + fp + fn + tn
        n_pos = tp + fn
        n_neg = fp + tn
        n_pred_pos = tp + fp

        fpr_p, fpr_lo, fpr_hi = wilson_ci(fp, n_neg)
        tpr_p, tpr_lo, tpr_hi = wilson_ci(tp, n_pos)
        hr_p, hr_lo, hr_hi = wilson_ci(n_pred_pos, n_total)
        prec_p, prec_lo, prec_hi = wilson_ci(tp, n_pred_pos)
        acc_p, acc_lo, acc_hi = wilson_ci(tp + tn, n_total)

        aggregated[name] = {
            "seeds_included": [s for s in seeds if name in per_seed_systems[s]],
            "any_budget_infeasible": any(bool(e.get("budget_infeasible")) for e in entries),
            "across_seeds": across,
            "pooled_over_pairs": {
                "ci_type": "pooled_pairs_wilson_95",
                "n_pooled_observations": n_total,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "false_positive_hit_rate": {"estimate": fpr_p, "ci_low": fpr_lo, "ci_high": fpr_hi},
                "true_hit_retention": {"estimate": tpr_p, "ci_low": tpr_lo, "ci_high": tpr_hi},
                "overall_hit_rate": {"estimate": hr_p, "ci_low": hr_lo, "ci_high": hr_hi},
                "precision": {"estimate": prec_p, "ci_low": prec_lo, "ci_high": prec_hi},
                "accuracy": {"estimate": acc_p, "ci_low": acc_lo, "ci_high": acc_hi},
            },
        }
    return aggregated


def _estimate_dry_run(
    n_pairs: int,
    split_counts: dict[str, Any],
    cfg_snap: dict[str, Any],
    *,
    selected_systems: list[str],
    seeds: tuple[int, ...],
    sources: list[str],
    fp_budget: float,
) -> dict[str, Any]:
    """Return full system list, split counts, seeds, protocol hash, and cost/time estimate."""
    judge_in_tok, judge_out_tok = 220, 120
    judge_spec = cfg_snap.get("models", {}).get("judge", {})
    j_in_p = float(judge_spec.get("price_in_per_1m", 0.33))
    j_out_p = float(judge_spec.get("price_out_per_1m", 0.71))
    judge_cost_per = (judge_in_tok * j_in_p + judge_out_tok * j_out_p) / 1_000_000.0
    runs_judge = "llm_judge_verified" in selected_systems
    unique_calls = n_pairs if runs_judge else 0
    total_calls = (n_pairs * len(seeds)) if runs_judge else 0
    # 20b comparison variant (using console.groq.com openai/gpt-oss-20b pricing)
    fast_spec = cfg_snap.get("models", {}).get("fast", {})
    f_cost_per = (
        judge_in_tok * float(fast_spec.get("price_in_per_1m", 0.17))
        + judge_out_tok * float(fast_spec.get("price_out_per_1m", 0.36))
    ) / 1_000_000.0
    return {
        "dry_run": True,
        "all_named_systems": list(ALL_SYSTEMS),
        "systems": selected_systems,
        "seeds": list(seeds),
        "datasets": sources,
        "split_counts": split_counts,
        "fp_budget_dev": fp_budget,
        "n_test_pairs_per_seed": n_pairs,
        "judge_model_id": judge_spec.get("model_id"),
        "judge_price_per_1m": {"input": j_in_p, "output": j_out_p},
        "judge_assumed_tokens": {"input": judge_in_tok, "output": judge_out_tok},
        "estimated_llm_judge_calls": total_calls,
        "estimated_llm_judge_unique_calls": unique_calls,
        "estimated_llm_judge_cost_usd": round(unique_calls * judge_cost_per, 6),
        "estimated_llm_judge_cost_uncached_all_seeds_usd": round(total_calls * judge_cost_per, 6),
        "estimated_llm_judge_20b_unique_cost_usd": round(unique_calls * f_cost_per, 6),
        "groq_pricing_source_url": cfg_snap.get("groq_pricing_source_url"),
        "groq_pricing_checked_date": cfg_snap.get("groq_pricing_checked_date"),
        "estimated_cpu_time_s": round(n_pairs * len(seeds) * 0.08, 1),
        "estimated_gpu_time_s": round(n_pairs * len(seeds) * 0.015, 1),
        "protocol_sha256": cfg_snap["protocol_sha256"],
        "config_fingerprint": cfg_snap["config_fingerprint"],
        "git_hash": cfg_snap["git_hash"],
    }


def _resolve_selected_systems(
    systems: list[str] | None,
    *,
    offline_smoke: bool,
    skip_llm_judge: bool,
    has_injected_groq_client: bool,
) -> list[str]:
    if systems:
        unknown = [s for s in systems if s not in ALL_SYSTEMS]
        if unknown:
            raise ValueError(f"Unknown system(s) {unknown}. Valid: {ALL_SYSTEMS}")
        return list(systems)

    chosen = list(ALL_SYSTEMS)
    if offline_smoke:
        chosen = [
            s for s in chosen if s not in {"nli_verified", "cross_encoder_ots", "cross_encoder_ft"}
        ]
        if not has_injected_groq_client:
            chosen = [s for s in chosen if s != "llm_judge_verified"]
    elif skip_llm_judge:
        chosen = [s for s in chosen if s != "llm_judge_verified"]
    return chosen


def run_pairs_evaluation(
    *,
    output_dir: str | Path = "results",
    offline_smoke: bool = False,
    dry_run: bool = False,
    limit: int | None = None,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    fp_budget: float = 0.05,
    min_family_n: int = DEFAULT_MIN_FAMILY_N,
    include_lofo: bool = True,
    include_ablations: bool = True,
    resume: bool = True,
    scaled: bool = False,
    qqp_path: str | Path | None = None,
    paws_path: str | Path | None = None,
    stsb_path: str | Path | None = None,
    use_hf: bool = False,
    hf_max_rows: int = 1000,
    handwritten_path: str | Path = DEFAULT_HANDWRITTEN_PATH,
    ft_model_dir: str | Path | None = None,
    ce_ft_model_dir: str | Path | None = None,
    systems: list[str] | None = None,
    skip_llm_judge: bool = False,
    groq_client: GroqClient | None = None,
) -> dict[str, Any]:
    """Execute the full 3-seed resumable pairwise evaluation suite."""
    cfg = load_config()
    out_dir = Path(output_dir)
    ckpt_dir = out_dir / "checkpoints" / "pairs"
    selected = _resolve_selected_systems(
        systems,
        offline_smoke=offline_smoke,
        skip_llm_judge=skip_llm_judge,
        has_injected_groq_client=groq_client is not None,
    )
    protocol_sha = get_protocol_hash()

    # The encoder is needed even for --dry-run so QQP hard-negative mining runs and
    # the reported split counts match the frozen dataset exactly.
    load_encoder = None
    if scaled:
        load_encoder = HashTfidfEncoder() if offline_smoke else EmbeddingEncoder(cfg.embed_model_ots, batch_size=128)
    base_pairs, sources, easy_neg_counts, frozen_split = _load_all_datasets(
        seed=seeds[0],
        scaled=scaled,
        qqp_path=qqp_path,
        paws_path=paws_path,
        stsb_path=stsb_path,
        use_hf=use_hf,
        hf_max_rows=hf_max_rows,
        encoder=load_encoder,
    )
    def _split_for(seed: int) -> DatasetSplit:
        """Frozen split for --scaled (seeds vary model init only); re-split otherwise."""
        if frozen_split is not None:
            return frozen_split
        return make_in_distribution_splits(base_pairs, seed=seed)

    split0 = _split_for(seeds[0])
    split0_counts = split_counts_report(split0)
    preview_test = split0.test[:limit] if limit else split0.test

    data_fp = compute_fingerprint([p.pair_id for p in base_pairs])
    run_fp = compute_fingerprint(
        {
            "dataset_fp": data_fp,
            "sources": sources,
            "seeds": list(seeds),
            "selected_systems": selected,
            "fp_budget": fp_budget,
            "min_family_n": min_family_n,
            "offline_smoke": offline_smoke,
            "limit": limit,
            "include_lofo": include_lofo,
            "include_ablations": include_ablations,
            "protocol_sha256": protocol_sha,
            "embed_model": "hash-tfidf-offline" if offline_smoke else cfg.embed_model_ots,
        }
    )

    cfg_snap = snapshot_config(
        cfg,
        extra={
            "dataset_fingerprint": data_fp,
            "run_fingerprint": run_fp,
            "sources": sources,
            "offline_smoke": offline_smoke,
            "fp_budget": fp_budget,
            "min_family_n": min_family_n,
        },
        require_committed=not dry_run,
    )

    if dry_run:
        return _estimate_dry_run(
            len(preview_test),
            split0_counts,
            cfg_snap,
            selected_systems=selected,
            seeds=seeds,
            sources=sources,
            fp_budget=fp_budget,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "pairs_results.json"
    if resume and out_file.exists():
        existing = json.loads(out_file.read_text(encoding="utf-8"))
        if existing.get("run_fingerprint") == run_fp:
            return existing

    hw_pairs: list[PromptPair] = []
    if Path(handwritten_path).exists():
        hw_pairs = load_handwritten_pairs(handwritten_path)
        assert_no_leakage(split0.train, split0.dev, split0.test, heldout=hw_pairs)

    encoder = HashTfidfEncoder() if offline_smoke else EmbeddingEncoder(cfg.embed_model_ots)
    device = "cpu" if offline_smoke else get_device()

    per_seed_systems: dict[int, dict[str, dict[str, Any]]] = {}
    per_seed_mcnemar: dict[str, dict[str, Any]] = {}
    per_seed_frontier_gaps: dict[str, dict[str, Any]] = {}
    lofo_by_fold_seed: dict[str, dict[str, Any]] = {}
    ablation_by_name_seed: list[dict[str, Any]] = []
    hw_eval_by_seed: dict[str, dict[str, Any]] = {}

    with EnergyTracker(
        project_name="p12-run-pairs",
        n_requests=len(preview_test) * len(seeds),
        tdp_watts=cfg.estimated_device_tdp_watts,
        carbon_intensity_g_per_kwh=cfg.grid_carbon_intensity_g_per_kwh,
        prefer_codecarbon=not offline_smoke,
    ) as energy:
        for seed in seeds:
            seed_ckpt = ckpt_dir / f"seed_{seed}.json"
            seed_fp = compute_fingerprint({"run_fp": run_fp, "seed": seed})
            if resume and seed_ckpt.exists():
                cached = json.loads(seed_ckpt.read_text(encoding="utf-8"))
                if cached.get("seed_fingerprint") == seed_fp:
                    per_seed_systems[seed] = cached["systems"]
                    per_seed_mcnemar[str(seed)] = cached["mcnemar"]
                    per_seed_frontier_gaps[str(seed)] = cached.get("frontier_gaps", {})
                    if cached.get("handwritten_eval"):
                        hw_eval_by_seed[str(seed)] = cached["handwritten_eval"]
                    continue

            split = _split_for(seed)
            test_pairs = split.test[:limit] if limit else split.test
            dev_pairs = split.dev
            dev_y = [p.label for p in dev_pairs]
            test_y = [p.label for p in test_pairs]

            dev_sims = _cosines(encoder, dev_pairs)
            test_sims = _cosines(encoder, test_pairs)
            t_sim_info = tune_similarity_threshold(
                dev_y, dev_sims, split_name="dev", fp_budget=fp_budget
            )

            sys_out: dict[str, dict[str, Any]] = {}

            if "no_cache" in selected:
                sys_out["no_cache"] = _eval_decision_system(
                    "no_cache",
                    test_pairs,
                    test_sims,
                    t_low=float(np.max(test_sims)) + 1.0,
                    t_high=float(np.max(test_sims)) + 1.0,
                    budget_infeasible=False,
                    mode="no_cache",
                    device=device,
                    min_family_n=min_family_n,
                )

            if "sim_ots" in selected:
                sys_out["sim_ots"] = _eval_decision_system(
                    "sim_ots",
                    test_pairs,
                    test_sims,
                    t_low=t_sim_info["threshold"],
                    t_high=t_sim_info["threshold"],
                    budget_infeasible=t_sim_info["budget_infeasible"],
                    mode="no_verifier",
                    device=device,
                    min_family_n=min_family_n,
                )

            if "sim_ft" in selected:
                if offline_smoke:
                    ft_dev_sims = _offline_ft_cosines(encoder, split.train, dev_pairs, seed=seed)
                    ft_test_sims = _offline_ft_cosines(encoder, split.train, test_pairs, seed=seed)
                else:
                    if ft_model_dir:
                        ft_path = Path(ft_model_dir)
                    else:
                        from embed.finetune_embedding import finetune_embedding_model

                        manifest = finetune_embedding_model(
                            split.train,
                            split.dev,
                            split.test,
                            base_model=cfg.embed_model_ots,
                            output_dir=out_dir / "checkpoints" / "ft_embedding",
                            seed=seed,
                            resume=resume,
                        )
                        ft_path = Path(manifest["output_dir"])
                    ft_enc = EmbeddingEncoder(str(ft_path), device=device)
                    ft_dev_sims = _cosines(ft_enc, dev_pairs)
                    ft_test_sims = _cosines(ft_enc, test_pairs)

                t_ft_info = tune_similarity_threshold(
                    dev_y, ft_dev_sims, split_name="dev", fp_budget=fp_budget
                )
                sys_out["sim_ft"] = _eval_decision_system(
                    "sim_ft",
                    test_pairs,
                    ft_test_sims,
                    t_low=t_ft_info["threshold"],
                    t_high=t_ft_info["threshold"],
                    budget_infeasible=t_ft_info["budget_infeasible"],
                    mode="no_verifier",
                    device=device,
                    min_family_n=min_family_n,
                )

            if "rule_verified" in selected:
                rule = RuleBaselineVerifier()
                t0 = time.perf_counter()
                dev_rule = rule.predict_proba_batch([(p.prompt_a, p.prompt_b) for p in dev_pairs])
                test_rule = rule.predict_proba_batch([(p.prompt_a, p.prompt_b) for p in test_pairs])
                rule_ms = np.full(
                    len(test_pairs),
                    ((time.perf_counter() - t0) * 1000.0) / max(1, len(dev_pairs) + len(test_pairs)),
                )
                rule_thr = tune_three_band_thresholds(
                    dev_y, dev_sims, dev_rule, split_name="dev", fp_budget=fp_budget
                )
                sys_out["rule_verified"] = _eval_decision_system(
                    "rule_verified",
                    test_pairs,
                    test_sims,
                    t_low=rule_thr["t_low"],
                    t_high=rule_thr["t_high"],
                    budget_infeasible=rule_thr["budget_infeasible"],
                    v_scores=test_rule,
                    v_thr=rule_thr["verifier_threshold"],
                    mode="borderline",
                    v_latencies_ms=rule_ms,
                    device=device,
                    min_family_n=min_family_n,
                )

            bi_v = None
            bi_thr: dict[str, Any] = {}
            if "bi_encoder_borderline" in selected or "bi_encoder_verify_all" in selected:
                trained = train_single_seed(
                    split.train,
                    split.dev,
                    split.test,
                    encoder,
                    seed=seed,
                    epochs=6 if offline_smoke else 25,
                    hidden_dim=64 if offline_smoke else 128,
                    device=device,
                    output_dir=out_dir / "checkpoints" / "bi_encoder" / f"seed_{seed}",
                    resume=resume,
                    require_committed=True,
                )
                bi_v = trained["verifier"]
                dev_bi = bi_v.predict_proba_batch([(p.prompt_a, p.prompt_b) for p in dev_pairs])
                t0 = time.perf_counter()
                test_bi = bi_v.predict_proba_batch([(p.prompt_a, p.prompt_b) for p in test_pairs])
                bi_ms = np.full(
                    len(test_pairs),
                    ((time.perf_counter() - t0) * 1000.0) / max(1, len(test_pairs)),
                )
                bi_thr = tune_three_band_thresholds(
                    dev_y, dev_sims, dev_bi, split_name="dev", fp_budget=fp_budget, mode="borderline"
                )
                if "bi_encoder_borderline" in selected:
                    sys_out["bi_encoder_borderline"] = _eval_decision_system(
                        "bi_encoder_borderline",
                        test_pairs,
                        test_sims,
                        t_low=bi_thr["t_low"],
                        t_high=bi_thr["t_high"],
                        budget_infeasible=bi_thr["budget_infeasible"],
                        v_scores=test_bi,
                        v_thr=bi_thr["verifier_threshold"],
                        mode="borderline",
                        v_latencies_ms=bi_ms,
                        device=device,
                        min_family_n=min_family_n,
                    )
                if "bi_encoder_verify_all" in selected:
                    bi_all_thr = tune_three_band_thresholds(
                        dev_y, dev_sims, dev_bi, split_name="dev", fp_budget=fp_budget, mode="verify_all"
                    )
                    sys_out["bi_encoder_verify_all"] = _eval_decision_system(
                        "bi_encoder_verify_all",
                        test_pairs,
                        test_sims,
                        t_low=bi_all_thr["t_low"],
                        t_high=bi_all_thr["t_high"],
                        budget_infeasible=bi_all_thr["budget_infeasible"],
                        v_scores=test_bi,
                        v_thr=bi_all_thr["verifier_threshold"],
                        mode="verify_all",
                        v_latencies_ms=bi_ms,
                        device=device,
                        min_family_n=min_family_n,
                    )

            if "nli_verified" in selected:
                from verifier.nli_baseline import NLIBaselineVerifier

                nli = NLIBaselineVerifier(model_name=cfg.nli_model, device=device)
                dev_nli = nli.predict_proba_batch([(p.prompt_a, p.prompt_b) for p in dev_pairs])
                t0 = time.perf_counter()
                test_nli = nli.predict_proba_batch([(p.prompt_a, p.prompt_b) for p in test_pairs])
                nli_ms = np.full(
                    len(test_pairs),
                    ((time.perf_counter() - t0) * 1000.0) / max(1, len(test_pairs)),
                )
                nli_thr = tune_three_band_thresholds(
                    dev_y, dev_sims, dev_nli, split_name="dev", fp_budget=fp_budget
                )
                sys_out["nli_verified"] = _eval_decision_system(
                    "nli_verified",
                    test_pairs,
                    test_sims,
                    t_low=nli_thr["t_low"],
                    t_high=nli_thr["t_high"],
                    budget_infeasible=nli_thr["budget_infeasible"],
                    v_scores=test_nli,
                    v_thr=nli_thr["verifier_threshold"],
                    mode="borderline",
                    v_latencies_ms=nli_ms,
                    device=device,
                    min_family_n=min_family_n,
                )

            if "cross_encoder_ots" in selected:
                from verifier.cross_encoder import CrossEncoderVerifier

                ce_ots = CrossEncoderVerifier(model_name=cfg.cross_encoder_model, device=device)
                dev_ce = ce_ots.predict_proba_batch([(p.prompt_a, p.prompt_b) for p in dev_pairs])
                t0 = time.perf_counter()
                test_ce = ce_ots.predict_proba_batch([(p.prompt_a, p.prompt_b) for p in test_pairs])
                ce_ms = np.full(
                    len(test_pairs),
                    ((time.perf_counter() - t0) * 1000.0) / max(1, len(test_pairs)),
                )
                ce_thr = tune_three_band_thresholds(
                    dev_y, dev_sims, dev_ce, split_name="dev", fp_budget=fp_budget
                )
                sys_out["cross_encoder_ots"] = _eval_decision_system(
                    "cross_encoder_ots",
                    test_pairs,
                    test_sims,
                    t_low=ce_thr["t_low"],
                    t_high=ce_thr["t_high"],
                    budget_infeasible=ce_thr["budget_infeasible"],
                    v_scores=test_ce,
                    v_thr=ce_thr["verifier_threshold"],
                    mode="borderline",
                    v_latencies_ms=ce_ms,
                    device=device,
                    min_family_n=min_family_n,
                )

            if "cross_encoder_ft" in selected:
                from verifier.cross_encoder import CrossEncoderVerifier, finetune_cross_encoder

                if ce_ft_model_dir:
                    ce_ft_path = Path(ce_ft_model_dir)
                else:
                    ce_manifest = finetune_cross_encoder(
                        split.train,
                        split.dev,
                        split.test,
                        base_model=cfg.cross_encoder_model,
                        output_dir=out_dir / "checkpoints" / "cross_encoder_ft",
                        seed=seed,
                        device=device,
                        resume=resume,
                    )
                    ce_ft_path = Path(ce_manifest["output_dir"])
                ce_ft = CrossEncoderVerifier(model_name=str(ce_ft_path), device=device)
                dev_ce_ft = ce_ft.predict_proba_batch([(p.prompt_a, p.prompt_b) for p in dev_pairs])
                t0 = time.perf_counter()
                test_ce_ft = ce_ft.predict_proba_batch([(p.prompt_a, p.prompt_b) for p in test_pairs])
                ce_ft_ms = np.full(
                    len(test_pairs),
                    ((time.perf_counter() - t0) * 1000.0) / max(1, len(test_pairs)),
                )
                ce_ft_thr = tune_three_band_thresholds(
                    dev_y, dev_sims, dev_ce_ft, split_name="dev", fp_budget=fp_budget
                )
                sys_out["cross_encoder_ft"] = _eval_decision_system(
                    "cross_encoder_ft",
                    test_pairs,
                    test_sims,
                    t_low=ce_ft_thr["t_low"],
                    t_high=ce_ft_thr["t_high"],
                    budget_infeasible=ce_ft_thr["budget_infeasible"],
                    v_scores=test_ce_ft,
                    v_thr=ce_ft_thr["verifier_threshold"],
                    mode="borderline",
                    v_latencies_ms=ce_ft_ms,
                    device=device,
                    min_family_n=min_family_n,
                )

            if "llm_judge_verified" in selected:
                active_client = groq_client or GroqClient(cfg)
                judge = LLMJudgeVerifier(active_client, tier="judge")
                judge.reset_stats()
                dev_judge_scores = judge.predict_proba_batch(
                    [(p.prompt_a, p.prompt_b) for p in dev_pairs]
                )
                t0 = time.perf_counter()
                test_judge = judge.predict_proba_batch(
                    [(p.prompt_a, p.prompt_b) for p in test_pairs]
                )
                j_stats = judge.get_stats()
                j_ms = np.full(
                    len(test_pairs),
                    ((time.perf_counter() - t0) * 1000.0) / max(1, len(test_pairs)),
                )
                j_thr = tune_three_band_thresholds(
                    dev_y, dev_sims, dev_judge_scores, split_name="dev", fp_budget=fp_budget
                )
                sys_out["llm_judge_verified"] = _eval_decision_system(
                    "llm_judge_verified",
                    test_pairs,
                    test_sims,
                    t_low=j_thr["t_low"],
                    t_high=j_thr["t_high"],
                    budget_infeasible=j_thr["budget_infeasible"],
                    v_scores=test_judge,
                    v_thr=j_thr["verifier_threshold"],
                    mode="borderline",
                    v_latencies_ms=j_ms,
                    device="api",
                    min_family_n=min_family_n,
                    judge_cost_usd=j_stats["total_cost_usd"],
                )
                sys_out["llm_judge_verified"]["judge_stats"] = j_stats

            # Paired McNemar tests vs bi_encoder_borderline
            mc_seed: dict[str, Any] = {}
            if "bi_encoder_borderline" in sys_out:
                my_vec = sys_out["bi_encoder_borderline"]["_correct_vec"]
                for s_name, s_data in sys_out.items():
                    if s_name != "bi_encoder_borderline":
                        mc_seed[s_name] = mcnemar_test(my_vec, s_data["_correct_vec"])

            # Req 3: Matched-error-rate frontier gap vs static-threshold frontier (`sim_ots`) with bootstrap CIs.
            gaps_seed: dict[str, Any] = {}
            if "sim_ots" in sys_out:
                static_scores = sys_out["sim_ots"]["_cont_scores"]
                for s_name, s_data in sys_out.items():
                    if s_name in {"sim_ots", "no_cache"}:
                        continue
                    gaps_seed[s_name] = compute_frontier_gap_bootstrap(
                        test_y,
                        s_data["_cont_scores"],
                        static_scores,
                        n_resamples=100 if offline_smoke else 300,
                        seed=seed,
                    )

            for s_data in sys_out.values():
                s_data.pop("_correct_vec", None)
                s_data.pop("_cont_scores", None)

            hw_m: dict[str, Any] | None = None
            if hw_pairs and bi_v is not None:
                hw_slice = hw_pairs[:limit] if limit else hw_pairs
                hw_sims = _cosines(encoder, hw_slice)
                hw_bi = bi_v.predict_proba_batch([(p.prompt_a, p.prompt_b) for p in hw_slice])
                hw_m = _eval_decision_system(
                    f"bi_encoder_handwritten_seed_{seed}",
                    hw_slice,
                    hw_sims,
                    t_low=bi_thr["t_low"],
                    t_high=bi_thr["t_high"],
                    budget_infeasible=bi_thr["budget_infeasible"],
                    v_scores=hw_bi,
                    v_thr=bi_thr["verifier_threshold"],
                    mode="borderline",
                    device=device,
                    min_family_n=min_family_n,
                )
                hw_m.pop("_correct_vec", None)
                hw_m.pop("_cont_scores", None)
                hw_m.pop("curve", None)
                hw_eval_by_seed[str(seed)] = hw_m

            seed_ckpt.write_text(
                json.dumps(
                    {
                        "seed": seed,
                        "seed_fingerprint": seed_fp,
                        "protocol_sha256": protocol_sha,
                        "systems": sys_out,
                        "mcnemar": mc_seed,
                        "frontier_gaps": gaps_seed,
                        "handwritten_eval": hw_m,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            per_seed_systems[seed] = sys_out
            per_seed_mcnemar[str(seed)] = mc_seed
            per_seed_frontier_gaps[str(seed)] = gaps_seed

        # D1: LOFO folds (resumable per fold AND per seed)
        lofo_results: dict[str, dict[str, Any]] = {}
        if include_lofo:
            for seed in seeds:
                all_lofo = make_all_lofo_splits(base_pairs, seed=seed)
                for fam, l_split in all_lofo.items():
                    fold_key = f"{fam}_seed_{seed}"
                    fold_ckpt = ckpt_dir / f"lofo_{fold_key}.json"
                    fold_fp = compute_fingerprint({"run_fp": run_fp, "fold": fam, "seed": seed})
                    if resume and fold_ckpt.exists():
                        cached_f = json.loads(fold_ckpt.read_text(encoding="utf-8"))
                        if cached_f.get("fold_fingerprint") == fold_fp:
                            lofo_by_fold_seed[fold_key] = cached_f["metrics"]
                            if seed == seeds[0]:
                                lofo_results[fam] = cached_f["metrics"]
                            continue

                    l_test = l_split.test[:limit] if limit else l_split.test
                    l_dev_sims = _cosines(encoder, l_split.dev)
                    l_test_sims = _cosines(encoder, l_test)
                    l_dev_y = [p.label for p in l_split.dev]
                    l_trained = train_single_seed(
                        l_split.train,
                        l_split.dev,
                        l_test,
                        encoder,
                        seed=seed,
                        epochs=6 if offline_smoke else 20,
                        hidden_dim=64 if offline_smoke else 128,
                        heldout_family=fam,
                        device=device,
                        output_dir=out_dir / "checkpoints" / "lofo" / f"lofo_{fam}" / f"seed_{seed}",
                        resume=resume,
                        require_committed=True,
                    )
                    l_v = l_trained["verifier"]
                    l_dv_scores = l_v.predict_proba_batch([(p.prompt_a, p.prompt_b) for p in l_split.dev])
                    l_ts_scores = l_v.predict_proba_batch([(p.prompt_a, p.prompt_b) for p in l_test])
                    l_thr = tune_three_band_thresholds(
                        l_dev_y, l_dev_sims, l_dv_scores, split_name="dev", fp_budget=fp_budget
                    )
                    m = _eval_decision_system(
                        f"lofo_{fam}",
                        l_test,
                        l_test_sims,
                        t_low=l_thr["t_low"],
                        t_high=l_thr["t_high"],
                        budget_infeasible=l_thr["budget_infeasible"],
                        v_scores=l_ts_scores,
                        v_thr=l_thr["verifier_threshold"],
                        mode="borderline",
                        device=device,
                        min_family_n=min_family_n,
                    )
                    m.pop("_correct_vec", None)
                    m.pop("_cont_scores", None)
                    m.pop("curve", None)
                    m.pop("failures", None)
                    fold_ckpt.write_text(
                        json.dumps({"fold_fingerprint": fold_fp, "metrics": m}, indent=2),
                        encoding="utf-8",
                    )
                    lofo_by_fold_seed[fold_key] = m
                    if seed == seeds[0]:
                        lofo_results[fam] = m

        # Ablations (resumable per ablation & per seed)
        if include_ablations:
            ab_configs = [
                ("full_with_hn", "full", True, "borderline"),
                ("full_no_hn", "full", False, "borderline"),
                ("symmetric_with_hn", "symmetric", True, "borderline"),
                ("diff_only_with_hn", "diff_only", True, "borderline"),
                ("cosine_only", "cosine_only", True, "borderline"),
            ]
            split_ab = _split_for(seeds[0])
            test_ab = split_ab.test[:limit] if limit else split_ab.test
            dev_ab_sims = _cosines(encoder, split_ab.dev)
            test_ab_sims = _cosines(encoder, test_ab)
            dev_ab_y = [p.label for p in split_ab.dev]
            for ab_name, fmode, use_hn, pmode in ab_configs:
                ab_ckpt = ckpt_dir / f"ablation_{ab_name}_seed_{seeds[0]}.json"
                ab_fp = compute_fingerprint(
                    {"run_fp": run_fp, "ablation": ab_name, "seed": seeds[0]}
                )
                if resume and ab_ckpt.exists():
                    cached_ab = json.loads(ab_ckpt.read_text(encoding="utf-8"))
                    if cached_ab.get("ablation_fingerprint") == ab_fp:
                        ablation_by_name_seed.append(cached_ab["metrics"])
                        continue

                ab_tr = train_single_seed(
                    split_ab.train,
                    split_ab.dev,
                    test_ab,
                    encoder,
                    seed=seeds[0],
                    feature_mode=fmode,
                    use_hard_negative_weighting=use_hn,
                    epochs=6 if offline_smoke else 20,
                    hidden_dim=64 if offline_smoke else 128,
                    device=device,
                    output_dir=out_dir / "checkpoints" / "ablations" / ab_name / f"seed_{seeds[0]}",
                    resume=resume,
                    require_committed=True,
                )
                ab_v = ab_tr["verifier"]
                ab_dv = ab_v.predict_proba_batch([(p.prompt_a, p.prompt_b) for p in split_ab.dev])
                ab_ts = ab_v.predict_proba_batch([(p.prompt_a, p.prompt_b) for p in test_ab])
                ab_thr = tune_three_band_thresholds(
                    dev_ab_y, dev_ab_sims, ab_dv, split_name="dev", fp_budget=fp_budget, mode=pmode
                )
                ab_m = _eval_decision_system(
                    ab_name,
                    test_ab,
                    test_ab_sims,
                    t_low=ab_thr["t_low"],
                    t_high=ab_thr["t_high"],
                    budget_infeasible=ab_thr["budget_infeasible"],
                    v_scores=ab_ts,
                    v_thr=ab_thr["verifier_threshold"],
                    mode=pmode,
                    device=device,
                    min_family_n=min_family_n,
                )
                rec = {
                    "name": ab_name,
                    "feature_mode": fmode,
                    "use_hard_negatives": use_hn,
                    "mode": pmode,
                    "fpr": ab_m["false_positive_hit_rate"],
                    "true_hit_retention": ab_m["true_hit_retention"],
                    "f1": ab_m["f1"],
                    "auprc": ab_m["auprc"],
                    "budget_infeasible": ab_m["budget_infeasible"],
                }
                ab_ckpt.write_text(
                    json.dumps({"ablation_fingerprint": ab_fp, "metrics": rec}, indent=2),
                    encoding="utf-8",
                )
                ablation_by_name_seed.append(rec)

    first_seed = seeds[0]
    first_systems = per_seed_systems[first_seed]
    systems_agg = _aggregate_across_seeds(per_seed_systems)

    # Flag template-trivial families strictly on DEV (rule accuracy > 95%) and
    # exclude them from the headline LOFO generalization gap.
    rb_check = RuleBaselineVerifier()
    dev_fams_all = sorted({p.family for p in split0.dev})
    template_trivial_families: list[str] = []
    for fam in dev_fams_all:
        f_items = [p for p in split0.dev if p.family == fam]
        if len(f_items) >= min_family_n:
            f_acc = float(
                np.mean([(rb_check.predict_proba(p.prompt_a, p.prompt_b) >= 0.5) == bool(p.label) for p in f_items])
            )
            if f_acc > 0.95:
                template_trivial_families.append(fam)
    headline_lofo = {
        fam: m for fam, m in lofo_results.items() if fam not in set(template_trivial_families)
    }

    payload: dict[str, Any] = {
        "run_fingerprint": run_fp,
        "protocol_sha256": protocol_sha,
        "config_snapshot": cfg_snap,
        "offline_smoke": offline_smoke,
        "datasets": sources,
        "split_counts": split0_counts,
        "easy_negatives_counts": easy_neg_counts,
        "min_family_n": min_family_n,
        "seeds": list(seeds),
        "all_named_systems": list(ALL_SYSTEMS),
        "systems_selected": selected,
        "systems": first_systems,
        "systems_by_seed": {str(s): v for s, v in per_seed_systems.items()},
        "systems_aggregated": systems_agg,
        "frontier_gap_vs_sim_ots": per_seed_frontier_gaps.get(str(first_seed), {}),
        "frontier_gap_by_seed": per_seed_frontier_gaps,
        "mcnemar_vs_bi_encoder": per_seed_mcnemar.get(str(first_seed), {}),
        "mcnemar_by_seed": per_seed_mcnemar,
        "template_trivial_families": template_trivial_families,
        "headline_lofo_families": sorted(headline_lofo.keys()),
        "lofo": lofo_results,
        "lofo_by_fold_seed": lofo_by_fold_seed,
        "generalization_gap": compute_generalization_gap(
            first_systems["bi_encoder_borderline"], headline_lofo
        )
        if (headline_lofo and "bi_encoder_borderline" in first_systems)
        else {},
        "generalization_gap_all_families": compute_generalization_gap(
            first_systems["bi_encoder_borderline"], lofo_results
        )
        if (lofo_results and "bi_encoder_borderline" in first_systems)
        else {},
        "ablations": ablation_by_name_seed,
        "handwritten_eval": hw_eval_by_seed.get(
            str(first_seed), {"status": "handwritten_file_missing"}
        ),
        "handwritten_eval_by_seed": hw_eval_by_seed,
        "energy": energy.report,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run 3-seed pairwise semantic-cache evaluation.")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--fp-budget", type=float, default=0.05)
    parser.add_argument("--min-family-n", type=int, default=DEFAULT_MIN_FAMILY_N)
    parser.add_argument("--scaled", action="store_true", help="Build >=10k/2k/2k QQP+PAWS+perturb dataset.")
    parser.add_argument("--qqp-path", default=None)
    parser.add_argument("--paws-path", default=None)
    parser.add_argument("--stsb-path", default=None)
    parser.add_argument("--use-hf", action="store_true")
    parser.add_argument("--hf-max-rows", type=int, default=1000)
    parser.add_argument("--handwritten-path", default=str(DEFAULT_HANDWRITTEN_PATH))
    parser.add_argument("--ft-model-dir", default=None)
    parser.add_argument("--ce-ft-model-dir", default=None)
    parser.add_argument("--systems", nargs="+", default=None, choices=list(ALL_SYSTEMS))
    parser.add_argument("--skip-llm-judge", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--offline-smoke", action="store_true")
    parser.add_argument("--no-lofo", action="store_true")
    parser.add_argument("--no-ablations", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    res = run_pairs_evaluation(
        output_dir=args.output_dir,
        offline_smoke=args.offline_smoke,
        dry_run=args.dry_run,
        limit=args.limit,
        seeds=tuple(args.seeds),
        fp_budget=args.fp_budget,
        min_family_n=args.min_family_n,
        include_lofo=not args.no_lofo,
        include_ablations=not args.no_ablations,
        resume=not args.no_resume,
        scaled=args.scaled,
        qqp_path=args.qqp_path,
        paws_path=args.paws_path,
        stsb_path=args.stsb_path,
        use_hf=args.use_hf,
        hf_max_rows=args.hf_max_rows,
        handwritten_path=args.handwritten_path,
        ft_model_dir=args.ft_model_dir,
        ce_ft_model_dir=args.ce_ft_model_dir,
        systems=args.systems,
        skip_llm_judge=args.skip_llm_judge,
    )
    if args.dry_run:
        print("DRY RUN — Configured Systems:")
        for i, name in enumerate(res["systems"], start=1):
            print(f"  {i}. {name}")
        print(json.dumps(res, indent=2))
    else:
        print(f"Saved pairwise results to {Path(args.output_dir) / 'pairs_results.json'}")
        for name, agg in res["systems_aggregated"].items():
            ac = agg["across_seeds"]
            pl = agg["pooled_over_pairs"]
            print(
                f"  {name:24s} "
                f"FPR={ac['false_positive_hit_rate']['mean']:.2%} "
                f"[seed95%: {ac['false_positive_hit_rate']['ci_low']:.2%},{ac['false_positive_hit_rate']['ci_high']:.2%}] "
                f"[poolWilson: {pl['false_positive_hit_rate']['ci_low']:.2%},{pl['false_positive_hit_rate']['ci_high']:.2%}] "
                f"TPR={ac['true_hit_retention']['mean']:.2%} "
                f"infeasible={agg['any_budget_infeasible']}"
            )


if __name__ == "__main__":
    _cli()
