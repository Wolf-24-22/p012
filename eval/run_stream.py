"""Resumable request-stream evaluation runner (with/without D2 TTL expiry)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from cache.policy import CachePolicy
from cache.simulator import CacheSimulator, generate_request_stream
from cache.ttl import TTLPolicy
from data.perturb import generate_perturbation_pairs
from data.splits import make_in_distribution_splits
from data.timesensitive import build_timesensitive_set
from embed.encode import EmbeddingEncoder, HashTfidfEncoder
from eval.energy import EnergyTracker
from eval.metrics import compute_frontier_gap_bootstrap, compute_matched_error_frontier
from models.config import PolicyConfig, TimeSensitivityConfig, compute_fingerprint, load_config, snapshot_config
from verifier.rule_baseline import RuleBaselineVerifier


def run_stream_evaluation(
    *,
    output_dir: str | Path = "results",
    n_requests: int = 200,
    perturbation_rate: float = 0.35,
    zipf_alpha: float = 1.2,
    seed: int = 42,
    offline_smoke: bool = False,
    dry_run: bool = False,
    limit: int | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Compare stream performance with and without verifier and D2 TTL expiry."""
    cfg = load_config()
    eff_n = limit if limit is not None else n_requests
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_fp = compute_fingerprint(
        {
            "n_requests": eff_n,
            "perturbation_rate": perturbation_rate,
            "zipf_alpha": zipf_alpha,
            "seed": seed,
            "offline_smoke": offline_smoke,
        }
    )
    cfg_snap = snapshot_config(
        cfg,
        extra={"run_fingerprint": run_fp, "offline_smoke": offline_smoke},
        require_committed=not dry_run,
    )

    if dry_run:
        return {
            "dry_run": True,
            "n_requests": eff_n,
            "estimated_llm_cost_usd": 0.0,
            "note": "Stream simulator uses cached/simulated LLM answers (zero API cost).",
            "protocol_sha256": cfg_snap["protocol_sha256"],
            "git_hash": cfg_snap["git_hash"],
            "config_fingerprint": cfg_snap["config_fingerprint"],
        }

    out_file = out_dir / "stream_results.json"
    if resume and out_file.exists():
        existing = json.loads(out_file.read_text(encoding="utf-8"))
        if existing.get("run_fingerprint") == run_fp:
            return existing

    encoder = HashTfidfEncoder() if offline_smoke else EmbeddingEncoder(cfg.embed_model_ots)
    pairs = generate_perturbation_pairs(seed=seed)
    split = make_in_distribution_splits(pairs, seed=seed)
    stream = generate_request_stream(
        split.test,
        n_requests=eff_n,
        zipf_alpha=zipf_alpha,
        perturbation_rate=perturbation_rate,
        seed=seed,
    )

    configs = [
        ("sim_only_no_ttl", PolicyConfig(t_low=0.72, t_high=0.92, mode="no_verifier"), None, False),
        ("rule_verified_no_ttl", PolicyConfig(t_low=0.65, t_high=0.98, mode="borderline"), RuleBaselineVerifier(), False),
        ("rule_verified_with_ttl", PolicyConfig(t_low=0.65, t_high=0.98, mode="borderline"), RuleBaselineVerifier(), True),
    ]

    results: dict[str, dict[str, Any]] = {}
    stream_frontiers: dict[str, dict[str, Any]] = {}
    stream_raw_scores: dict[str, list[float]] = {}
    stream_raw_y: list[int] = []
    with EnergyTracker(
        project_name="p12-run-stream",
        n_requests=eff_n * len(configs),
        tdp_watts=cfg.estimated_device_tdp_watts,
        carbon_intensity_g_per_kwh=cfg.grid_carbon_intensity_g_per_kwh,
        prefer_codecarbon=not offline_smoke,
    ) as energy:
        for name, pcfg, ver, ttl_on in configs:
            ttl = TTLPolicy(TimeSensitivityConfig(enabled=ttl_on))
            sim = CacheSimulator(
                encoder=encoder,
                policy=CachePolicy(pcfg, verifier=ver, ttl_policy=ttl),
            )
            out = sim.run(stream, log_path=out_dir / f"stream_{name}.jsonl", use_faiss=True)
            results[name] = out["summary"]
            recs = out["records"]
            ys = [int(r["gold_label"]) for r in recs]
            scores = [float(r["decision_score"]) for r in recs]
            if not stream_raw_y:
                stream_raw_y = ys
            stream_raw_scores[name] = scores
            stream_frontiers[name] = compute_matched_error_frontier(ys, scores)

        stream_frontier_gaps: dict[str, Any] = {}
        if "sim_only_no_ttl" in stream_raw_scores and stream_raw_y:
            sta_s = stream_raw_scores["sim_only_no_ttl"]
            for name, sys_s in stream_raw_scores.items():
                if name == "sim_only_no_ttl":
                    continue
                stream_frontier_gaps[name] = compute_frontier_gap_bootstrap(
                    stream_raw_y, sys_s, sta_s, n_resamples=200, seed=seed
                )

        # Dedicated D2 time-sensitive stale-hit comparison
        ts_items = build_timesensitive_set(enabled=cfg.time_sensitivity.enabled)
        ts_summary: dict[str, Any] = {}
        if ts_items:
            ttl_on = TTLPolicy(TimeSensitivityConfig(enabled=True))
            ttl_off = TTLPolicy(TimeSensitivityConfig(enabled=False))
            served_no_ttl = [
                it for it in ts_items if not ttl_off.is_expired(category=it.category, cached_at_s=it.cached_at_s, query_time_s=it.query_time_s)
            ]
            served_with_ttl = [
                it for it in ts_items if not ttl_on.is_expired(category=it.category, cached_at_s=it.cached_at_s, query_time_s=it.query_time_s)
            ]
            stale_no_ttl = sum(1 for it in served_no_ttl if it.gold_stale)
            stale_with_ttl = sum(1 for it in served_with_ttl if it.gold_stale)
            ts_summary = {
                "enabled": True,
                "n_items": len(ts_items),
                "stale_hits_without_ttl": stale_no_ttl,
                "stale_hit_rate_without_ttl": stale_no_ttl / max(1, len(served_no_ttl)),
                "stale_hits_with_ttl": stale_with_ttl,
                "stale_hit_rate_with_ttl": stale_with_ttl / max(1, len(served_with_ttl)),
                "fresh_retention_with_ttl": sum(1 for it in served_with_ttl if not it.gold_stale)
                / max(1, sum(1 for it in ts_items if not it.gold_stale)),
            }
        else:
            ts_summary = {"enabled": False}

    payload = {
        "run_fingerprint": run_fp,
        "config_snapshot": cfg_snap,
        "offline_smoke": offline_smoke,
        "stream_systems": results,
        "stream_frontiers": stream_frontiers,
        "stream_frontier_gap_vs_sim_only": stream_frontier_gaps,
        "timesensitive_d2": ts_summary,
        "energy": energy.report,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run cache stream simulation evaluation.")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--n-requests", type=int, default=200)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--perturbation-rate", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--offline-smoke", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    res = run_stream_evaluation(
        output_dir=args.output_dir,
        n_requests=args.n_requests,
        limit=args.limit,
        perturbation_rate=args.perturbation_rate,
        seed=args.seed,
        offline_smoke=args.offline_smoke,
        dry_run=args.dry_run,
        resume=not args.no_resume,
    )
    if args.dry_run:
        print(json.dumps(res, indent=2))
    else:
        print(f"Saved stream results to {Path(args.output_dir) / 'stream_results.json'}")
        print(json.dumps(res["timesensitive_d2"], indent=2))


if __name__ == "__main__":
    _cli()
