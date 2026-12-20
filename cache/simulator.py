"""Zipf-like request stream generator and decision-logging cache simulator."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from cache.policy import CachePolicy
from cache.store import CacheEntry, VectorCacheStore
from cache.ttl import classify_time_category
from data import PromptPair


@dataclass(frozen=True)
class StreamEvent:
    """Single incoming query event inside a simulated gateway request stream."""

    step: int
    prompt: str
    base_prompt: str
    source_question_id: str
    gold_equivalent_to_base: int  # 1 if reusing base answer is correct, 0 otherwise
    family: str
    category: str
    timestamp_s: float
    gold_valid_until_s: float | None = None


def generate_request_stream(
    pairs: list[PromptPair],
    *,
    n_requests: int = 200,
    zipf_alpha: float = 1.2,
    perturbation_rate: float = 0.35,
    seed: int = 42,
    start_time_s: float = 1_700_000_000.0,
    mean_interarrival_s: float = 120.0,
) -> list[StreamEvent]:
    """Generate a request stream with Zipf popularity and configurable perturbation rate."""
    if not pairs:
        return []
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Group pairs by base prompt so repeated hits and perturbations share an anchor.
    by_src: dict[str, list[PromptPair]] = {}
    for p in pairs:
        by_src.setdefault(p.source_question_id, []).append(p)
    keys = sorted(by_src.keys())
    ranks = np.arange(1, len(keys) + 1, dtype=np.float64)
    probs = ranks ** (-zipf_alpha)
    probs /= probs.sum()

    events: list[StreamEvent] = []
    seen_base: set[str] = set()
    now_s = float(start_time_s)

    for step in range(n_requests):
        now_s += float(np_rng.exponential(mean_interarrival_s))
        k_idx = int(np_rng.choice(len(keys), p=probs))
        src_id = keys[k_idx]
        group = by_src[src_id]
        anchor = group[0]
        cat = classify_time_category(anchor.prompt_a)

        # First occurrence warms the cache with the anchor prompt.
        if src_id not in seen_base:
            seen_base.add(src_id)
            events.append(
                StreamEvent(
                    step=step,
                    prompt=anchor.prompt_a,
                    base_prompt=anchor.prompt_a,
                    source_question_id=src_id,
                    gold_equivalent_to_base=1,
                    family="seed_warmup",
                    category=cat,
                    timestamp_s=now_s,
                )
            )
            continue

        neg_candidates = [p for p in group if p.label == 0]
        pos_candidates = [p for p in group if p.label == 1]

        if rng.random() < perturbation_rate and neg_candidates:
            chosen = rng.choice(neg_candidates)
            events.append(
                StreamEvent(
                    step=step,
                    prompt=chosen.prompt_b,
                    base_prompt=chosen.prompt_a,
                    source_question_id=src_id,
                    gold_equivalent_to_base=0,
                    family=chosen.family,
                    category=cat,
                    timestamp_s=now_s,
                )
            )
        elif pos_candidates and rng.random() < 0.5:
            chosen = rng.choice(pos_candidates)
            events.append(
                StreamEvent(
                    step=step,
                    prompt=chosen.prompt_b,
                    base_prompt=chosen.prompt_a,
                    source_question_id=src_id,
                    gold_equivalent_to_base=1,
                    family=chosen.family,
                    category=cat,
                    timestamp_s=now_s,
                )
            )
        else:
            events.append(
                StreamEvent(
                    step=step,
                    prompt=anchor.prompt_a,
                    base_prompt=anchor.prompt_a,
                    source_question_id=src_id,
                    gold_equivalent_to_base=1,
                    family="exact_repeat",
                    category=cat,
                    timestamp_s=now_s,
                )
            )
    return events


class CacheSimulator:
    """Runs a StreamEvent list through a VectorCacheStore + CachePolicy and logs every decision."""

    def __init__(
        self,
        encoder: Any,
        policy: CachePolicy,
        *,
        llm_cost_per_call_usd: float = 0.0002,
        llm_latency_s: float = 0.35,
        answer_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.encoder = encoder
        self.policy = policy
        self.llm_cost_per_call_usd = llm_cost_per_call_usd
        self.llm_latency_s = llm_latency_s
        self.answer_fn = answer_fn or (lambda p: f"[simulated answer for: {p[:48]}]")

    def run(
        self,
        events: list[StreamEvent],
        *,
        log_path: str | Path | None = None,
        use_faiss: bool = True,
    ) -> dict[str, Any]:
        """Execute all stream events and return detailed records and aggregate counts."""
        if not events:
            return {"records": [], "summary": {"n_requests": 0}}

        unique_prompts = list({e.prompt for e in events})
        emb_mat = self.encoder.encode(unique_prompts)
        emb_map = {p: emb_mat[i] for i, p in enumerate(unique_prompts)}
        dim = int(emb_mat.shape[1])

        store = VectorCacheStore(dim=dim, use_faiss=use_faiss)
        records: list[dict[str, Any]] = []

        for ev in events:
            t0 = time.perf_counter()
            q_vec = emb_map[ev.prompt]
            cand, sim = store.search_top1(q_vec)
            decision = self.policy.decide(
                ev.prompt,
                q_vec,
                cand,
                sim,
                query_time_s=ev.timestamp_s,
                category=ev.category,
            )
            overhead_s = time.perf_counter() - t0

            # Ground truth: reusing cand is correct iff same anchor AND gold_equivalent == 1.
            gold_equiv = 0
            if cand is not None:
                same_src = cand.source_question_id == ev.source_question_id
                gold_equiv = 1 if (same_src and ev.gold_equivalent_to_base == 1) else 0

            gold_stale = False
            if decision.accepted and cand is not None:
                ttl_s = self.policy.ttl_policy.ttl_for(cand.category)
                gold_stale = (ev.timestamp_s - cand.created_at_s) > ttl_s

            if not decision.accepted:
                answer = self.answer_fn(ev.prompt)
                store.add(
                    CacheEntry(
                        entry_id=f"e_{ev.step}",
                        prompt=ev.prompt,
                        answer=answer,
                        embedding=q_vec,
                        created_at_s=ev.timestamp_s,
                        category=ev.category,
                        source_question_id=ev.source_question_id,
                        cost_usd=self.llm_cost_per_call_usd,
                    )
                )

            # Continuous decision score for matched-error-rate frontier sweeps.
            if decision.verifier_score is not None:
                d_score = float(decision.verifier_score)
            elif decision.expired or decision.reason == "miss_volatile_bypass":
                d_score = 0.0
            else:
                d_score = float(decision.similarity)

            rec = {
                "step": ev.step,
                "prompt": ev.prompt,
                "matched_prompt": cand.prompt if cand is not None else None,
                "family": ev.family,
                "category": ev.category,
                "similarity": float(decision.similarity),
                "verifier_score": decision.verifier_score,
                "decision_score": d_score,
                "verifier_called": decision.verifier_called,
                "verifier_latency_s": float(decision.verifier_latency_s),
                "overhead_latency_s": float(overhead_s),
                "accepted": decision.accepted,
                "reason": decision.reason,
                "expired": decision.expired,
                "gold_label": int(gold_equiv),
                "gold_stale": bool(gold_stale),
                "llm_called": not decision.accepted,
            }
            records.append(rec)

        if log_path is not None:
            out = Path(log_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        n = len(records)
        hits = sum(1 for r in records if r["accepted"])
        fp_hits = sum(1 for r in records if r["accepted"] and r["gold_label"] == 0)
        stale_hits = sum(1 for r in records if r["accepted"] and r["gold_stale"])
        v_calls = sum(1 for r in records if r["verifier_called"])
        overheads = [r["overhead_latency_s"] for r in records]
        summary = {
            "n_requests": n,
            "cache_hits": hits,
            "hit_rate": hits / n,
            "false_positive_hits": fp_hits,
            "stale_hits": stale_hits,
            "stale_hit_rate": (stale_hits / hits) if hits else 0.0,
            "verifier_calls": v_calls,
            "verifier_calls_per_req": v_calls / n,
            "llm_calls": n - hits,
            "llm_cost_usd": (n - hits) * self.llm_cost_per_call_usd,
            "median_overhead_ms": float(np.median(overheads) * 1000.0),
            "p95_overhead_ms": float(np.percentile(overheads, 95) * 1000.0),
            "store_backend": store.backend_name,
        }
        return {"records": records, "summary": summary}
