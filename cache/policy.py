"""Three-band semantic cache policy (Stage 1 retrieval + Stage 2 verification).

Policy bands (thresholds tuned strictly on DEV, never on test/handwritten):
  - sim < t_low            -> MISS             (too dissimilar; call LLM directly)
  - t_low <= sim < t_high  -> VERIFY           (borderline band; run Stage-2 verifier)
  - sim >= t_high          -> FAST_ACCEPT      (very high confidence; skip verifier)

Supported modes for ablation:
  - "no_verifier" : accepts any candidate with sim >= t_low (similarity-only baseline)
  - "borderline"  : verifies only when t_low <= sim < t_high (proposed 2-stage policy)
  - "verify_all"  : verifies every candidate with sim >= t_low (no fast-accept shortcut)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from cache.store import CacheEntry
from cache.ttl import TTLPolicy
from models.config import PolicyConfig, TimeSensitivityConfig


@dataclass(frozen=True)
class CacheDecision:
    """Structured audit record for a single cache policy decision."""

    accepted: bool
    reason: str  # "empty" | "miss_low_sim" | "miss_ttl_expired" | "miss_volatile_bypass" |
                 # "hit_fast_accept" | "hit_verified" | "rejected_by_verifier" | "hit_sim_only"
    similarity: float
    verifier_score: float | None
    verifier_called: bool
    verifier_latency_s: float
    category: str
    t_low_effective: float
    t_high_effective: float
    expired: bool


class CachePolicy:
    """Applies the 3-band similarity + verifier decision rule with optional D2 TTL."""

    def __init__(
        self,
        policy_config: PolicyConfig | None = None,
        *,
        verifier: Any | None = None,
        ttl_policy: TTLPolicy | None = None,
    ) -> None:
        self.cfg = policy_config or PolicyConfig()
        if self.cfg.mode not in {"no_verifier", "borderline", "verify_all"}:
            raise ValueError(f"Unknown policy mode: {self.cfg.mode!r}")
        self.verifier = verifier
        self.ttl_policy = ttl_policy or TTLPolicy(TimeSensitivityConfig(enabled=False))

    def decide(
        self,
        query_prompt: str,
        query_vec: np.ndarray,
        candidate: CacheEntry | None,
        similarity: float,
        *,
        query_time_s: float = 0.0,
        category: str | None = None,
    ) -> CacheDecision:
        """Decide whether to serve `candidate` from cache or treat as a cache miss."""
        cat = category or (candidate.category if candidate is not None else "static")
        boost = self.ttl_policy.threshold_boost(cat)
        t_low_eff = min(1.0, self.cfg.t_low + boost)
        t_high_eff = min(1.0, max(t_low_eff, self.cfg.t_high + boost))

        if candidate is None:
            return CacheDecision(
                accepted=False,
                reason="empty",
                similarity=similarity,
                verifier_score=None,
                verifier_called=False,
                verifier_latency_s=0.0,
                category=cat,
                t_low_effective=t_low_eff,
                t_high_effective=t_high_eff,
                expired=False,
            )

        if self.ttl_policy.should_bypass(cat):
            return CacheDecision(
                accepted=False,
                reason="miss_volatile_bypass",
                similarity=similarity,
                verifier_score=None,
                verifier_called=False,
                verifier_latency_s=0.0,
                category=cat,
                t_low_effective=t_low_eff,
                t_high_effective=t_high_eff,
                expired=False,
            )

        # Band 1: sim < t_low -> clear miss, never spend verifier or treat unrelated entry as expired.
        if similarity < t_low_eff:
            return CacheDecision(
                accepted=False,
                reason="miss_low_sim",
                similarity=similarity,
                verifier_score=None,
                verifier_called=False,
                verifier_latency_s=0.0,
                category=cat,
                t_low_effective=t_low_eff,
                t_high_effective=t_high_eff,
                expired=False,
            )

        # D2 TTL expiry check on the matched candidate entry (no-op when disabled).
        cand_cat = candidate.category or cat
        if self.ttl_policy.is_expired(
            category=cand_cat, cached_at_s=candidate.created_at_s, query_time_s=query_time_s
        ):
            return CacheDecision(
                accepted=False,
                reason="miss_ttl_expired",
                similarity=similarity,
                verifier_score=None,
                verifier_called=False,
                verifier_latency_s=0.0,
                category=cand_cat,
                t_low_effective=t_low_eff,
                t_high_effective=t_high_eff,
                expired=True,
            )

        # Baseline mode: similarity-only cache without Stage-2 verifier.
        if self.cfg.mode == "no_verifier" or self.verifier is None:
            return CacheDecision(
                accepted=True,
                reason="hit_sim_only",
                similarity=similarity,
                verifier_score=None,
                verifier_called=False,
                verifier_latency_s=0.0,
                category=cat,
                t_low_effective=t_low_eff,
                t_high_effective=t_high_eff,
                expired=False,
            )

        # Band 3: sim >= t_high in borderline mode -> fast accept without verification.
        if self.cfg.mode == "borderline" and similarity >= t_high_eff:
            return CacheDecision(
                accepted=True,
                reason="hit_fast_accept",
                similarity=similarity,
                verifier_score=None,
                verifier_called=False,
                verifier_latency_s=0.0,
                category=cat,
                t_low_effective=t_low_eff,
                t_high_effective=t_high_eff,
                expired=False,
            )

        # Band 2 (or verify_all): run Stage-2 verifier.
        t0 = time.perf_counter()
        if hasattr(self.verifier, "predict_proba_from_embeddings") and getattr(
            self.verifier, "feature_mode", None
        ) is not None:
            score = float(
                self.verifier.predict_proba_from_embeddings(query_vec, candidate.embedding)[0]
            )
        else:
            score = float(self.verifier.predict_proba(query_prompt, candidate.prompt))
        v_lat = time.perf_counter() - t0

        ok = score >= self.cfg.verifier_threshold
        return CacheDecision(
            accepted=ok,
            reason="hit_verified" if ok else "rejected_by_verifier",
            similarity=similarity,
            verifier_score=score,
            verifier_called=True,
            verifier_latency_s=v_lat,
            category=cat,
            t_low_effective=t_low_eff,
            t_high_effective=t_high_eff,
            expired=False,
        )
