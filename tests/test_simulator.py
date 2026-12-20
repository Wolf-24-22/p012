"""Tests for cache.simulator."""

from __future__ import annotations

from cache.policy import CachePolicy
from cache.simulator import CacheSimulator, generate_request_stream
from data.perturb import generate_perturbation_pairs
from embed.encode import HashTfidfEncoder
from models.config import PolicyConfig
from verifier.rule_baseline import RuleBaselineVerifier


def test_simulator_runs_and_logs_jsonl(tmp_path) -> None:
    pairs = generate_perturbation_pairs(seed=42)[:40]
    stream = generate_request_stream(pairs, n_requests=50, perturbation_rate=0.4, seed=42)
    assert len(stream) == 50

    sim = CacheSimulator(
        encoder=HashTfidfEncoder(dim=64),
        policy=CachePolicy(PolicyConfig(t_low=0.6, t_high=0.95), verifier=RuleBaselineVerifier()),
    )
    log_file = tmp_path / "sim.jsonl"
    out = sim.run(stream, log_path=log_file)
    assert log_file.exists()
    assert len(out["records"]) == 50
    assert out["summary"]["n_requests"] == 50
    assert 0.0 <= out["summary"]["hit_rate"] <= 1.0
