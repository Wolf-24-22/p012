"""Tests for models.config."""

from __future__ import annotations

import pytest

from models.config import (
    ModelSpec,
    UncommittedGitError,
    compute_fingerprint,
    get_git_hash,
    get_protocol_hash,
    load_config,
    require_git_commit,
    snapshot_config,
)


def test_model_spec_cost_calculation() -> None:
    spec = ModelSpec(tier="fast", model_id="m", price_in_per_1m=0.10, price_out_per_1m=0.20)
    cost = spec.estimate_cost(input_tokens=1000, output_tokens=500)
    assert abs(cost - 0.0002) < 1e-12


def test_load_config_reads_env_file(tmp_path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GROQ_MODEL_FAST=custom-fast\nENABLE_TIME_SENSITIVITY=false\nGROQ_PRICE_FAST_IN=0.25\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GROQ_MODEL_FAST", raising=False)
    monkeypatch.delenv("ENABLE_TIME_SENSITIVITY", raising=False)
    monkeypatch.delenv("GROQ_PRICE_FAST_IN", raising=False)

    cfg = load_config(env_file)
    assert cfg.models["fast"].model_id == "custom-fast"
    assert cfg.models["fast"].price_in_per_1m == 0.25
    assert cfg.time_sensitivity.enabled is False


def test_snapshot_config_redacts_api_key_and_records_protocol_hash() -> None:
    cfg = load_config()
    snap = snapshot_config(cfg, extra={"run_id": "test"})
    assert "groq_api_key" not in snap
    assert "config_fingerprint" in snap
    assert "git_hash" in snap
    assert "git_dirty" in snap
    assert snap["protocol_sha256"] == get_protocol_hash()
    assert len(snap["protocol_sha256"]) == 64
    assert isinstance(get_git_hash(), str)


def test_require_git_commit_raises_when_uncommitted(tmp_path) -> None:
    with pytest.raises(UncommittedGitError):
        require_git_commit(cwd=tmp_path)


def test_fingerprint_deterministic() -> None:
    a = compute_fingerprint({"x": 1, "y": [2, 3]})
    b = compute_fingerprint({"y": [2, 3], "x": 1})
    c = compute_fingerprint({"x": 2, "y": [2, 3]})
    assert a == b
    assert a != c
