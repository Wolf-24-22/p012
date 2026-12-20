"""Tests for models.client (no real network or API keys used)."""

from __future__ import annotations

import json

import pytest

from models.client import GroqAPIError, GroqClient, HTTPResponse, MissingAPIKeyError
from models.config import load_config


def _make_client(tmp_path, api_key="test-key", transport=None, sleep_fn=None) -> GroqClient:
    cfg = load_config()
    return GroqClient(
        cfg,
        api_key=api_key,
        cache_path=tmp_path / "cache.sqlite",
        log_path=tmp_path / "calls.jsonl",
        transport=transport,
        sleep_fn=sleep_fn,
        base_backoff_s=0.1,
    )


def test_fail_fast_missing_key(tmp_path) -> None:
    called = False

    def fake_transport(*args):
        nonlocal called
        called = True
        return HTTPResponse(status_code=200, headers={}, json_data={})

    client = _make_client(tmp_path, api_key="", transport=fake_transport)
    with pytest.raises(MissingAPIKeyError):
        client.call_model("fast", "Hello")
    assert not called


def test_cache_hit_keeps_independent_cost_and_zero_billed(tmp_path) -> None:
    calls = 0

    def fake_transport(url, headers, payload, timeout):
        nonlocal calls
        calls += 1
        return HTTPResponse(
            status_code=200,
            headers={},
            json_data={
                "choices": [{"message": {"content": "42"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            },
        )

    client = _make_client(tmp_path, transport=fake_transport)
    r1 = client.call_model("fast", "What is the answer?", temperature=0.0)
    r2 = client.call_model("fast", "What is the answer?", temperature=0.0)

    assert calls == 1
    assert r1["cached"] is False
    assert r2["cached"] is True
    assert r1["answer"] == r2["answer"] == "42"
    assert r1["cost_usd"] > 0
    # Independent cost must stay identical on cache hit; billed cost is 0.0.
    assert r2["cost_usd"] == pytest.approx(r1["cost_usd"])
    assert r1["billed_cost_usd"] == pytest.approx(r1["cost_usd"])
    assert r2["billed_cost_usd"] == 0.0

    log_lines = (tmp_path / "calls.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 2
    assert json.loads(log_lines[1])["cached"] is True


def test_retry_after_and_exponential_backoff(tmp_path) -> None:
    sleeps: list[float] = []
    attempts = 0

    def fake_transport(url, headers, payload, timeout):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return HTTPResponse(status_code=429, headers={"Retry-After": "1.5"}, text="rate limit")
        if attempts == 2:
            return HTTPResponse(status_code=503, headers={}, text="server busy")
        return HTTPResponse(
            status_code=200,
            headers={},
            json_data={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    client = _make_client(tmp_path, transport=fake_transport, sleep_fn=sleeps.append)
    res = client.call_model("fast", "retry test")
    assert res["answer"] == "ok"
    assert attempts == 3
    assert sleeps[0] == pytest.approx(1.5)
    assert sleeps[1] >= 0.2


def test_non_retryable_error_raises_immediately(tmp_path) -> None:
    def fake_transport(url, headers, payload, timeout):
        return HTTPResponse(status_code=400, headers={}, text="bad request")

    client = _make_client(tmp_path, transport=fake_transport)
    with pytest.raises(GroqAPIError):
        client.call_model("fast", "bad")
