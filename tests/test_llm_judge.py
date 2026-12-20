"""Tests for verifier.llm_judge (fake Groq transport, no API key needed)."""

from __future__ import annotations

from models.client import GroqClient, HTTPResponse
from models.config import load_config
from verifier.llm_judge import LLMJudgeVerifier, parse_judge_response


def test_parse_judge_response() -> None:
    eq, prob = parse_judge_response('{"equivalent": true, "confidence": 0.95, "reason": "same"}')
    assert eq is True and prob == 0.95
    eq2, prob2 = parse_judge_response('{"equivalent": false, "confidence": 0.9, "reason": "neg"}')
    assert eq2 is False and abs(prob2 - 0.1) < 1e-6
    eq3, prob3 = parse_judge_response("malformed text")
    assert eq3 is False and prob3 < 0.5


def test_llm_judge_tracks_cost_and_calls(tmp_path) -> None:
    def fake_transport(url, headers, payload, timeout):
        return HTTPResponse(
            status_code=200,
            headers={},
            json_data={
                "choices": [{"message": {"content": '{"equivalent": false, "confidence": 0.92}'}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 20},
            },
        )

    client = GroqClient(
        load_config(),
        api_key="test-key",
        cache_path=tmp_path / "c.sqlite",
        log_path=tmp_path / "l.jsonl",
        transport=fake_transport,
    )
    judge = LLMJudgeVerifier(client)
    p = judge.predict_proba("Enable TLS", "Disable TLS")
    assert p < 0.2
    stats = judge.get_stats()
    assert stats["calls"] == 1
    assert stats["total_cost_usd"] > 0
