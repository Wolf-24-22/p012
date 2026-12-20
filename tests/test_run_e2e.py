"""Tests for eval.run_e2e (independent judge enforcement + fake Groq transport)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from data import PromptPair
from eval.run_e2e import assert_independent_judge, run_e2e_evaluation
from models.client import GroqClient, HTTPResponse
from models.config import ModelSpec, load_config


def test_assert_independent_judge_rejects_same_model() -> None:
    cfg = load_config()
    bad_models = dict(cfg.models)
    bad_models["e2e_eval"] = ModelSpec("e2e_eval", cfg.models["judge"].model_id, 0.05, 0.08)
    bad_cfg = replace(cfg, models=bad_models)
    with pytest.raises(ValueError, match="Independent judge violation"):
        assert_independent_judge(bad_cfg)


def test_run_e2e_with_fake_client(tmp_path) -> None:
    cfg = load_config()

    def fake_transport(url, headers, payload, timeout):
        content = (
            '{"equivalent": false, "confidence": 0.9}'
            if payload["model"] == cfg.models["e2e_eval"].model_id
            else "Sample answer."
        )
        return HTTPResponse(
            status_code=200,
            headers={},
            json_data={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            },
        )

    client = GroqClient(
        cfg,
        api_key="test-key",
        cache_path=tmp_path / "c.sqlite",
        log_path=tmp_path / "l.jsonl",
        transport=fake_transport,
    )
    pairs = [PromptPair("p1", "Enable SSL", "Disable SSL", 0, "perturb", "negation", "s1")]
    res = run_e2e_evaluation(pairs=pairs, output_dir=tmp_path, limit=1, client=client, cfg=cfg)
    assert res["n_evaluated"] == 1
    assert res["wrong_answer_rate_on_non_equiv"] == 1.0
