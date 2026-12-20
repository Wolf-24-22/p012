"""Blocking LLM-judge verifier baseline via Groq.

Grounded strictly in docs/LABELING_RULE.md. Every call updates cumulative token,
cost (independent `cost_usd` and `billed_cost_usd`), and latency accounting so
the evaluation harness honestly counts judge overhead.
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

import numpy as np

from models.client import GroqClient

JUDGE_SYSTEM_PROMPT = (
    "You are a strict semantic-cache equivalence judge. "
    "Two prompts A and B are EQUIVALENT (equivalent=true) IF AND ONLY IF "
    "the exact same answer would be correct, complete, and non-misleading for both "
    "at the same point in time. Any change to negation, numbers, dates/times, units "
    "(without exact conversion), entities, quantifiers/scope, or antonyms makes them "
    "NON-EQUIVALENT (equivalent=false). Equivalent number words ('2' vs 'two'), "
    "equivalent unit conversions ('1 km' vs '1000 m'), word-order paraphrases, and "
    "meaning-preserving double negations are EQUIVALENT. "
    'Respond ONLY with JSON: {"equivalent": true|false, "confidence": 0.0-1.0, "reason": "short"}'
)


def parse_judge_response(text: str) -> tuple[bool, float]:
    """Parse JSON judge output with safe conservative fallback (non-equivalent)."""
    match = re.search(r"\{.*?\}", text, re.S)
    if match:
        try:
            obj = json.loads(match.group(0))
            eq = bool(obj.get("equivalent", False))
            conf = float(obj.get("confidence", 0.9 if eq else 0.9))
            conf = float(np.clip(conf, 0.5, 1.0))
            return eq, (conf if eq else 1.0 - conf)
        except (ValueError, TypeError):
            pass
    low = text.lower()
    if '"equivalent": true' in low or "yes" in low[:20]:
        return True, 0.75
    return False, 0.15


class LLMJudgeVerifier:
    """Blocking LLM judge calling `GroqClient` with `tier='judge'`."""

    def __init__(self, client: GroqClient, *, tier: str = "judge") -> None:
        self.client = client
        self.tier = tier
        self.calls: int = 0
        self.total_cost_usd: float = 0.0
        self.total_billed_cost_usd: float = 0.0
        self.total_latency_s: float = 0.0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0

    def reset_stats(self) -> None:
        self.calls = 0
        self.total_cost_usd = 0.0
        self.total_billed_cost_usd = 0.0
        self.total_latency_s = 0.0
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def get_stats(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "total_cost_usd": self.total_cost_usd,
            "total_billed_cost_usd": self.total_billed_cost_usd,
            "total_latency_s": self.total_latency_s,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
        }

    def predict_proba(self, prompt_a: str, prompt_b: str) -> float:
        user_prompt = f"Prompt A: {prompt_a}\nPrompt B: {prompt_b}\nAre A and B equivalent?"
        spec = self.client.config.models.get(self.tier)
        is_gpt_oss = bool(spec and spec.model_id.startswith("openai/gpt-oss-"))
        res = self.client.call_model(
            tier=self.tier,
            prompt=user_prompt,
            temperature=0.0,
            system_prompt=JUDGE_SYSTEM_PROMPT,
            max_tokens=512,
            reasoning_effort="low" if is_gpt_oss else None,
        )
        self.calls += 1
        self.total_cost_usd += float(res["cost_usd"])
        self.total_billed_cost_usd += float(res["billed_cost_usd"])
        self.total_latency_s += float(res["latency_s"])
        self.total_input_tokens += int(res["input_tokens"])
        self.total_output_tokens += int(res["output_tokens"])
        _, prob = parse_judge_response(str(res["answer"]))
        return float(prob)

    def predict_proba_batch(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        return np.array([self.predict_proba(a, b) for a, b in pairs], dtype=np.float32)
