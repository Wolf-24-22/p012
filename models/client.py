"""Groq OpenAI-compatible client with SQLite disk cache, JSONL logging, and backoff.

Key accounting invariant (D3):
- `cost_usd` is ALWAYS the independent value of the LLM call (computed from
  input_tokens and output_tokens), even when served from the local SQLite cache.
- `billed_cost_usd` is 0.0 on disk cache hits and equals `cost_usd` on live API calls.
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests

from models.config import ModelSpec, ProjectConfig, load_config


class MissingAPIKeyError(RuntimeError):
    """Raised immediately when a live Groq call is attempted without an API key."""


class GroqAPIError(RuntimeError):
    """Raised when the Groq API fails permanently or exhausts retries."""


@dataclass
class HTTPResponse:
    """Minimal response wrapper so unit tests can inject fake HTTP transports."""

    status_code: int
    headers: dict[str, str]
    json_data: dict[str, Any] | None = None
    text: str = ""

    def json(self) -> dict[str, Any]:
        if self.json_data is not None:
            return self.json_data
        return json.loads(self.text)


TransportFn = Callable[[str, dict[str, str], dict[str, Any], float], HTTPResponse]
SleepFn = Callable[[float], None]


def _default_transport(
    url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
) -> HTTPResponse:
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    data: dict[str, Any] | None = None
    try:
        data = resp.json()
    except ValueError:
        data = None
    return HTTPResponse(
        status_code=resp.status_code,
        headers=dict(resp.headers),
        json_data=data,
        text=resp.text,
    )


def _estimate_tokens(text: str) -> int:
    """Rough token fallback when an API response omits usage fields."""
    return max(1, len(text.split()) * 4 // 3)


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        seconds = float(header_value.strip())
        return max(0.0, seconds)
    except ValueError:
        return None


class GroqClient:
    """Reusable Groq chat-completions client with SQLite caching and JSONL audit log."""

    def __init__(
        self,
        config: ProjectConfig | None = None,
        *,
        api_key: str | None = None,
        cache_path: str | Path | None = None,
        log_path: str | Path | None = None,
        max_retries: int = 5,
        timeout_s: float = 60.0,
        base_backoff_s: float = 1.0,
        transport: TransportFn | None = None,
        sleep_fn: SleepFn | None = None,
    ) -> None:
        self.config = config or load_config()
        self.api_key = (api_key if api_key is not None else self.config.groq_api_key).strip()
        self.cache_path = Path(cache_path or self.config.llm_cache_path)
        self.log_path = Path(log_path or self.config.llm_log_path)
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.base_backoff_s = base_backoff_s
        self._transport = transport or _default_transport
        self._sleep = sleep_fn or time.sleep

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_sqlite()

    def _init_sqlite(self) -> None:
        with sqlite3.connect(self.cache_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    tier TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    temperature REAL NOT NULL,
                    prompt TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _cache_key(
        self, tier: str, model_id: str, prompt: str, temperature: float, system_prompt: str
    ) -> str:
        raw = json.dumps(
            {
                "tier": tier,
                "model_id": model_id,
                "temperature": round(float(temperature), 6),
                "system_prompt": system_prompt,
                "prompt": prompt,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _lookup_cache(self, cache_key: str) -> dict[str, Any] | None:
        with sqlite3.connect(self.cache_path) as conn:
            row = conn.execute(
                """
                SELECT answer, input_tokens, output_tokens, cost_usd, model_id, tier
                FROM llm_cache WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return {
            "answer": row[0],
            "input_tokens": int(row[1]),
            "output_tokens": int(row[2]),
            "cost_usd": float(row[3]),
            "model_id": row[4],
            "tier": row[5],
        }

    def _save_cache(
        self,
        cache_key: str,
        tier: str,
        model_id: str,
        temperature: float,
        prompt: str,
        answer: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.cache_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (
                    cache_key, tier, model_id, temperature, prompt,
                    answer, input_tokens, output_tokens, cost_usd, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    tier,
                    model_id,
                    float(temperature),
                    prompt,
                    answer,
                    int(input_tokens),
                    int(output_tokens),
                    float(cost_usd),
                    ts,
                ),
            )
            conn.commit()

    def _append_log(self, record: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _get_spec(self, tier: str) -> ModelSpec:
        if tier not in self.config.models:
            valid = ", ".join(sorted(self.config.models))
            raise ValueError(f"Unknown model tier '{tier}'. Valid tiers: {valid}")
        return self.config.models[tier]

    def _require_key(self) -> None:
        placeholder_values = {"", "your_groq_api_key_here", "REPLACE_ME"}
        if self.api_key in placeholder_values:
            raise MissingAPIKeyError(
                "GROQ_API_KEY is missing or still set to a placeholder. "
                "Copy .env.example to .env and add your real Groq API key "
                "(or set GROQ_API_KEY in Colab/Kaggle Secrets)."
            )

    def call_model(
        self,
        tier: str,
        prompt: str,
        temperature: float = 0.0,
        *,
        system_prompt: str = "",
        max_tokens: int = 512,
        use_cache: bool = True,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        """Call a Groq model tier with disk caching, retry backoff, and cost accounting."""
        spec = self._get_spec(tier)
        cache_key = self._cache_key(tier, spec.model_id, prompt, temperature, system_prompt)

        t0 = time.perf_counter()
        if use_cache:
            cached = self._lookup_cache(cache_key)
            if cached is not None:
                latency_s = time.perf_counter() - t0
                # cost_usd stays the independent token cost even on cache hits!
                result = {
                    "answer": cached["answer"],
                    "input_tokens": cached["input_tokens"],
                    "output_tokens": cached["output_tokens"],
                    "cost_usd": cached["cost_usd"],
                    "billed_cost_usd": 0.0,
                    "latency_s": latency_s,
                    "cached": True,
                    "model_id": cached["model_id"],
                    "tier": tier,
                }
                self._append_log(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "cache_key": cache_key,
                        **result,
                    }
                )
                return result

        # Fail fast before making any network attempt.
        self._require_key()

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        url = f"{self.config.groq_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": spec.model_id,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort

        last_err: str = ""
        for attempt in range(self.max_retries + 1):
            resp = self._transport(url, headers, payload, self.timeout_s)
            if resp.status_code == 200:
                data = resp.json()
                choices = data.get("choices", [])
                answer = (
                    choices[0]["message"]["content"]
                    if choices and "message" in choices[0]
                    else ""
                )
                usage = data.get("usage") or {}
                in_tok = int(usage.get("prompt_tokens") or _estimate_tokens(prompt))
                out_tok = int(usage.get("completion_tokens") or _estimate_tokens(answer))
                cost_usd = spec.estimate_cost(in_tok, out_tok)
                latency_s = time.perf_counter() - t0

                if use_cache:
                    self._save_cache(
                        cache_key=cache_key,
                        tier=tier,
                        model_id=spec.model_id,
                        temperature=temperature,
                        prompt=prompt,
                        answer=answer,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        cost_usd=cost_usd,
                    )

                result = {
                    "answer": answer,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "cost_usd": cost_usd,
                    "billed_cost_usd": cost_usd,
                    "latency_s": latency_s,
                    "cached": False,
                    "model_id": spec.model_id,
                    "tier": tier,
                }
                self._append_log(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "cache_key": cache_key,
                        **result,
                    }
                )
                return result

            last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            retryable = resp.status_code == 429 or 500 <= resp.status_code < 600
            if not retryable or attempt == self.max_retries:
                raise GroqAPIError(f"Groq API call failed ({last_err})")

            retry_after = _parse_retry_after(
                resp.headers.get("Retry-After") or resp.headers.get("retry-after")
            )
            delay = (
                retry_after
                if retry_after is not None
                else self.base_backoff_s * (2**attempt) + random.uniform(0.0, 0.25)
            )
            self._sleep(delay)

        raise GroqAPIError(f"Groq API exhausted retries ({last_err})")


_DEFAULT_CLIENT: GroqClient | None = None


def call_model(
    tier: str,
    prompt: str,
    temperature: float = 0.0,
    *,
    system_prompt: str = "",
    max_tokens: int = 512,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Convenience module-level wrapper matching the shared client interface."""
    global _DEFAULT_CLIENT
    if _DEFAULT_CLIENT is None:
        _DEFAULT_CLIENT = GroqClient()
    return _DEFAULT_CLIENT.call_model(
        tier=tier,
        prompt=prompt,
        temperature=temperature,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        use_cache=use_cache,
    )
