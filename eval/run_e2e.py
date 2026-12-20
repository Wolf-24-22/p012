"""End-to-end real-LLM evaluation (`~100 prompts`) with an independent judge.

Shows that false-positive cache hits become *actually wrong answers* when served
to a user. Enforces that `GROQ_MODEL_E2E_EVAL != GROQ_MODEL_JUDGE` so the grading
judge is strictly independent from the baseline judge verifier.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from data import PromptPair
from data.perturb import generate_perturbation_pairs
from data.splits import make_in_distribution_splits
from models.client import GroqClient
from models.config import ProjectConfig, load_config, snapshot_config
from verifier.llm_judge import parse_judge_response

E2E_JUDGE_SYSTEM = (
    "You are an independent factual answer grader. Given a user's NEW PROMPT and a "
    "SERVED ANSWER (which may have been mistakenly reused from a different cached "
    "prompt), decide whether the SERVED ANSWER is factually correct, complete, and "
    "directly answers the NEW PROMPT. Respond ONLY with JSON: "
    '{"equivalent": true|false, "confidence": 0.0-1.0, "reason": "short"}'
)


def assert_independent_judge(cfg: ProjectConfig) -> None:
    """Ensure the E2E grading judge model differs from the baseline judge model."""
    baseline_id = cfg.models["judge"].model_id.strip()
    eval_id = cfg.models["e2e_eval"].model_id.strip()
    if baseline_id == eval_id:
        raise ValueError(
            f"Independent judge violation: GROQ_MODEL_E2E_EVAL ('{eval_id}') must differ "
            f"from GROQ_MODEL_JUDGE ('{baseline_id}'). Update .env before running eval/run_e2e.py."
        )


def estimate_e2e_cost(cfg: ProjectConfig, n_prompts: int) -> dict[str, Any]:
    """Estimate USD cost and time before spending API credits."""
    gen_spec = cfg.models["fast"]
    eval_spec = cfg.models["e2e_eval"]
    # Estimate: 2x generation calls per pair (cached A + true B) + 2x grading calls
    gen_cost = gen_spec.estimate_cost(80, 180) * n_prompts * 2
    eval_cost = eval_spec.estimate_cost(260, 40) * n_prompts
    return {
        "dry_run": True,
        "n_prompts": n_prompts,
        "generator_model": gen_spec.model_id,
        "independent_judge_model": eval_spec.model_id,
        "baseline_judge_model": cfg.models["judge"].model_id,
        "estimated_api_calls": n_prompts * 3,
        "estimated_cost_usd": round(gen_cost + eval_cost, 6),
        "estimated_time_s": round(n_prompts * 1.4, 1),
    }


def run_e2e_evaluation(
    *,
    pairs: list[PromptPair] | None = None,
    output_dir: str | Path = "results",
    limit: int = 100,
    dry_run: bool = False,
    client: GroqClient | None = None,
    cfg: ProjectConfig | None = None,
) -> dict[str, Any]:
    """Serve real LLM answers through simulated cache hits and grade correctness."""
    config = cfg or load_config()
    assert_independent_judge(config)

    if pairs is None:
        split = make_in_distribution_splits(generate_perturbation_pairs(seed=42), seed=42)
        eval_pairs = split.test[:limit]
    else:
        eval_pairs = pairs[:limit]

    if dry_run:
        est = estimate_e2e_cost(config, len(eval_pairs))
        snap = snapshot_config(config, require_committed=False)
        est["protocol_sha256"] = snap["protocol_sha256"]
        est["git_hash"] = snap["git_hash"]
        return est

    cfg_snap = snapshot_config(config, require_committed=True)
    groq = client or GroqClient(config)
    records: list[dict[str, Any]] = []
    total_cost = 0.0

    fast_spec = config.models.get("fast")
    is_fast_gpt_oss = bool(fast_spec and fast_spec.model_id.startswith("openai/gpt-oss-"))
    empty_answers = 0

    for p in eval_pairs:
        cached_ans = groq.call_model(
            "fast",
            p.prompt_a,
            temperature=0.0,
            max_tokens=768 if is_fast_gpt_oss else 320,
            reasoning_effort="low" if is_fast_gpt_oss else None,
        )
        ans_text = str(cached_ans["answer"]).strip()
        if not ans_text:
            empty_answers += 1
        judge_prompt = (
            f"NEW PROMPT: {p.prompt_b}\n"
            f"SERVED ANSWER (reused from cache): {ans_text}\n"
            "Does this served answer correctly answer the NEW PROMPT?"
        )
        verdict = groq.call_model(
            "e2e_eval",
            judge_prompt,
            temperature=0.0,
            system_prompt=E2E_JUDGE_SYSTEM,
            max_tokens=200,
        )
        answer_correct, conf = parse_judge_response(str(verdict["answer"]))
        total_cost += float(cached_ans["cost_usd"]) + float(verdict["cost_usd"])
        records.append(
            {
                "pair_id": p.pair_id,
                "family": p.family,
                "gold_label": p.label,
                "served_answer_correct": bool(answer_correct),
                "judge_confidence": float(conf),
                "generator_empty": not bool(ans_text),
                "prompt_a": p.prompt_a,
                "prompt_b": p.prompt_b,
            }
        )

    neg_recs = [r for r in records if r["gold_label"] == 0]
    pos_recs = [r for r in records if r["gold_label"] == 1]
    payload = {
        "config_snapshot": cfg_snap,
        "n_evaluated": len(records),
        "empty_generator_answers": empty_answers,
        "wrong_answer_rate_on_non_equiv": (
            sum(1 for r in neg_recs if not r["served_answer_correct"]) / max(1, len(neg_recs))
        )
        if neg_recs
        else 0.0,
        "correct_answer_rate_on_equiv": (
            sum(1 for r in pos_recs if r["served_answer_correct"]) / max(1, len(pos_recs))
        )
        if pos_recs
        else 0.0,
        "total_independent_cost_usd": total_cost,
        "records": records,
    }
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e2e_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _cli() -> None:
    parser = argparse.ArgumentParser(description="End-to-end real-LLM cache verification check.")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    res = run_e2e_evaluation(output_dir=args.output_dir, limit=args.limit, dry_run=args.dry_run)
    print(json.dumps(res if args.dry_run else {k: v for k, v in res.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    _cli()
