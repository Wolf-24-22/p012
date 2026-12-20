# Related Work Matrix

> **Status:** Stub only. Fill in the `TODO` rows after reading each paper directly.
> Do **not** invent citations, DOIs, or empirical numbers.

## 1. Semantic Caching Systems

| Key | Paper / System | Venue & Year | Core Mechanism | Hard Negatives? | Verifier Stage? | Time-Sensitivity / TTL? | Energy / Latency Reported? | Gap vs. Our Work |
|---|---|---|---|---|---|---|---|---|
| TODO-1 | TODO (e.g., GPTCache) | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| TODO-2 | TODO (e.g., LangCache / fine-tuned embedding cache) | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| TODO-3 | TODO (e.g., vCache / per-prompt thresholds) | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| TODO-4 | TODO (e.g., verified / two-stage semantic cache) | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| TODO-5 | TODO (e.g., LLM-judge verified cache) | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

## 2. Hard-Negative Contrastive Learning & NLI Verification

| Key | Paper / Model | Venue & Year | Architecture / Objective | Evaluation Benchmarks | Notes / Relevance |
|---|---|---|---|---|---|
| TODO-6 | TODO (e.g., BGE embedding paper) | TODO | TODO | TODO | TODO |
| TODO-7 | TODO (e.g., DeBERTa-v3 NLI / MoritzLaurer) | TODO | TODO | TODO | TODO |
| TODO-8 | TODO (e.g., PAWS adversarial paraphrases) | TODO | TODO | TODO | TODO |
| TODO-9 | TODO (e.g., contrastive hard negatives) | TODO | TODO | TODO | TODO |

## 3. Energy & Carbon Accounting for ML Inference

| Key | Tool / Paper | Venue & Year | Measurement Method | Key Limitations |
|---|---|---|---|---|
| TODO-10 | TODO (e.g., CodeCarbon) | TODO | TODO | TODO |

## 4. Positioning of Our Differentiators

- **D1 (Primary) — Compositional Generalization:** TODO — verify against papers above whether leave-one-perturbation-family-out (LOFO) evaluation is reported.
- **D2 (Secondary, optional) — Time-Sensitivity:** TODO — verify how existing caches handle stale-hit rate and category-based TTL/thresholds.
- **D3 (Supporting) — Honest Latency & Energy Accounting:** TODO — compare per-request accounting methodology (CPU vs. GPU, including judge calls).
