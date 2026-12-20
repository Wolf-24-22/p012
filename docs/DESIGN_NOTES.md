# Design Notes

## 1. Core Architecture: Two-Stage Semantic Cache

Stage 1 retrieves the single closest cached prompt `c` using L2-normalized dense embeddings (cosine similarity via FAISS `IndexFlatIP`, or exact NumPy dot product for small caches).

Stage 2 applies a **three-band policy** controlled by two thresholds tuned **strictly on the DEV split** (`t_low < t_high`):

| Similarity Band | Action | Rationale |
|---|---|---|
| `sim < t_low` | **MISS** (call LLM) | Too dissimilar; save verifier compute. |
| `t_low <= sim < t_high` | **VERIFY** (Stage 2) | Borderline region where paraphrases and hard-negative perturbations collide. |
| `sim >= t_high` | **ACCEPT** (fast hit) | Very high confidence; avoid verifier latency. |

Additional policy modes supported for ablation:
- `no_verifier`: standard similarity-only cache (`sim >= t_low` is a hit).
- `verify_all`: run Stage 2 verifier on **every** candidate with `sim >= t_low` (measures exact cost of skipping the `t_high` fast-accept shortcut).

## 2. Verifier Pair Features (`verifier/features.py`)

For a pair of L2-normalized prompt embeddings `(u, v)` of dimension `d`, the default `"full"` feature vector is:

```
phi(u, v) = [ u, v, |u - v|, u * v, cosine(u, v) ]   # dim = 4d + 1
```

Why each term matters (for viva explanation):
- `u`, `v`: preserves asymmetric / prompt-specific cues (e.g., whether a prompt asks about a volatile topic or contains negation markers).
- `|u - v|`: element-wise absolute difference; spikes sharply on dimensions encoding negation, numbers, entities, or quantifiers.
- `u * v`: element-wise Hadamard product; captures shared semantic activations and sign flips (negative values signal opposition).
- `cosine(u, v)`: explicit global scalar similarity so the MLP does not have to re-learn the dot product.

Supported feature ablations: `symmetric` (`[(u+v)/2, |u-v|, u*v, cosine]`), `diff_only`, `concat_only`, and `cosine_only`.

## 3. Research Differentiators

### D1 (Primary): Compositional Generalization — Leave-One-Family-Out (LOFO)
- For each non-equivalent perturbation family `F` in `{negation, numeric, date_time, unit, entity_swap, quantifier, antonym}`:
  - **Train** and **Dev** contain pairs from all families *except* `F` (plus equivalence-preserving positives).
  - **Test** contains pairs from the unseen family `F` (and held-out equivalence positives).
- Connected-component grouping (`Union-Find` over `source_question_id`, QQP `qid1`/`qid2`, and normalized text) ensures no source question leaks across train/dev/test, even transitively.
- The **generalization gap** compares LOFO performance against the in-distribution random split.

### D2 (Secondary, Configurable): Time-Sensitivity & TTL
- Controlled by `ENABLE_TIME_SENSITIVITY` (`.env`) and `TimeSensitivityConfig.enabled`.
- Prompts are tagged into three categories:
  - `static` (e.g., math definitions, algorithms): long/infinite TTL, standard thresholds.
  - `slow` (e.g., library versions, tax brackets): moderate TTL (default 24h simulated), slightly stricter threshold boost.
  - `volatile` (e.g., live prices, weather, breaking news): short TTL (default 5 min simulated), strictest threshold boost or bypass cache.
- Metrics report **stale-hit rate** with and without TTL enabled.

### D3 (Supporting): Honest Latency & Energy Accounting
- Every request tracks wall-clock latency (`median`, `p95`, throughput), verifier invocations per request, and explicit `device` tag (`cpu` vs `cuda` vs `mps`).
- Cost accounting tracks **both** `cost_usd` (independent token value even on cache hits) and `billed_cost_usd` (`0.0` on cache hits). All LLM calls — **including LLM-judge baseline calls** — are included in total cost.
- Energy uses `codecarbon` when installed; otherwise falls back to a documented TDP wall-time estimate (`watts * seconds / 3600 -> kWh`) clearly labeled with `"method": "tdp_wall_time_estimate"` and its limitations (ignores idle baseline, GPU/memory power variability, and host utilization).

## 4. Known Baseline Scope Note (vCache)
- A **vCache-style per-prompt adaptive threshold baseline** is **NOT** implemented in this initial build. Do **not** claim a comparison against vCache in any report or presentation unless it is separately implemented, tested, and evaluated from files in `results/`.

## 5. Leakage & Evaluation Hygiene Invariants
1. `assert_no_leakage()` runs before training and evaluation.
2. Thresholds (`t_low`, `t_high`, `verifier_threshold`), prompts, and hyperparameters are tuned **only** on `dev`, never on `test` or `data/handwritten_pairs.jsonl`.
3. `eval/run_e2e.py` enforces that the independent answer-correctness judge (`GROQ_MODEL_E2E_EVAL`) differs from the baseline judge (`GROQ_MODEL_JUDGE`).
4. Every evaluation run writes a config snapshot containing `git_hash`, model IDs, seeds, thresholds, and dataset fingerprint.

## 6. Pre-Freeze History & Earlier Test-Split Exposure (Audit Note)
- **What happened earlier:** Before the `v3` protocol freeze (`7518452`), `data/splits.py`'s `run_difficulty_check()` tuned the plain cosine threshold on `dev` and evaluated plain-cache FPR/TPR and rule-baseline accuracy on the pre-freeze `split.test` (first on the small `40`-pair perturbation test set, where plain `BAAI/bge-small-en-v1.5` gave `35.71%` FPR and `legacy` rule baseline gave `75.00%` acc; then on the intermediate `v2` `3,063`-pair test set before QQP hard-negative mining and expanded perturbation families, where plain `BAAI/bge-small-en-v1.5` gave `4.55%` FPR and `legacy` rule baseline gave `59.71%` acc).
- **What was NOT exposed:** Zero learned verifiers (`BiEncoderVerifier`, `CrossEncoder`, `NLI`, `sim_ft`, `cross_encoder_ft`, `llm_judge`) were ever run or tuned on `split.test`, and `data/handwritten_pairs.jsonl` was never evaluated or inspected against any model.
- **Remediation applied before freeze:** `run_difficulty_check()` was restricted strictly to `DEV` (5-fold connected-component CV inside `DEV`, refusing `split_name="test"`), the scaled dataset was rebuilt from scratch with mined QQP hard negatives and harder 550/family perturbations, and all subsequent pre-test checks run exclusively on `split.dev`.
