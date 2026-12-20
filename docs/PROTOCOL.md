# Pre-Experiment Evaluation Protocol (FROZEN — v2)

> **Integrity Rule:** Every decision in this file is fixed **before** running test evaluations.
> The SHA-256 hash of this file (`protocol_sha256`) is automatically recorded inside every
> `snapshot_config()` output, training manifest, and evaluation JSON under `results/`.
> Any modification to this file changes `protocol_sha256` and invalidates resume keys.

---

## 1. Operational Labeling Rule

Two prompts `A` and `B` are **EQUIVALENT (`label = 1`)** *if and only if* the **same response**
would be correct, complete, and non-misleading for both at the same point in time.
Everything else is **NON-EQUIVALENT (`label = 0`)**.
See [LABELING_RULE.md](LABELING_RULE.md) for worked examples across all perturbation and rewrite families.

---

## 2. Dataset Scale, Construction & Leakage-Free Splits

1. **Minimum Scale (`--scaled`):**
   - **Train:** `>= 10,000` pairs
   - **Dev:** `>= 2,000` pairs
   - **Test:** `>= 2,000` pairs
   - Built from **QQP** + **PAWS** + controlled & corpus-derived **perturbation families**.
   - Every split reports exact `total`, `positive`, `negative`, `by_source`, and `by_family` counts.
   - **Small-sample guard:** Per-family rates are **suppressed** (`suppressed=True`, `None`) whenever `n < 50`.
2. **Connected-Component Grouping:** Union-Find groups all pairs sharing `source_question_id`,
   QQP duplicate IDs `(qid_a, qid_b)` (deterministic text-hash IDs when GLUE omits raw QIDs),
   or identical normalized prompt text (`prompt_a`, `prompt_b`).
3. **In-Distribution Split:** 70% train / 15% dev / 15% test over whole connected components.
4. **D1 Leave-One-Family-Out (LOFO) Splits:** 7 folds (one per non-equivalent family `F`).
5. **Leakage Guard:** `assert_no_leakage(train, dev, test, heldout=handwritten, heldout_family=...)`
   must pass before every training and evaluation run.

---

## 3. Uniform DEV Threshold Rule & Infeasible Budget Handling

- **Never** tune thresholds, prompts, or hyperparameters on `test` or `data/handwritten_pairs.jsonl`.
- **No hard-coded default threshold anywhere.** Candidate thresholds cover the exact DEV score
  quantiles plus a 201-point linear grid over `[min(dev), max(dev) + 1e-6]`.
- **Feasible budget (`dev FPR <= fp_budget`):** pick maximum `(TPR, hit_rate, -FPR, threshold)`.
- **Infeasible budget (no candidate satisfies `fp_budget`):** pick the **strictest achievable
  threshold** (minimum `FPR`, then maximum `TPR`, then maximum `threshold`) and set
  `budget_infeasible = true` in the output.
- This **exact same rule** applies uniformly to every single system (`sim_ots`, `sim_ft`,
  `rule_verified`, `nli_verified`, `llm_judge_verified`, `cross_encoder_ots`, `cross_encoder_ft`,
  `bi_encoder_borderline`, `bi_encoder_verify_all`).

---

## 4. Primary Metric: Matched-Error-Rate Frontier

- Sweep thresholds for every system to report **hit rate vs. error rate** across the full curve.
- Report hit rate and TPR at **1%, 2%, and 5%** error budgets (`at_1pct`, `at_2pct`, `at_5pct`)
  using the same feasible/infeasible rule above.
- Report **gap to the static-threshold frontier** (`sim_ots` for pairs; `sim_only_no_ttl` for stream)
  with **paired bootstrap 95% confidence intervals** (`paired_bootstrap_95`).

---

## 5. Required Baselines (10 Named Systems)

1. `no_cache`
2. `sim_ots` (off-the-shelf `BAAI/bge-small-en-v1.5`)
3. `sim_ft` (contrastive hard-negative fine-tuned `BAAI/bge-small-en-v1.5`)
4. `rule_verified` (linguistic rule guard)
5. `nli_verified` (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, dynamic `id2label`)
6. `llm_judge_verified` (blocking Groq LLM judge, all judge costs counted)
7. `cross_encoder_ots` (`cross-encoder/ms-marco-MiniLM-L-6-v2` off-the-shelf)
8. `cross_encoder_ft` (`cross-encoder/ms-marco-MiniLM-L-6-v2` fine-tuned on training pairs)
9. `bi_encoder_borderline` (proposed 2-stage verifier, borderline band only)
10. `bi_encoder_verify_all` (proposed 2-stage verifier, verify every candidate >= `t_low`)

---

## 6. Seeds, Dual CIs, Audit & Reproducibility

- **3 fixed seeds:** `(42, 1337, 2026)`. Report BOTH `across_seeds_t_interval` and
  `pooled_pairs_wilson_95` clearly labeled.
- **Blind Audit Sheet:** Exported via `data.handwritten export-blind --include-public` combining
  hand-written held-out pairs **plus 100 QQP/PAWS-derived pairs** with `label`, `family`, and
  `source` strictly hidden. Score raw agreement, Cohen's kappa, and per-source label noise via
  `data.handwritten score-agreement`. Freeze `data/handwritten_pairs.jsonl` before final test runs.
- **Git Guard:** Every real (non-`--dry-run`) run fails loudly (`UncommittedGitError`) if
  `git_hash == "uncommitted"`.
- **Resumability:** Every long job (embedding fine-tune, cross-encoder fine-tune, bi-encoder
  verifier, LOFO folds, ablations, per-seed pair eval) resumes per `(fold, seed)`.
