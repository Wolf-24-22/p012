# Pre-Experiment Evaluation Protocol (FROZEN)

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

## 2. Dataset Construction & Leakage-Free Splits

1. **Sources:**
   - Controlled perturbation dataset (`data/perturb.py`): 7 non-equivalent hard-negative families
     (`negation`, `numeric`, `date_time`, `unit`, `entity_swap`, `quantifier`, `antonym`) and
     4 equivalence-preserving rewrite families (`eq_number_word`, `eq_unit_conv`, `eq_word_order`, `eq_double_neg`).
   - Public benchmarks (via `--qqp-path` / `--paws-path` / `--stsb-path` or `--use-hf`):
     - **QQP:** binary `is_duplicate`; linked transitively via `(qid1, qid2)`.
     - **PAWS:** binary `label` (adversarial word swaps vs paraphrases).
     - **STS-B:** `score >= 4.5 -> 1`, `score <= 3.0 -> 0`, `(3.0, 4.5)` **dropped**.
   - Held-out hand-written set (`data/handwritten_pairs.jsonl`, >= 200 pairs).
2. **Connected-Component Grouping:** Union-Find groups all pairs sharing `source_question_id`,
   QQP duplicate IDs `(qid_a, qid_b)`, or identical normalized prompt text (`prompt_a`, `prompt_b`).
3. **In-Distribution Split:** 70% train / 15% dev / 15% test over whole connected components.
4. **D1 Leave-One-Family-Out (LOFO) Splits:** 7 folds (one per non-equivalent family `F`).
   - Train and dev exclude ALL pairs from `F` and ALL components touching `F`.
   - Test contains ALL pairs from `F` plus a deterministic 20% subset of positive components.
5. **Leakage Guard:** `assert_no_leakage(train, dev, test, heldout=handwritten, heldout_family=...)`
   must pass before every training and evaluation run.

---

## 3. Threshold Selection Rule (DEV ONLY)

- **Never** tune thresholds, prompts, or hyperparameters on `test` or on `data/handwritten_pairs.jsonl`.
  `eval/tune.py` explicitly raises `ValueError` if called on any split containing `"test"`, `"handwritten"`, or `"heldout"`.
- **Single-threshold similarity baselines (`sim_ots`, `sim_ft`):**
  Maximize **true-hit retention (TPR)** strictly on `dev` subject to a fixed false-positive budget
  (`fp_budget`, default `0.05`; primary reporting also includes hit rate at `1%` and `5%` FP budgets).
- **Three-band verified policies (`rule_verified`, `nli_verified`, `llm_judge_verified`, `cross_encoder_verified`, `bi_encoder_borderline`, `bi_encoder_verify_all`):**
  - `t_low`: 5th percentile of `dev` positive cosine similarities, clamped to `[0.35, 0.85]`.
  - `t_high`: lowest candidate in `[0.80, 0.995]` where `dev` negative rate above `t_high` is `<= 1%` (fallback `0.99`).
  - `verifier_threshold`: maximizes `dev` true-hit retention subject to `dev` overall `FPR <= fp_budget`
    (fallback to DEV F1-optimal only if the budget is infeasible).

---

## 4. Random Seeds & Confidence Interval Reporting

- **Fixed Seeds:** `3` seeds — `(42, 1337, 2026)` — used consistently across embedding fine-tuning,
  bi-encoder verifier training, LOFO folds, and pairwise evaluation.
- **Two Distinct CIs Reported (Always Clearly Labeled):**
  1. **`across_seeds_t_interval`**: Mean, sample std, and 95% Student-$t$ confidence interval across
     the 3 seeds (`df = n_seeds - 1`), capturing training/initialization variance.
  2. **`pooled_pairs_wilson_95`**: Wilson score 95% binomial confidence interval computed over the
     pooled `(tp, fp, fn, tn)` counts across all evaluated seed-pair observations, capturing finite-sample
     pair variance.
- **Paired Hypothesis Testing:** Paired McNemar test (exact binomial when discordant count `< 25`,
  Edwards continuity-corrected $\chi^2$ otherwise) comparing `bi_encoder_borderline` vs. each baseline.

---

## 5. Hand-Written Held-Out Set Freeze Rule

1. Draft pairs in `data/handwritten_pairs.jsonl` are exported via `data.handwritten export-blind`
   with **draft `label` and `family` columns strictly stripped**.
2. **Two independent annotators** label the blind sheet using `LABELING_RULE.md`.
3. Raw percent agreement and **Cohen's kappa** between the two annotators are computed and reported
   via `data.handwritten score-agreement`.
4. After adjudicating disagreements, `data/handwritten_pairs.jsonl` is **frozen and committed to git**.
   It is **never** used for training, early stopping, prompt iteration, or threshold tuning.

---

## 6. Reproducibility & Independent E2E Judge Rules

1. Every real (non-`--dry-run`) training or evaluation run **fails loudly** (`UncommittedGitError`)
   if `git_hash` is `"uncommitted"`.
2. Every long job (embedding fine-tuning, verifier training, LOFO folds, ablations, per-seed pair eval)
   is **resumable per fold and per seed** via deterministic `job_fingerprint` keys that include `protocol_sha256`.
3. In `eval/run_e2e.py`, the factual answer-correctness judge (`GROQ_MODEL_E2E_EVAL`) **must** differ
   from the baseline LLM-judge verifier (`GROQ_MODEL_JUDGE`).
4. Difficulty checks (`data/splits.py --difficulty-check`) **must** run with a real embedding model
   (e.g., `BAAI/bge-small-en-v1.5`) for valid results. Passing `--allow-mock` stamps output `"MOCK - not valid"`.
5. All LLM costs count **both** primary generation calls and LLM-judge calls, keeping independent
   `cost_usd` distinct from `billed_cost_usd` (`0.0` on SQLite disk-cache hits).
