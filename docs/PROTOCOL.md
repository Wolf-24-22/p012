# Pre-Experiment Evaluation Protocol (FROZEN — v4, UPDATED FREEZE POINT)

> **Freeze Rule:** Because strengthening `rule_verified` changed the computed `template-trivial`
> family list and headline LOFO family set, this commit is the updated **protocol freeze point**.
> After the first test run, **no further edits** may be made to this file, to
> `data/handwritten_pairs.jsonl` (post-audit), or to any threshold-selection rule.
> Every config snapshot, training manifest, and evaluation JSON records `git_hash` and `protocol_sha256`.

---

## 1. Operational Labeling Rule

Two prompts `A` and `B` are **EQUIVALENT (`label = 1`)** *if and only if* the **same response**
would be correct, complete, and non-misleading for both at the same point in time.
Everything else is **NON-EQUIVALENT (`label = 0`)**.
See [LABELING_RULE.md](LABELING_RULE.md) for worked examples.

---

## 2. Final Dataset Definition (`--scaled`)

1. **Sources & Hard-Negative Mining:**
   - **QQP (`nyu-mll/glue`, 16,000 raw train rows):** duplicate questions linked into connected
     components via deterministic normalized-text hash IDs (`qid_a`, `qid_b`).
     Random QQP negatives are **replaced** by **mined hard negatives** computed **strictly within
     each split** (post-splitting, zero cross-split leakage): nearest non-duplicate neighbor in a
     *different* connected component with **`0.80 < cosine < 0.999`** under off-the-shelf
     `BAAI/bge-small-en-v1.5`. Original low-cosine negatives (`cosine <= 0.80`) are moved into a
     separate, explicitly labeled **`qqp_easy_neg`** slice.
   - **PAWS (`google-research-datasets/paws`, `labeled_final`, 6,000 raw train rows):** adversarial
     word-swap negatives vs. paraphrases.
   - **Perturbation Families (all 11 families, `target_per_family = 550`):**
     includes implicit/lexical negation, approximate/qualitative/ordinal numeric shifts,
     lowercase similar-entity swaps, scope shifts, everyday & SI unit mismatches, and `eq_unit_conv`.
2. **Minimum Scale Guarantees (enforced by `build_scaled_dataset()`):**
   - Overall: `train >= 10,000`, `dev >= 2,000`, `test >= 2,000` (verified: `train=21,068`, `dev=3,774`, `test=3,840`).
   - Per perturbation family (all 11 families): `train >= 200`, `dev >= 50`, `test >= 50`.
   - Separate `qqp_easy_neg` slice: `train=4,458`, `dev=956`, `test=983`.
   - Small-sample guard: per-family rates are **suppressed** (`suppressed=True`, `None`) whenever `n < 50`.
3. **Leakage-Free Splitting & Guard:**
   - Union-Find connected components across `source_question_id`, QQP `(qid_a, qid_b)`, and normalized texts.
   - 70% train / 15% dev / 15% test over whole components; `assert_no_leakage()` runs after mining.

---

## 3. Strengthened `rule_verified`, DEV-Only Difficulty Check & `"template-trivial"` LOFO Exclusion

- **Strengthened `rule_verified` (`RuleBaselineVerifier(mode="strict")`):**
  Lowercases both prompts, normalizes spelled-out numbers to canonical digits, preserves all
  negation cues and quantifiers, strips standard stopwords, and compares **content-word SETS**
  (order-invariant), rejecting any unmatched content word, number, or negation cue.
- `data.splits.run_difficulty_check()` runs **strictly on `DEV`** using **5-fold connected-component-grouped
  CV inside DEV**. It **refuses** any split named `"test"`, `"handwritten"`, or `"heldout"`.
- Any family whose strengthened rule-baseline accuracy exceeds **95%** on DEV (`n >= 50`) is
  flagged **`"template_trivial": true`** and **excluded from the headline D1 LOFO generalization claim**
  (all 7 LOFO folds are still trained and reported transparently alongside the headline set).
- Verified pre-freeze DEV check (`BAAI/bge-small-en-v1.5`, `fp_budget=5%`):
  - Plain cache: `FPR=5.03%`, `TPR=15.73%` (median OOF threshold `0.9942`).
  - Old rule baseline (`legacy`): `acc=54.50%`, `FPR=46.95%`, `TPR=56.47%`.
  - New rule baseline (`strict`): `acc=61.37%`, `FPR=10.43%`, `TPR=23.38%` (`9.10%` TPR on `qqp_paraphrase`, `61.06%` acc on `paws_adversarial_swap`).
  - Template-trivial families (`new_rule > 95%` on DEV):
    `antonym`, `date_time`, `entity_swap`, `eq_word_order`, `negation`, `numeric`, `qqp_hard_negative`, `unit`.
  - **Updated headline LOFO family (non-trivial under strict content-word sets):** `['quantifier']`.

---

## 4. Uniform DEV Threshold Rule & Infeasible Budget Handling

- **Never** tune thresholds, prompts, or hyperparameters on `test` or `data/handwritten_pairs.jsonl`.
- **No hard-coded default threshold anywhere.** Candidate thresholds cover exact DEV score quantiles
  plus a 201-point linear grid over `[min(dev), max(dev) + 1e-6]`.
- **Feasible budget (`dev FPR <= fp_budget`):** pick max `(TPR, hit_rate, -FPR, threshold)`.
- **Infeasible budget:** pick the **strictest achievable threshold** (min `FPR`, then max `TPR`,
  then max `threshold`) and set `budget_infeasible = true`. Applied identically to all systems.

---

## 5. Primary Metric, Baselines, Seeds & Dual CIs

- **Primary metric:** matched-error-rate frontier (hit rate vs. error rate; operating points at
  **1%, 2%, and 5%** error) + gap vs. static-threshold frontier (`sim_ots` for pairs; `sim_only_no_ttl`
  for stream) with **paired bootstrap 95% CIs**.
- **10 named systems:** `no_cache`, `sim_ots`, `sim_ft`, `rule_verified`, `nli_verified`,
  `llm_judge_verified`, `cross_encoder_ots`, `cross_encoder_ft`, `bi_encoder_borderline`,
  `bi_encoder_verify_all`.
- **3 fixed seeds:** `(42, 1337, 2026)`. Report each seed separately + sample `std`, AND report BOTH
  `across_seeds_t_interval` and `pooled_pairs_wilson_95` clearly labeled.

---

## 6. Blind Human Audit (Post-Freeze)

- Exported **after** the freeze commit via `data.handwritten export-blind --scaled-public`,
  combining handwritten pairs + **100 QQP/PAWS pairs from the final scaled dataset**
  with `label`, `family`, and `source` strictly hidden.
- Two independent annotators label blind using `LABELING_RULE.md` + 10 practice pairs.
- Raw agreement, Cohen's kappa, and per-source label-noise rates are computed via
  `data.handwritten score-agreement`, disagreements resolved by discussion, and `handwritten_pairs.jsonl`
  frozen before test evaluation.

---

## 7. Reproducibility & Resumability Guards

- Real (non-`--dry-run`) runs fail loudly (`UncommittedGitError`) if `git_hash == "uncommitted"`.
- Every long job resumes per `(fold, seed)` keyed by `job_fingerprint` + `protocol_sha256`.
- `eval/run_e2e.py` enforces `GROQ_MODEL_E2E_EVAL != GROQ_MODEL_JUDGE`.
