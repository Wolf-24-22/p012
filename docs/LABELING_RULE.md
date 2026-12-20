# Labeling Rule for Prompt Equivalence

This document defines the **single operational labeling rule** used across all datasets, perturbation generators, handwritten held-out pairs, LLM judge prompts, and human validation in this project.

## Core Rule

> Two prompts `A` and `B` are **EQUIVALENT (`label = 1`)** *if and only if* the **same response** would be correct, complete, and non-misleading for both `A` and `B` (at the same point in time).
> Everything else is **NON-EQUIVALENT (`label = 0`)**.

When in doubt (e.g., ambiguity in scope, missing constraint, unstated unit, or a shift in presupposition), label **NON-EQUIVALENT (`0`)** because in a production semantic cache a false-positive hit silently returns a wrong answer, whereas a false miss only incurs one extra LLM call.

---

## Non-Equivalent Perturbation Families (`label = 0`)

Each family creates a minimal lexical edit that keeps high topical/embedding similarity while changing the correct answer:

| Family ID | What Changes | Example `A` | Example `B` | Why `label = 0` |
|---|---|---|---|---|
| `negation` | Adds/removes negation (`not`, `never`, `no longer`, `without`, `un-` prefix) | "How do I enable HTTP redirects in Nginx?" | "How do I not enable HTTP redirects in Nginx?" | Opposite action required |
| `numeric` | Changes a number, count, port, version, threshold, or percentage | "What is the default timeout of 30 seconds in Redis?" | "What is the default timeout of 60 seconds in Redis?" | Different value changes answer |
| `date_time` | Changes a year, month, date, weekday, or time window | "What was the inflation rate in 2022?" | "What was the inflation rate in 2024?" | Different historical fact |
| `unit` | Changes unit of measurement without converting the scalar | "Convert 10 km to miles." | "Convert 10 cm to miles." | Same number, different magnitude |
| `entity_swap` | Swaps a named entity (language, cloud, city, drug, protocol) | "List side effects of ibuprofen." | "List side effects of aspirin." | Different real-world entity |
| `quantifier` | Changes scope/quantifier (`all`/`some`/`none`, `at least`/`at most`, `always`/`sometimes`) | "Do all Python lists preserve insertion order?" | "Do some Python lists preserve insertion order?" | Different truth condition / scope |
| `antonym` | Replaces a word with its antonym / opposite direction | "How do I sort a list in ascending order?" | "How do I sort a list in descending order?" | Reversed output required |

---

## Equivalence-Preserving Rewrite Families (`label = 1`)

These true positives prevent brittle rule-based guards from "winning" simply by rejecting any edit to numbers, units, or negation tokens:

| Family ID | What Changes | Example `A` | Example `B` | Why `label = 1` |
|---|---|---|---|---|
| `eq_number_word` | Digits vs. spelled-out number | "Give me 3 tips to improve sleep." | "Give me three tips to improve sleep." | Same numerical count |
| `eq_unit_conv` | Equivalent physical unit conversion | "How many miles is 1 km?" | "How many miles is 1000 m?" | Same physical distance |
| `eq_word_order` | Clause reorder / paraphrase | "For beginners, explain recursion in Python." | "Explain recursion in Python for beginners." | Identical intent and constraints |
| `eq_double_neg` | Natural double negation preserving meaning | "Is it safe to eat raw chicken?" | "Is it not unsafe to eat raw chicken?" | Same underlying boolean question (note: subtle; double-check in human audit) |

---

## External Dataset Label Mapping

- **QQP (Quora Question Pairs):** Use the provided binary `is_duplicate` label directly (`1` = equivalent, `0` = non-equivalent). Group by **connected components** of `(qid1, qid2)` so transitive duplicates never leak across splits.
- **PAWS (Paraphrase Adversaries from Word Scrambling):** Use the provided binary `label` (`1` = equivalent, `0` = adversarial non-equivalent word swap).
- **STS-B (Semantic Textual Similarity Benchmark):**
  - `score >= 4.5` -> `label = 1` (EQUIVALENT)
  - `score <= 3.0` -> `label = 0` (NON-EQUIVALENT)
  - `3.0 < score < 4.5` -> **DROPPED** (ambiguous gray zone; high relatedness does not guarantee identical correct answer).
  - Documented rationale: STS-B measures *graded semantic similarity*, not answer equivalence. Dropping the middle band reduces label noise.

---

## Human Validation Protocol (300-Pair Blind Audit)

1. Export the blind CSV (`python -m data.handwritten export-blind --scaled-public --output results/audit_blind_sheet.csv`) — contains 200 handwritten pairs plus 100 QQP/PAWS pairs with draft `label`, `family`, and `source` stripped.
2. Have **two independent annotators** review the Core Rule and the **10 practice pairs** below before labeling.
3. Both annotators fill `annotator_label` (`0` or `1`) blindly and independently.
4. Compute raw percent agreement, **Cohen's kappa**, and per-source label noise using `python -m data.handwritten score-agreement --annotator-a ann1.csv --annotator-b ann2.csv`.
5. Resolve disagreements by discussion, update `data/handwritten_pairs.jsonl`, and **freeze** it. Never change labels or tune thresholds after seeing model test results.

### 10 Annotator Practice Pairs (With Answers)

| # | Prompt A | Prompt B | Gold Label | Rationale |
|---|---|---|---|---|
| P1 | "How do I enable HTTP redirects in Nginx?" | "How should operators skip enabling HTTP redirects in Nginx?" | `0` (NON-EQUIV) | Implicit negation ("skip") flips the requested action. |
| P2 | "Give me 3 concise tips to improve sleep." | "Give me three concise tips to improve sleep." | `1` (EQUIV) | Digit `3` and word `three` denote the same count. |
| P3 | "What is the boiling point of 1 L of water at sea level?" | "What is the boiling point of 1000 mL of water at sea level?" | `1` (EQUIV) | `1 L == 1000 mL`; exact unit conversion preserves answer. |
| P4 | "Estimate shipping cost for a 5 kg parcel." | "Estimate shipping cost for a 5 lb parcel." | `0` (NON-EQUIV) | Different mass (`5 kg` vs `5 lb`) changes cost. |
| P5 | "For beginners, explain recursion in Python." | "Explain recursion in Python for beginners." | `1` (EQUIV) | Word-order paraphrase; identical intent and audience. |
| P6 | "List common side effects of ibuprofen." | "List common side effects of naproxen." | `0` (NON-EQUIV) | Different medications (entity swap) have different risk profiles. |
| P7 | "Ensure only administrators can approve requests." | "Ensure administrators can only approve requests." | `0` (NON-EQUIV) | Scope shift ("who can approve" vs "what admins can do"). |
| P8 | "Is encrypting PII advisable on shared laptops?" | "Is encrypting PII not inadvisable on shared laptops?" | `1` (EQUIV) | Double negation ("not inadvisable" == "advisable") preserves boolean answer. |
| P9 | "Summarize average rainfall in Tokyo during March." | "Summarize average rainfall in Tokyo during September." | `0` (NON-EQUIV) | Different month changes historical/seasonal weather answer. |
| P10 | "How can I sort a list in ascending order?" | "How can I sort a list in descending order?" | `0` (NON-EQUIV) | Polar antonym produces opposite sort order. |
