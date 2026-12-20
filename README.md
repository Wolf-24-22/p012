# Contrastive Hard-Negative Semantic Caching for High-Throughput Production LLM Gateways

A two-stage semantic cache research project designed to slash **false-positive cache hits** caused by negation flips, numeric/date/unit changes, entity swaps, quantifier shifts, and antonyms — while retaining legitimate paraphrases and minimizing latency & energy overhead.

## Research Differentiators

- **D1 (Primary) — Compositional Generalization:** Leave-one-family-out (LOFO) evaluation (`data/splits.py`) testing the Stage-2 verifier on perturbation families completely unseen during training, with Union-Find connected-component grouping to prevent transitive leakage.
- **D2 (Secondary, optional) — Time-Sensitivity & TTL:** Category-based thresholds and TTL expiry (`static` / `slow` / `volatile`) toggled via `ENABLE_TIME_SENSITIVITY` in `.env`, measuring **stale-hit rate** with and without TTL.
- **D3 (Supporting) — Honest Latency & Energy Accounting:** Per-request median/p95 latency (`cpu`/`cuda`/`mps` labeled explicitly), throughput, total cost counting **all** LLM calls including LLM-judge calls, independent `cost_usd` vs `billed_cost_usd`, and CodeCarbon / documented TDP wall-time fallback energy estimates.

> **Important Scope Note:** A vCache-style per-prompt adaptive threshold baseline is **not** implemented in this build (documented in [DESIGN_NOTES.md](docs/DESIGN_NOTES.md)). Do not claim comparisons against vCache without implementing and measuring it first.
>
> **Related Work:** See [RELATED_WORK.md](docs/RELATED_WORK.md) — intentionally a stub with `TODO` rows so you fill in verified citations after reading each paper.

---

## Repository Structure

```
models/     config.py, client.py (Groq SQLite cache, JSONL log, backoff, Retry-After)
data/       __init__.py, qqp_loader.py, paws_loader.py, stsb_loader.py,
            perturb.py, handwritten.py, handwritten_pairs.jsonl (220 draft pairs),
            timesensitive.py, splits.py (Union-Find + LOFO + difficulty check)
embed/      encode.py (SHA-256 disk cache + offline HashTfidfEncoder), finetune_embedding.py
verifier/   features.py, bi_encoder.py, cross_encoder.py, rule_baseline.py,
            nli_baseline.py (dynamic id2label), llm_judge.py, train.py (3 seeds)
cache/      store.py (FAISS/NumPy), ttl.py (D2), policy.py (3-band), simulator.py
eval/       metrics.py, stats.py (Wilson, bootstrap, McNemar), energy.py, tune.py,
            run_pairs.py, run_stream.py, run_e2e.py
demo/       app.py (Streamlit side-by-side gateway demo)
notebooks/  analysis.ipynb (reads ONLY from results/), run_colab.ipynb (Colab/Kaggle)
docs/       RELATED_WORK.md, LABELING_RULE.md, DESIGN_NOTES.md
tests/      1-to-1 offline unit tests for every module (no API calls or downloads)
```

---

## 1. Local Setup (Windows PowerShell, Python 3.11)

```powershell
# Using uv (recommended — installs Python 3.11 cleanly even if system Python differs)
uv venv --python 3.11 .venv
.\.venv\Scripts\Activate.ps1

# Install core + ML stack
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
# Optional CPU-only torch wheel:
# uv pip install --python .\.venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cpu
```

Set UTF-8 encoding in PowerShell if needed:
```powershell
$env:PYTHONUTF8 = "1"
```

---

## 2. When and Where to Add Your Groq API Key

You **do NOT need an API key** for:
- Running all unit tests (`pytest`)
- Difficulty checking (`python -m data.splits --difficulty-check`)
- Offline smoke runs (`--offline-smoke`) and cost/time previews (`--dry-run`)
- Training/evaluating the local `bi_encoder`, `rule_baseline`, `cross_encoder`, and `nli_baseline`
- Running the Streamlit demo (`streamlit run demo/app.py`)

You **DO need a Groq API key** right before running:
1. The blocking **LLM-judge baseline** (`verifier/llm_judge.py`), OR
2. The **~100-prompt end-to-end real-LLM check** (`eval/run_e2e.py`).

To add your key locally:
```powershell
Copy-Item .env.example .env
# Edit .env and replace:
#   GROQ_API_KEY=gsk_your_real_key_here
# Also VERIFY model IDs and prices at https://console.groq.com/docs/models:
#   GROQ_MODEL_FAST, GROQ_MODEL_STRONG, GROQ_MODEL_JUDGE, GROQ_MODEL_E2E_EVAL
# Keep GROQ_MODEL_E2E_EVAL DIFFERENT from GROQ_MODEL_JUDGE (enforced automatically).
```

On **Google Colab**: add `GROQ_API_KEY` under the key icon (**Secrets**) and enable notebook access.  
On **Kaggle**: add `GROQ_API_KEY` under **Add-ons → Secrets**.

---

## 3. Data Setup

- **Built-in controlled perturbations** (`data/perturb.py`): works immediately out of the box (7 non-equivalent + 4 equivalence-preserving families).
- **Hand-written held-out set** (`data/handwritten_pairs.jsonl`): 220 **draft** pairs included for you to review and human-audit using [LABELING_RULE.md](docs/LABELING_RULE.md). Run `data.handwritten.compute_human_agreement()` to report raw agreement and Cohen's kappa. Never tune or train on this file.
- **External datasets** (optional; loaders raise clear download instructions if missing):
  - `data/qqp_loader.py` (GLUE QQP TSV/CSV or `load_qqp_from_hf()`)
  - `data/paws_loader.py` (PAWS `labeled_final` TSV or `load_paws_from_hf()`)
  - `data/stsb_loader.py` (GLUE STS-B TSV with documented cutoff `>=4.5` eq, `<=3.0` non-eq)

---

## 4. Exact Reproduction Commands

```powershell
# 1. Run full offline unit test suite
.\.venv\Scripts\python.exe -m pytest

# 2. Phase 2 difficulty check (plain cache FPR & rule accuracy + warnings)
.\.venv\Scripts\python.exe -m data.splits --difficulty-check

# 3. Preview cost & runtime estimates (0 API calls)
.\.venv\Scripts\python.exe -m eval.run_pairs --dry-run
.\.venv\Scripts\python.exe -m eval.run_stream --dry-run
.\.venv\Scripts\python.exe -m eval.run_e2e --dry-run --limit 100

# 4. Fast offline smoke test (uses HashTfidfEncoder — NOT for final paper numbers!)
.\.venv\Scripts\python.exe -m eval.run_pairs --offline-smoke --output-dir results_smoke
.\.venv\Scripts\python.exe -m eval.run_stream --offline-smoke --output-dir results_smoke

# 5. Train 3-seed bi-encoder verifier (downloads BAAI/bge-small-en-v1.5)
.\.venv\Scripts\python.exe -m verifier.train --output-dir results/checkpoints/bi_encoder

# 6. Full real-model evaluations (requires HF model downloads; run on Colab GPU for speed)
.\.venv\Scripts\python.exe -m eval.run_pairs --output-dir results
.\.venv\Scripts\python.exe -m eval.run_stream --output-dir results --n-requests 500

# 7. End-to-end real-LLM check (REQUIRES GROQ_API_KEY in .env)
.\.venv\Scripts\python.exe -m eval.run_e2e --output-dir results --limit 100

# 8. Open analysis notebook (reads ONLY from results/)
jupyter notebook notebooks/analysis.ipynb

# 9. Launch interactive Streamlit gateway demo
.\.venv\Scripts\python.exe -m streamlit run demo/app.py
```

---

## 5. Google Colab / Kaggle

Open [notebooks/run_colab.ipynb](notebooks/run_colab.ipynb). Every subprocess cell sets `PYTHONUTF8=1` and uses `encoding="utf-8", errors="replace"` for cross-platform safety, and saves outputs to Google Drive or `/kaggle/working/results`.
