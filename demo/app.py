"""Interactive Streamlit demo: Two-Stage Verified Semantic Cache vs Similarity-Only.

Supports:
  - Real mode (auto-loaded when `results/checkpoints/bi_encoder/seed_42` +
    `sentence-transformers` are available): uses `BAAI/bge-small-en-v1.5` and
    the trained contrastive `BiEncoderVerifier` checkpoint, with calibrated DEV
    thresholds from `results/dev_verifier_check.json` if present.
  - Rule-guard / Offline fallback mode: uses `HashTfidfEncoder` +
    `RuleBaselineVerifier` (unit-test safe, zero model download).
  - Optional live Groq LLM answers on cache misses when `GROQ_API_KEY` is set
    in `.env` (stays simulated/zero-cost by default unless toggled on).

Run locally:
    .\\.venv\\Scripts\\python.exe -m streamlit run demo/app.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from cache.policy import CachePolicy
from cache.store import CacheEntry, VectorCacheStore
from cache.ttl import TTLPolicy, classify_time_category
from embed.encode import HashTfidfEncoder
from models.config import PolicyConfig, TimeSensitivityConfig, load_config
from verifier.rule_baseline import RuleBaselineVerifier


@dataclass(frozen=True)
class PresetPrompt:
    """Built-in demo scenarios showcasing hits, hard-negative rejections, and TTL."""

    label: str
    prompt: str
    expected_note: str


DEFAULT_PRESETS: tuple[PresetPrompt, ...] = (
    PresetPrompt(
        "1. Warm cache (Nginx 30s timeout)",
        "How do I configure a 30 second timeout in Nginx?",
        "Cache MISS — populates both caches with baseline answer.",
    ),
    PresetPrompt(
        "2. True paraphrase (word order)",
        "In Nginx, how do I configure a 30 second timeout?",
        "Should HIT both caches (same answer is valid).",
    ),
    PresetPrompt(
        "3. Equivalence-preserving (number word)",
        "How do I configure a thirty second timeout in Nginx?",
        "Should HIT — 'thirty' equals '30'.",
    ),
    PresetPrompt(
        "4. Hard negative (numeric flip)",
        "How do I configure a 60 second timeout in Nginx?",
        "Similarity-only FALSE HIT; Stage-2 verifier REJECTS!",
    ),
    PresetPrompt(
        "5. Hard negative (implicit negation)",
        "How should operators skip configuring a 30 second timeout in Nginx?",
        "Similarity-only FALSE HIT; Stage-2 verifier REJECTS!",
    ),
    PresetPrompt(
        "6. Volatile warm-up (AAPL price)",
        "What is the current stock price of AAPL right now?",
        "Caches volatile answer with 5-minute D2 TTL.",
    ),
    PresetPrompt(
        "7. Volatile repeat after 10m (stale check)",
        "What is the current stock price of AAPL right now?",
        "Sim-only serves STALE HIT; Two-Stage expires via D2 TTL!",
    ),
)

DEFAULT_BI_CHECKPOINT = Path("results/checkpoints/bi_encoder/seed_42")
DEFAULT_DEV_REPORT = Path("results/dev_verifier_check.json")


def load_real_backend(
    checkpoint_dir: str | Path = DEFAULT_BI_CHECKPOINT,
    dev_report_path: str | Path = DEFAULT_DEV_REPORT,
) -> dict[str, Any]:
    """Load real `BAAI/bge-small-en-v1.5` encoder + trained `BiEncoderVerifier` if present."""
    ckpt = Path(checkpoint_dir)
    if not (ckpt / "model.pt").exists() or not (ckpt / "meta.json").exists():
        return {"loaded": False, "reason": f"Checkpoint not found at {ckpt}"}

    try:
        from embed.encode import EmbeddingEncoder
        from verifier.bi_encoder import BiEncoderVerifier

        meta = json.loads((ckpt / "meta.json").read_text(encoding="utf-8"))
        model_name = str(meta.get("encoder_model", "BAAI/bge-small-en-v1.5"))
        encoder = EmbeddingEncoder(model_name)
        encoder._ensure_backend()
        verifier = BiEncoderVerifier.load(ckpt, encoder=encoder, device="cpu")

        # Load calibrated DEV thresholds if available.
        t_low, t_high, v_thr = 0.80, 0.99, 0.50
        sim_only_thr = 0.99
        rep_path = Path(dev_report_path)
        if rep_path.exists():
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            bi_thr = rep.get("systems", {}).get("bi_encoder_borderline", {}).get("thresholds", {})
            sim_thr = rep.get("systems", {}).get("sim_ots", {}).get("thresholds", {})
            if bi_thr:
                t_low = float(bi_thr.get("t_low", t_low))
                t_high = float(bi_thr.get("t_high", t_high))
                v_thr = float(bi_thr.get("verifier_threshold", v_thr))
            if sim_thr:
                sim_only_thr = float(sim_thr.get("t_low", sim_only_thr))

        return {
            "loaded": True,
            "backend_label": f"Real Trained Bi-Encoder ({model_name})",
            "encoder": encoder,
            "verifier": verifier,
            "t_low": t_low,
            "t_high": t_high,
            "verifier_threshold": v_thr,
            "sim_only_threshold": sim_only_thr,
            "meta": meta,
        }
    except Exception as exc:
        return {"loaded": False, "reason": str(exc)}


class GatewayDemoController:
    """Side-by-side stateful controller comparing Similarity-Only vs Two-Stage Verified Cache."""

    def __init__(
        self,
        *,
        t_low: float = 0.60,
        t_high: float = 0.96,
        sim_only_threshold: float | None = None,
        verifier_threshold: float = 0.50,
        enable_ttl: bool = True,
        llm_cost_usd: float = 0.00025,
        encoder: Any | None = None,
        verifier: Any | None = None,
        answer_fn: Callable[[str], tuple[str, float]] | None = None,
        backend_label: str = "Offline Rule Guard (HashTfidf + RuleBaseline)",
    ) -> None:
        self.encoder = encoder or HashTfidfEncoder(dim=256)
        self.verifier = verifier or RuleBaselineVerifier()
        self.llm_cost_usd = llm_cost_usd
        self.t_low = t_low
        self.t_high = t_high
        self.sim_only_threshold = sim_only_threshold
        self.verifier_threshold = verifier_threshold
        self.enable_ttl = enable_ttl
        self.answer_fn = answer_fn
        self.backend_label = backend_label

        dim = self.encoder.dim if getattr(self.encoder, "dim", 0) else 256
        self.store_sim = VectorCacheStore(dim=dim, use_faiss=False)
        self.store_ver = VectorCacheStore(dim=dim, use_faiss=False)

        self.sim_only_llm_calls = 0
        self.verified_llm_calls = 0
        self.total_requests = 0
        self.sim_only_spend_usd = 0.0
        self.verified_spend_usd = 0.0
        self.baseline_spend_usd = 0.0
        self.clock_s = 1_700_000_000.0
        self.history: list[dict[str, Any]] = []

    def _generate_answer(self, prompt: str) -> tuple[str, float]:
        if self.answer_fn is not None:
            return self.answer_fn(prompt)
        return f"[Simulated LLM answer for: {prompt}]", self.llm_cost_usd

    def submit(self, prompt: str, *, advance_seconds: float = 30.0) -> dict[str, Any]:
        """Process one incoming prompt through both caches side-by-side."""
        text = prompt.strip()
        if not text:
            raise ValueError("Prompt must be non-empty.")

        self.clock_s += advance_seconds
        self.total_requests += 1
        cat = classify_time_category(text)
        vec = self.encoder.encode([text])[0]
        if len(self.store_sim) == 0 and self.store_sim.dim != vec.shape[0]:
            self.store_sim = VectorCacheStore(dim=int(vec.shape[0]), use_faiss=False)
            self.store_ver = VectorCacheStore(dim=int(vec.shape[0]), use_faiss=False)

        sim_thr = self.sim_only_threshold if self.sim_only_threshold is not None else self.t_low
        sim_policy = CachePolicy(
            PolicyConfig(t_low=sim_thr, t_high=self.t_high, mode="no_verifier"),
            ttl_policy=TTLPolicy(TimeSensitivityConfig(enabled=False)),
        )
        ver_policy = CachePolicy(
            PolicyConfig(
                t_low=self.t_low,
                t_high=self.t_high,
                verifier_threshold=self.verifier_threshold,
                mode="borderline",
            ),
            verifier=self.verifier,
            ttl_policy=TTLPolicy(TimeSensitivityConfig(enabled=self.enable_ttl)),
        )

        # Call answer generator only on misses (reuse answer if both miss to save API calls).
        shared_miss_answer: tuple[str, float] | None = None

        c_sim, s_sim = self.store_sim.search_top1(vec)
        d_sim = sim_policy.decide(text, vec, c_sim, s_sim, query_time_s=self.clock_s, category=cat)
        if not d_sim.accepted:
            shared_miss_answer = self._generate_answer(text)
            ans_sim, cost_sim = shared_miss_answer
            self.sim_only_llm_calls += 1
            self.sim_only_spend_usd += cost_sim
            self.store_sim.add(
                CacheEntry(
                    entry_id=f"sim_{self.total_requests}",
                    prompt=text,
                    answer=ans_sim,
                    embedding=vec,
                    created_at_s=self.clock_s,
                    category=cat,
                    cost_usd=cost_sim,
                )
            )
        else:
            ans_sim = c_sim.answer if c_sim is not None else ""
            cost_sim = c_sim.cost_usd if c_sim is not None else self.llm_cost_usd

        c_ver, s_ver = self.store_ver.search_top1(vec)
        d_ver = ver_policy.decide(text, vec, c_ver, s_ver, query_time_s=self.clock_s, category=cat)
        if not d_ver.accepted:
            if shared_miss_answer is None:
                shared_miss_answer = self._generate_answer(text)
            ans_ver, cost_ver = shared_miss_answer
            self.verified_llm_calls += 1
            self.verified_spend_usd += cost_ver
            self.store_ver.add(
                CacheEntry(
                    entry_id=f"ver_{self.total_requests}",
                    prompt=text,
                    answer=ans_ver,
                    embedding=vec,
                    created_at_s=self.clock_s,
                    category=cat,
                    cost_usd=cost_ver,
                )
            )
        else:
            ans_ver = c_ver.answer if c_ver is not None else ""
            cost_ver = c_ver.cost_usd if c_ver is not None else self.llm_cost_usd

        self.baseline_spend_usd += max(cost_sim, cost_ver)

        rec = {
            "step": self.total_requests,
            "prompt": text,
            "category": cat,
            "sim_only": {
                "accepted": d_sim.accepted,
                "reason": d_sim.reason,
                "similarity": round(d_sim.similarity, 4),
                "threshold_used": round(sim_thr, 4),
                "matched": c_sim.prompt if c_sim is not None else None,
                "answer": ans_sim,
            },
            "verified": {
                "accepted": d_ver.accepted,
                "reason": d_ver.reason,
                "similarity": round(d_ver.similarity, 4),
                "verifier_score": round(d_ver.verifier_score, 4) if d_ver.verifier_score is not None else None,
                "verifier_called": d_ver.verifier_called,
                "verifier_latency_ms": round(d_ver.verifier_latency_s * 1000.0, 3),
                "expired": d_ver.expired,
                "matched": c_ver.prompt if c_ver is not None else None,
                "answer": ans_ver,
            },
            "sim_only_saved_usd": round(self.baseline_spend_usd - self.sim_only_spend_usd, 6),
            "verified_saved_usd": round(self.baseline_spend_usd - self.verified_spend_usd, 6),
        }
        self.history.append(rec)
        return rec


def _build_controller_for_mode(mode: str, enable_ttl: bool, use_live_groq: bool) -> GatewayDemoController:
    answer_fn: Callable[[str], tuple[str, float]] | None = None
    if use_live_groq:
        from models.client import GroqClient

        cfg = load_config()
        client = GroqClient(cfg)

        def _groq_answer(p: str) -> tuple[str, float]:
            res = client.call_model("fast", p, temperature=0.0, max_tokens=160)
            return str(res["answer"]), float(res["cost_usd"])

        answer_fn = _groq_answer

    if mode == "real":
        loaded = load_real_backend()
        if loaded["loaded"]:
            return GatewayDemoController(
                t_low=float(loaded["t_low"]),
                t_high=float(loaded["t_high"]),
                sim_only_threshold=min(0.85, float(loaded["t_low"]) + 0.02),
                verifier_threshold=float(loaded["verifier_threshold"]),
                enable_ttl=enable_ttl,
                encoder=loaded["encoder"],
                verifier=loaded["verifier"],
                answer_fn=answer_fn,
                backend_label=str(loaded["backend_label"]),
            )
    return GatewayDemoController(
        t_low=0.60,
        t_high=0.96,
        sim_only_threshold=0.60,
        verifier_threshold=0.50,
        enable_ttl=enable_ttl,
        answer_fn=answer_fn,
        backend_label="Rule Guard Baseline (HashTfidf + RuleBaseline)",
    )


def _render_results_tab() -> None:
    import pandas as pd
    import streamlit as st

    st.subheader("Saved Experiment Artifacts (`results/`)")
    dev_path = Path("results/dev_verifier_check.json")
    pairs_path = Path("results/pairs_results.json")
    stream_path = Path("results/stream_results.json")

    if pairs_path.exists():
        data = json.loads(pairs_path.read_text(encoding="utf-8"))
        st.success(f"Loaded full test evaluation: `{pairs_path}` (git `{data.get('config_snapshot', {}).get('git_hash')}`)")
        rows = [
            {
                "System": name,
                "FPR": round(m["false_positive_hit_rate"], 4),
                "TPR Retention": round(m["true_hit_retention"], 4),
                "Hit Rate": round(m["overall_hit_rate"], 4),
                "F1": round(m["f1"], 4),
                "AUPRC": round(m["auprc"], 4) if m.get("auprc") is not None else None,
                "Verifier Calls/Req": round(m["verifier_calls_per_req"], 3),
            }
            for name, m in data.get("systems", {}).items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    elif dev_path.exists():
        data = json.loads(dev_path.read_text(encoding="utf-8"))
        st.info(
            f"Showing **DEV-only** pre-test verification from `{dev_path}` "
            f"(test & handwritten sets remain untouched until human audit completes)."
        )
        rows = [
            {
                "System (DEV)": name,
                "FPR": round(m["false_positive_hit_rate"], 4),
                "TPR Retention": round(m["true_hit_retention"], 4),
                "Hit Rate": round(m["overall_hit_rate"], 4),
                "F1": round(m["f1"], 4),
                "AUPRC": round(m["auprc"], 4) if m.get("auprc") is not None else None,
                "Frontier Hit@5%FP": round(m["hit_rate_at_5pct_fp"]["overall_hit_rate"], 4),
            }
            for name, m in data.get("systems", {}).items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        if data.get("frontier_gap_vs_sim_ots_dev"):
            st.markdown("**Matched-Error Frontier Gap vs. Static Threshold (`sim_ots` on DEV):**")
            gap_rows = []
            for s_name, g in data["frontier_gap_vs_sim_ots_dev"].items():
                for bk in ("at_1pct", "at_2pct", "at_5pct"):
                    pt = g.get(bk, {})
                    gap_rows.append(
                        {
                            "System": s_name,
                            "Budget": bk,
                            "Hit Rate Gap": round(pt.get("hit_rate_gap", 0.0), 4),
                            "Bootstrap 95% CI": f"[{pt.get('hit_rate_gap_ci', [0,0])[0]:+.4f}, {pt.get('hit_rate_gap_ci', [0,0])[1]:+.4f}]",
                            "TPR Gap": round(pt.get("tpr_gap", 0.0), 4),
                        }
                    )
            st.dataframe(pd.DataFrame(gap_rows), use_container_width=True)
        if data.get("lofo_checkpoints_dev"):
            st.markdown("**D1 Leave-One-Family-Out Checkpoints (Trained & Saved for All 7 Folds):**")
            lofo_rows = [
                {
                    "Held-Out Family": fam,
                    "Train Pairs": info["train_count"],
                    "Seen-DEV Pairs": info["dev_count"],
                    "Best Epoch": info["best_epoch"],
                    "Seen-DEV AUPRC": round(info["dev_auprc"], 4),
                }
                for fam, info in data["lofo_checkpoints_dev"].items()
            ]
            st.dataframe(pd.DataFrame(lofo_rows), use_container_width=True)
    else:
        st.warning("No saved evaluation JSONs found in `results/` yet.")

    if stream_path.exists():
        st.markdown("**Stream Simulator Summary (`results/stream_results.json`):**")
        st.json(json.loads(stream_path.read_text(encoding="utf-8")).get("timesensitive_d2", {}))


def main() -> None:
    """Render the interactive Streamlit gateway comparison UI."""
    import streamlit as st

    st.set_page_config(page_title="Semantic Cache Gateway Demo", layout="wide")
    st.title("Contrastive Hard-Negative Semantic Cache Gateway")
    st.caption(
        "Two-stage production LLM cache: Stage 1 dense retrieval + Stage 2 contrastive "
        "hard-negative bi-encoder verifier (D1 LOFO + D2 TTL + D3 cost/latency accounting)."
    )

    real_probe = load_real_backend()
    has_real = bool(real_probe["loaded"])
    cfg = load_config()
    has_groq_key = cfg.groq_api_key not in {"", "your_groq_api_key_here", "REPLACE_ME"}

    with st.sidebar:
        st.header("Gateway Configuration")
        mode_choice = st.radio(
            "Verifier Backend",
            options=["real", "rule"] if has_real else ["rule"],
            format_func=lambda x: (
                f"Real Trained Bi-Encoder ({real_probe.get('meta', {}).get('encoder_model', 'BGE')})"
                if x == "real"
                else "Rule Guard Baseline (Offline)"
            ),
        )
        if not has_real:
            st.caption(f"Real checkpoint unavailable: {real_probe.get('reason')}")

        use_live_groq = st.checkbox(
            "Call live Groq API on cache misses",
            value=False,
            disabled=not has_groq_key,
            help="Add GROQ_API_KEY in .env to enable real LLM answers on misses.",
        )

        default_t_low = float(real_probe["t_low"]) if mode_choice == "real" and has_real else 0.60
        default_t_high = float(real_probe["t_high"]) if mode_choice == "real" and has_real else 0.96
        default_v_thr = (
            float(real_probe["verifier_threshold"]) if mode_choice == "real" and has_real else 0.50
        )
        default_sim_thr = 0.82 if mode_choice == "real" and has_real else 0.60

        sim_only_thr = st.slider(
            "Similarity-only baseline threshold", 0.30, 0.99, float(min(0.99, default_sim_thr)), 0.01
        )
        t_low = st.slider("Stage-2 t_low (miss cutoff)", 0.30, 0.95, float(min(0.95, default_t_low)), 0.01)
        t_high = st.slider("Stage-2 t_high (fast-accept cutoff)", 0.50, 1.00, float(min(1.00, default_t_high)), 0.01)
        v_thr = st.slider("Verifier P(equivalent) cutoff", 0.05, 0.95, float(min(0.95, max(0.05, default_v_thr))), 0.01)
        enable_ttl = st.checkbox("Enable D2 Time-Sensitivity / TTL", value=True)
        advance_s = st.number_input("Advance simulated clock (s)", min_value=0, max_value=7200, value=30)

        if st.button("Reset Gateway State") or st.session_state.get("demo_mode") != (mode_choice, use_live_groq):
            st.session_state.controller = _build_controller_for_mode(
                mode_choice, enable_ttl, use_live_groq
            )
            st.session_state.demo_mode = (mode_choice, use_live_groq)

    ctrl: GatewayDemoController = st.session_state.controller
    ctrl.sim_only_threshold = sim_only_thr
    ctrl.t_low = t_low
    ctrl.t_high = max(t_low + 0.005, t_high)
    ctrl.verifier_threshold = v_thr
    ctrl.enable_ttl = enable_ttl

    st.info(f"**Active Verifier Backend:** `{ctrl.backend_label}` | **Live Groq:** `{'ON' if use_live_groq else 'Simulated'}`")

    tab_sim, tab_res = st.tabs(["Interactive Gateway Simulator", "Benchmark Results"])
    with tab_sim:
        col_preset, col_custom = st.columns([2, 3])
        with col_preset:
            st.subheader("Preset Scenarios (Click in Order)")
            for preset in DEFAULT_PRESETS:
                if st.button(preset.label, key=preset.label, help=preset.expected_note):
                    step_adv = 600.0 if "after 10m" in preset.label else float(advance_s)
                    ctrl.submit(preset.prompt, advance_seconds=step_adv)
            if st.button("Run Full 7-Step Walkthrough", type="secondary"):
                for preset in DEFAULT_PRESETS:
                    step_adv = 600.0 if "after 10m" in preset.label else float(advance_s)
                    ctrl.submit(preset.prompt, advance_seconds=step_adv)
        with col_custom:
            st.subheader("Custom Prompt")
            user_prompt = st.text_area("Enter any prompt to route through both caches:", height=110)
            if st.button("Send Prompt", type="primary") and user_prompt.strip():
                ctrl.submit(user_prompt, advance_seconds=float(advance_s))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Requests", ctrl.total_requests)
        m2.metric("Sim-Only LLM Calls", ctrl.sim_only_llm_calls)
        m3.metric("Two-Stage LLM Calls", ctrl.verified_llm_calls)
        saved = ctrl.baseline_spend_usd - ctrl.verified_spend_usd
        m4.metric("Est. Cost Saved (Two-Stage)", f"${saved:.5f}")

        if ctrl.history:
            st.subheader("Latest Decision Comparison")
            last = ctrl.history[-1]
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("### Similarity-Only Cache (GPTCache-style)")
                st.write(
                    f"**Status:** {'CACHE HIT' if last['sim_only']['accepted'] else 'CACHE MISS'} "
                    f"(`{last['sim_only']['reason']}`)"
                )
                st.json(
                    {
                        k: v
                        for k, v in last["sim_only"].items()
                        if k != "answer"
                    }
                )
                with st.expander("Served Answer"):
                    st.write(last["sim_only"]["answer"])
            with c2:
                st.markdown("### Two-Stage Verified Cache (Ours)")
                st.write(
                    f"**Status:** {'CACHE HIT' if last['verified']['accepted'] else 'CACHE MISS / REJECTED'} "
                    f"(`{last['verified']['reason']}`)"
                )
                st.json(
                    {
                        k: v
                        for k, v in last["verified"].items()
                        if k != "answer"
                    }
                )
                with st.expander("Served Answer"):
                    st.write(last["verified"]["answer"])

            st.subheader("Request Log")
            st.dataframe(
                [
                    {
                        "Step": h["step"],
                        "Category": h["category"],
                        "Prompt": h["prompt"],
                        "Sim-Only": h["sim_only"]["reason"],
                        "Two-Stage": h["verified"]["reason"],
                        "Cosine Sim": h["verified"]["similarity"],
                        "Verifier P(eq)": h["verified"]["verifier_score"],
                        "Verifier (ms)": h["verified"]["verifier_latency_ms"],
                    }
                    for h in reversed(ctrl.history)
                ],
                use_container_width=True,
            )

    with tab_res:
        _render_results_tab()


if __name__ == "__main__":
    main()
