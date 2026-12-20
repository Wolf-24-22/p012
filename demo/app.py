"""Interactive Streamlit demo: Two-Stage Verified Semantic Cache vs Similarity-Only.

Run locally:
    .\\.venv\\Scripts\\python.exe -m streamlit run demo/app.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cache.policy import CachePolicy
from cache.store import CacheEntry, VectorCacheStore
from cache.ttl import TTLPolicy, classify_time_category
from embed.encode import HashTfidfEncoder
from models.config import PolicyConfig, TimeSensitivityConfig
from verifier.rule_baseline import RuleBaselineVerifier


@dataclass(frozen=True)
class PresetPrompt:
    """Built-in demo scenarios showcasing hits, hard-negative rejections, and TTL."""

    label: str
    prompt: str
    expected_note: str


DEFAULT_PRESETS: tuple[PresetPrompt, ...] = (
    PresetPrompt(
        "Warm cache (Redis timeout 30s)",
        "How do I configure a 30 second timeout in Nginx?",
        "Populates cache with baseline answer.",
    ),
    PresetPrompt(
        "True paraphrase (word order)",
        "In Nginx, how do I configure a 30 second timeout?",
        "Should HIT both caches.",
    ),
    PresetPrompt(
        "Equivalence-preserving (word number)",
        "How do I configure a thirty second timeout in Nginx?",
        "Should HIT — 'thirty' == '30'.",
    ),
    PresetPrompt(
        "Hard negative (numeric flip)",
        "How do I configure a 60 second timeout in Nginx?",
        "Similarity-only FALSE HIT; verifier REJECTS.",
    ),
    PresetPrompt(
        "Hard negative (negation flip)",
        "How do I not configure a 30 second timeout in Nginx?",
        "Similarity-only FALSE HIT; verifier REJECTS.",
    ),
    PresetPrompt(
        "Volatile prompt (stock price)",
        "What is the current stock price of AAPL right now?",
        "D2 TTL expires after 5 min simulated time.",
    ),
)


class GatewayDemoController:
    """Side-by-side stateful controller comparing Similarity-Only vs Two-Stage Verified Cache."""

    def __init__(
        self,
        *,
        t_low: float = 0.60,
        t_high: float = 0.96,
        verifier_threshold: float = 0.50,
        enable_ttl: bool = True,
        llm_cost_usd: float = 0.00025,
        encoder: Any | None = None,
        verifier: Any | None = None,
    ) -> None:
        self.encoder = encoder or HashTfidfEncoder(dim=256)
        self.verifier = verifier or RuleBaselineVerifier()
        self.llm_cost_usd = llm_cost_usd
        self.t_low = t_low
        self.t_high = t_high
        self.verifier_threshold = verifier_threshold
        self.enable_ttl = enable_ttl

        dim = self.encoder.dim if getattr(self.encoder, "dim", 0) else 256
        self.store_sim = VectorCacheStore(dim=dim, use_faiss=False)
        self.store_ver = VectorCacheStore(dim=dim, use_faiss=False)

        self.sim_only_llm_calls = 0
        self.verified_llm_calls = 0
        self.total_requests = 0
        self.clock_s = 1_700_000_000.0
        self.history: list[dict[str, Any]] = []

    def submit(self, prompt: str, *, advance_seconds: float = 30.0) -> dict[str, Any]:
        """Process one incoming prompt through both caches side-by-side."""
        text = prompt.strip()
        if not text:
            raise ValueError("Prompt must be non-empty.")

        self.clock_s += advance_seconds
        self.total_requests += 1
        cat = classify_time_category(text)
        vec = self.encoder.encode([text])[0]

        sim_policy = CachePolicy(
            PolicyConfig(t_low=self.t_low, t_high=self.t_high, mode="no_verifier"),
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

        c_sim, s_sim = self.store_sim.search_top1(vec)
        d_sim = sim_policy.decide(text, vec, c_sim, s_sim, query_time_s=self.clock_s, category=cat)
        if not d_sim.accepted:
            self.sim_only_llm_calls += 1
            self.store_sim.add(
                CacheEntry(
                    entry_id=f"sim_{self.total_requests}",
                    prompt=text,
                    answer=f"[LLM answer for: {text}]",
                    embedding=vec,
                    created_at_s=self.clock_s,
                    category=cat,
                    cost_usd=self.llm_cost_usd,
                )
            )

        c_ver, s_ver = self.store_ver.search_top1(vec)
        d_ver = ver_policy.decide(text, vec, c_ver, s_ver, query_time_s=self.clock_s, category=cat)
        if not d_ver.accepted:
            self.verified_llm_calls += 1
            self.store_ver.add(
                CacheEntry(
                    entry_id=f"ver_{self.total_requests}",
                    prompt=text,
                    answer=f"[LLM answer for: {text}]",
                    embedding=vec,
                    created_at_s=self.clock_s,
                    category=cat,
                    cost_usd=self.llm_cost_usd,
                )
            )

        rec = {
            "step": self.total_requests,
            "prompt": text,
            "category": cat,
            "sim_only": {
                "accepted": d_sim.accepted,
                "reason": d_sim.reason,
                "similarity": round(d_sim.similarity, 3),
                "matched": c_sim.prompt if c_sim is not None else None,
            },
            "verified": {
                "accepted": d_ver.accepted,
                "reason": d_ver.reason,
                "similarity": round(d_ver.similarity, 3),
                "verifier_score": round(d_ver.verifier_score, 3) if d_ver.verifier_score is not None else None,
                "verifier_called": d_ver.verifier_called,
                "expired": d_ver.expired,
                "matched": c_ver.prompt if c_ver is not None else None,
            },
            "sim_only_saved_usd": round((self.total_requests - self.sim_only_llm_calls) * self.llm_cost_usd, 6),
            "verified_saved_usd": round((self.total_requests - self.verified_llm_calls) * self.llm_cost_usd, 6),
        }
        self.history.append(rec)
        return rec


def main() -> None:
    """Render the interactive Streamlit gateway comparison UI."""
    import streamlit as st

    st.set_page_config(page_title="Semantic Cache Gateway Demo", layout="wide")
    st.title("Contrastive Hard-Negative Semantic Cache Gateway")
    st.caption(
        "Side-by-side comparison: Similarity-Only (GPTCache-style) vs. "
        "Two-Stage Verified Cache (3-band policy + optional D2 TTL)."
    )

    with st.sidebar:
        st.header("Policy Controls")
        t_low = st.slider("t_low (miss cutoff)", 0.30, 0.90, 0.60, 0.02)
        t_high = st.slider("t_high (fast-accept cutoff)", 0.50, 0.99, 0.96, 0.01)
        v_thr = st.slider("Verifier threshold", 0.10, 0.90, 0.50, 0.05)
        enable_ttl = st.checkbox("Enable D2 Time-Sensitivity / TTL", value=True)
        advance_s = st.number_input("Advance simulated clock (s)", min_value=0, max_value=7200, value=30)
        if st.button("Reset Gateway State"):
            st.session_state.pop("controller", None)

    if "controller" not in st.session_state:
        st.session_state.controller = GatewayDemoController(
            t_low=t_low, t_high=t_high, verifier_threshold=v_thr, enable_ttl=enable_ttl
        )
    ctrl: GatewayDemoController = st.session_state.controller
    ctrl.t_low = t_low
    ctrl.t_high = max(t_low + 0.01, t_high)
    ctrl.verifier_threshold = v_thr
    ctrl.enable_ttl = enable_ttl

    col_preset, col_custom = st.columns([2, 3])
    with col_preset:
        st.subheader("Preset Scenarios")
        for preset in DEFAULT_PRESETS:
            if st.button(f"{preset.label}", key=preset.label, help=preset.expected_note):
                ctrl.submit(preset.prompt, advance_seconds=float(advance_s))
    with col_custom:
        st.subheader("Custom Prompt")
        user_prompt = st.text_area("Enter a prompt to send through the gateway:", height=100)
        if st.button("Send Prompt", type="primary") and user_prompt.strip():
            ctrl.submit(user_prompt, advance_seconds=float(advance_s))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Requests", ctrl.total_requests)
    m2.metric("Sim-Only LLM Calls", ctrl.sim_only_llm_calls)
    m3.metric("Verified LLM Calls", ctrl.verified_llm_calls)
    saved = (ctrl.total_requests - ctrl.verified_llm_calls) * ctrl.llm_cost_usd
    m4.metric("Est. Cost Saved (Verified)", f"${saved:.5f}")

    if ctrl.history:
        st.subheader("Latest Decision Comparison")
        last = ctrl.history[-1]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### Similarity-Only Cache")
            st.json(last["sim_only"])
        with c2:
            st.markdown("### Two-Stage Verified Cache")
            st.json(last["verified"])
        st.subheader("Request History")
        st.dataframe(
            [
                {
                    "Step": h["step"],
                    "Category": h["category"],
                    "Prompt": h["prompt"],
                    "Sim-Only": h["sim_only"]["reason"],
                    "Verified": h["verified"]["reason"],
                    "Similarity": h["verified"]["similarity"],
                    "Verifier Score": h["verified"]["verifier_score"],
                }
                for h in reversed(ctrl.history)
            ],
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
