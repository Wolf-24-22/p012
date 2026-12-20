"""Interpretable rule-based guard baseline.

Checks whether two prompts agree on:
  1. Normalized quantities (digits AND spelled-out numbers like "two" -> 2,
     plus simple SI unit conversions such as "1 km" == "1000 m", "1.5 h" == "90 min").
  2. Negation polarity (recognizing simple double-negation cancellation such as
     "not unsafe" -> positive polarity).
  3. Quantifier / scope tokens ("all", "some", "none", "at least", "at most").
  4. Capitalized named entities (excluding sentence-initial words).

Designed to be a *strong, honest* baseline that does NOT trivially reject
every spelled-out number or unit conversion.
"""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

import numpy as np

_NUMBER_WORDS: dict[str, float] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
    "twenty-five": 25,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "hundred": 100,
    "thousand": 1000,
}

# Map common units into canonical (dimension, scale_to_base).
_UNIT_CANONICAL: dict[str, tuple[str, float]] = {
    "mm": ("length", 0.001),
    "cm": ("length", 0.01),
    "m": ("length", 1.0),
    "meter": ("length", 1.0),
    "meters": ("length", 1.0),
    "km": ("length", 1000.0),
    "mile": ("length", 1609.34),
    "miles": ("length", 1609.34),
    "mg": ("mass", 0.001),
    "g": ("mass", 1.0),
    "gram": ("mass", 1.0),
    "grams": ("mass", 1.0),
    "kg": ("mass", 1000.0),
    "lb": ("mass", 453.592),
    "ml": ("volume", 0.001),
    "l": ("volume", 1.0),
    "liter": ("volume", 1.0),
    "liters": ("volume", 1.0),
    "gallon": ("volume", 3.78541),
    "gallons": ("volume", 3.78541),
    "ms": ("time", 0.001),
    "s": ("time", 1.0),
    "sec": ("time", 1.0),
    "second": ("time", 1.0),
    "seconds": ("time", 1.0),
    "min": ("time", 60.0),
    "minute": ("time", 60.0),
    "minutes": ("time", 60.0),
    "h": ("time", 3600.0),
    "hr": ("time", 3600.0),
    "hour": ("time", 3600.0),
    "hours": ("time", 3600.0),
    "kb": ("data", 1e3),
    "mb": ("data", 1e6),
    "gb": ("data", 1e9),
    "byte": ("data", 1.0),
    "bytes": ("data", 1.0),
    "w": ("power", 1.0),
    "watt": ("power", 1.0),
    "watts": ("power", 1.0),
    "kw": ("power", 1000.0),
}

_NEG_TOKENS = {"not", "never", "no", "none", "neither", "cannot", "can't", "don't", "doesn't", "won't", "without"}
_NEG_PREFIXES = ("un", "in", "im", "ir", "non-", "dis")
_NEG_PREFIX_ALLOW = {
    "unsafe", "invalid", "unsuitable", "incompatible", "impermissible",
    "uneditable", "unreliable", "unnecessary", "unhelpful", "unacceptable",
    "ineffective", "inconsistent", "non-essential", "unimportant", "unwise",
    "inadvisable", "inappropriate", "imprudent", "unbeneficial", "indispensable",
    "unencrypted", "unmounted", "unfreeze", "unlock", "decompress", "decode",
    "unmount", "dislike", "disable", "non-binding",
}

_QUANTIFIERS = {
    "all", "every", "each", "some", "any", "none", "no", "most",
    "always", "sometimes", "occasionally", "never", "only", "exclusively",
    "few", "several", "many",
}

_QTY_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*([a-zA-Z]+)?\b")
_WORD_NUM_RE = re.compile(
    r"\b(" + "|".join(sorted(_NUMBER_WORDS.keys(), key=len, reverse=True)) + r")\b", re.I
)
_ENTITY_STOP = {
    "I", "The", "A", "An", "How", "What", "Why", "When", "Where", "Who", "Which",
    "Is", "Are", "Was", "Were", "Do", "Does", "Did", "Can", "Could", "Should",
    "Will", "Would", "List", "Give", "Write", "Explain", "Compare", "Summarize",
    "Calculate", "Compute", "Convert", "Show", "Find", "Set", "Check", "Outline",
    "Describe", "Draft", "Plan", "Share", "Name", "Keep", "Make", "Return", "Allow",
    "Suggest", "Design", "Generate", "Provide", "Recommend", "Estimate", "Measure",
    "Verify", "Archive", "Select", "Trigger", "Ensure", "Print", "Warn", "Accept",
    "Highlight", "Include", "Filter", "Delete", "Notify", "Require", "Configure",
    "Schedule", "Train", "Store", "Limit", "Dilute", "Apply", "Choose", "Pack",
    "Bake", "Track", "Pour", "Simmer", "Clear", "Export", "Break", "Center", "Without",
    "Before", "After", "During", "Using", "For", "With", "Given", "To", "At", "In", "On",
}


def extract_quantities(text: str) -> tuple[list[tuple[str, float]], list[float]]:
    """Return canonicalized (dimension, base_value) tuples and standalone numbers."""
    unit_vals: list[tuple[str, float]] = []
    plain_nums: list[float] = []
    low = text.lower()

    for m in _QTY_RE.finditer(low):
        val = float(m.group(1))
        unit = (m.group(2) or "").lower()
        if unit in _UNIT_CANONICAL:
            dim, scale = _UNIT_CANONICAL[unit]
            unit_vals.append((dim, val * scale))
        else:
            plain_nums.append(val)

    for m in _WORD_NUM_RE.finditer(low):
        word = m.group(1).lower()
        plain_nums.append(float(_NUMBER_WORDS[word]))

    return unit_vals, plain_nums


def negation_parity(text: str) -> int:
    """Count explicit and morphological negations modulo 2 (0=affirmed, 1=negated)."""
    tokens = re.findall(r"[a-zA-Z0-9'-]+", text.lower())
    count = 0
    for tok in tokens:
        if tok in _NEG_TOKENS:
            count += 1
        elif tok in _NEG_PREFIX_ALLOW:
            count += 1
    return count % 2


def extract_quantifiers(text: str) -> set[str]:
    """Extract normalized quantifier tokens from a prompt."""
    tokens = set(re.findall(r"[a-z]+", text.lower()))
    found = tokens & _QUANTIFIERS
    low = text.lower()
    if "at least" in low:
        found.add("at_least")
    if "at most" in low:
        found.add("at_most")
    if "more than" in low or "no fewer than" in low:
        found.add("more_than")
    if "less than" in low or "fewer than" in low or "no more than" in low:
        found.add("less_than")
    return found


def extract_entities(text: str) -> set[str]:
    """Extract capitalized proper-noun-like tokens (ignoring common sentence starters)."""
    tokens = re.findall(r"\b[A-Z][a-zA-Z0-9+.-]*\b", text)
    return {t for t in tokens if t not in _ENTITY_STOP and len(t) > 1}


def _numbers_match(a: list[float], b: list[float], rel_tol: float = 1e-3) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(sorted(a), sorted(b)):
        if not math.isclose(x, y, rel_tol=rel_tol, abs_tol=1e-6):
            return False
    return True


def _unit_vals_match(
    a: list[tuple[str, float]], b: list[tuple[str, float]], rel_tol: float = 1e-2
) -> bool:
    if len(a) != len(b):
        return False
    sa = sorted(a, key=lambda t: (t[0], t[1]))
    sb = sorted(b, key=lambda t: (t[0], t[1]))
    for (da, va), (db, vb) in zip(sa, sb):
        if da != db or not math.isclose(va, vb, rel_tol=rel_tol, abs_tol=1e-5):
            return False
    return True


class RuleBaselineVerifier:
    """Deterministic guard checking quantities, units, negation, quantifiers, entities."""

    def explain(self, prompt_a: str, prompt_b: str) -> dict[str, Any]:
        """Return pass/fail flags for each linguistic check and final probability."""
        ua, na = extract_quantities(prompt_a)
        ub, nb = extract_quantities(prompt_b)
        units_ok = _unit_vals_match(ua, ub)
        nums_ok = _numbers_match(na, nb)
        neg_ok = negation_parity(prompt_a) == negation_parity(prompt_b)
        quant_ok = extract_quantifiers(prompt_a) == extract_quantifiers(prompt_b)
        ent_ok = extract_entities(prompt_a) == extract_entities(prompt_b)

        checks = {
            "units_match": units_ok,
            "numbers_match": nums_ok,
            "negation_match": neg_ok,
            "quantifiers_match": quant_ok,
            "entities_match": ent_ok,
        }
        all_ok = all(checks.values())
        # Smooth score so AUROC/AUPRC curves have meaningful ordering while keeping 0.5 boundary crisp.
        passed = sum(1 for v in checks.values() if v)
        score = 0.92 if all_ok else (0.08 + 0.08 * passed)
        return {"probability": float(score), "accepted": all_ok, "checks": checks}

    def predict_proba(self, prompt_a: str, prompt_b: str) -> float:
        return float(self.explain(prompt_a, prompt_b)["probability"])

    def predict_proba_batch(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        return np.array([self.predict_proba(a, b) for a, b in pairs], dtype=np.float32)
