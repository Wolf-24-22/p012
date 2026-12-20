"""Interpretable rule-based guard baselines (`strict` content-word set vs `legacy`).

Two modes are exposed so both the original and strengthened guards can be
compared side-by-side:
  - `mode="strict"` (default):
      1. Lowercases both prompts.
      2. Normalizes spelled-out numbers (`"three"` -> `"3"`) and canonical
         quantities (`1 km` == `1000 m` when paired with units).
      3. Preserves ALL negation cues (explicit + implicit) and quantifiers as
         protected tokens (never stripped as stopwords).
      4. Strips standard English stopwords and compares **content-word SETS**
         (order-invariant). Treats ANY unmatched content word, number, unit,
         or negation cue as a mismatch (`accepted=False`).
  - `mode="legacy"`:
      Original heuristic checking only extracted quantities, negation parity,
      quantifiers, and capitalized proper nouns.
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
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "twenty-four": 24,
    "twenty-five": 25,
    "thirty": 30,
    "forty": 40,
    "forty-eight": 48,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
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
    "inch": ("length", 0.0254),
    "inches": ("length", 0.0254),
    "foot": ("length", 0.3048),
    "feet": ("length", 0.3048),
    "yard": ("length", 0.9144),
    "yards": ("length", 0.9144),
    "mile": ("length", 1609.34),
    "miles": ("length", 1609.34),
    "mg": ("mass", 0.001),
    "g": ("mass", 1.0),
    "gram": ("mass", 1.0),
    "grams": ("mass", 1.0),
    "kg": ("mass", 1000.0),
    "oz": ("mass", 28.3495),
    "lb": ("mass", 453.592),
    "ml": ("volume", 0.001),
    "l": ("volume", 1.0),
    "liter": ("volume", 1.0),
    "liters": ("volume", 1.0),
    "tsp": ("volume", 0.00492892),
    "tbsp": ("volume", 0.0147868),
    "quart": ("volume", 0.946353),
    "quarts": ("volume", 0.946353),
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
    "byte": ("data", 1.0),
    "bytes": ("data", 1.0),
    "kb": ("data", 1e3),
    "mb": ("data", 1e6),
    "gb": ("data", 1e9),
    "w": ("power", 1.0),
    "watt": ("power", 1.0),
    "watts": ("power", 1.0),
    "kw": ("power", 1000.0),
}

_NEG_TOKENS = {
    "not", "never", "no", "none", "neither", "cannot", "can't", "don't",
    "doesn't", "didn't", "won't", "wouldn't", "shouldn't", "couldn't",
    "isn't", "aren't", "wasn't", "weren't", "without", "avoid", "avoiding",
    "skip", "skipping", "refrain", "refraining", "forbid", "prohibit",
    "fail", "failing", "stop", "stopping", "prevent", "preventing",
    "omit", "omitting", "lack", "lacking", "rarely", "seldom", "hardly",
    "barely", "refuse", "refusing", "reject", "rejecting", "exempt",
}
_NEG_PREFIX_ALLOW = {
    "unsafe", "invalid", "unsuitable", "incompatible", "impermissible",
    "uneditable", "unreliable", "unnecessary", "unhelpful", "unacceptable",
    "ineffective", "inconsistent", "non-essential", "unimportant", "unwise",
    "inadvisable", "inappropriate", "imprudent", "unbeneficial", "indispensable",
    "unencrypted", "unmounted", "unfreeze", "unlock", "decompress", "decode",
    "unmount", "dislike", "disable", "non-binding", "unfeasible", "inaccurate",
    "unstable", "optional",
}

_QUANTIFIERS = {
    "all", "every", "each", "some", "any", "none", "no", "most",
    "always", "sometimes", "occasionally", "never", "only", "exclusively",
    "few", "several", "many", "both", "either", "neither",
}

# Standard English function/stop words — deliberately EXCLUDES negation cues,
# quantifiers, numbers, and directional/temporal words (e.g. before/after/under/over).
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am", "be", "been", "being",
    "do", "does", "did", "have", "has", "had", "can", "could", "will", "would",
    "shall", "should", "may", "might", "must", "to", "of", "in", "on", "at",
    "by", "for", "from", "with", "as", "into", "about", "that", "this", "these",
    "those", "it", "its", "they", "them", "their", "we", "our", "you", "your",
    "i", "me", "my", "he", "she", "his", "her", "and", "or", "but", "if",
    "when", "where", "how", "what", "which", "who", "whom", "why", "there",
    "here", "than", "so", "such", "also", "just", "very", "too", "please",
    "tell", "explain", "describe", "give", "list", "show", "provide", "summarize",
    "outline", "what's", "how's", "it's", "let", "us", "would", "there's",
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


def extract_negation_cues(text: str) -> set[str]:
    """Extract all explicit, implicit, and morphological negation tokens."""
    tokens = re.findall(r"[a-zA-Z0-9'-]+", text.lower())
    return {t for t in tokens if t in _NEG_TOKENS or t in _NEG_PREFIX_ALLOW}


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


def extract_content_tokens(text: str) -> tuple[set[str], set[str], set[str]]:
    """Lowercase prompt and return `(content_words, normalized_numbers, negation_cues)`.

    Spelled-out numbers (e.g. `"three"`, `"twenty-five"`) are normalized into canonical
    number strings (`"3"`, `"25"`) inside `normalized_numbers` and excluded from
    `content_words` so `"3"` vs `"three"` matches cleanly. Stopwords are ignored.
    """
    low = text.lower()
    # Replace multi-word compound number words cleanly first.
    low = re.sub(r"\bone\s+hundred\b", "100", low)
    raw_tokens = re.findall(r"[a-z0-9]+(?:['.-][a-z0-9]+)*", low)

    content: set[str] = set()
    numbers: set[str] = set()
    neg_cues: set[str] = set()

    for tok in raw_tokens:
        if tok in _NUMBER_WORDS:
            val = _NUMBER_WORDS[tok]
            numbers.add(str(int(val)) if float(val).is_integer() else str(val))
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?", tok):
            val = float(tok)
            numbers.add(str(int(val)) if val.is_integer() else str(val))
            continue
        if tok in _NEG_TOKENS or tok in _NEG_PREFIX_ALLOW:
            neg_cues.add(tok)
            content.add(tok)
            continue
        if tok in _STOPWORDS:
            continue
        content.add(tok)

    return content, numbers, neg_cues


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
    """Deterministic linguistic guard (`mode='strict'` content-word sets or `mode='legacy'`)."""

    def __init__(self, mode: str = "strict") -> None:
        if mode not in {"strict", "legacy"}:
            raise ValueError(f"Unknown RuleBaselineVerifier mode: {mode!r}")
        self.mode = mode

    def _explain_legacy(self, prompt_a: str, prompt_b: str) -> dict[str, Any]:
        ua, na = extract_quantities(prompt_a)
        ub, nb = extract_quantities(prompt_b)
        checks = {
            "units_match": _unit_vals_match(ua, ub),
            "numbers_match": _numbers_match(na, nb),
            "negation_match": negation_parity(prompt_a) == negation_parity(prompt_b),
            "quantifiers_match": extract_quantifiers(prompt_a) == extract_quantifiers(prompt_b),
            "entities_match": extract_entities(prompt_a) == extract_entities(prompt_b),
        }
        all_ok = all(checks.values())
        passed = sum(1 for v in checks.values() if v)
        score = 0.92 if all_ok else (0.08 + 0.08 * passed)
        return {"probability": float(score), "accepted": all_ok, "checks": checks}

    def _explain_strict(self, prompt_a: str, prompt_b: str) -> dict[str, Any]:
        ca, na, nega = extract_content_tokens(prompt_a)
        cb, nb, negb = extract_content_tokens(prompt_b)
        union_c = ca | cb
        content_jaccard = (len(ca & cb) / len(union_c)) if union_c else 1.0
        content_ok = ca == cb
        numbers_ok = na == nb
        neg_ok = nega == negb
        all_ok = content_ok and numbers_ok and neg_ok
        # Continuous score: 0.95 when exact set+number+negation match, otherwise scaled Jaccard below 0.5.
        if all_ok:
            score = 0.95
        elif not numbers_ok or not neg_ok:
            score = 0.05 + 0.25 * content_jaccard
        else:
            score = 0.10 + 0.35 * content_jaccard
        return {
            "probability": float(score),
            "accepted": all_ok,
            "checks": {
                "content_sets_match": content_ok,
                "numbers_match": numbers_ok,
                "negation_cues_match": neg_ok,
                "unmatched_a_minus_b": sorted(ca - cb),
                "unmatched_b_minus_a": sorted(cb - ca),
            },
        }

    def explain(self, prompt_a: str, prompt_b: str) -> dict[str, Any]:
        if self.mode == "legacy":
            return self._explain_legacy(prompt_a, prompt_b)
        return self._explain_strict(prompt_a, prompt_b)

    def predict_proba(self, prompt_a: str, prompt_b: str) -> float:
        return float(self.explain(prompt_a, prompt_b)["probability"])

    def predict_proba_batch(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        return np.array([self.predict_proba(a, b) for a, b in pairs], dtype=np.float32)
