"""Data schema, family constants, and JSONL serialization helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

NON_EQUIVALENT_FAMILIES: tuple[str, ...] = (
    "negation",
    "numeric",
    "date_time",
    "unit",
    "entity_swap",
    "quantifier",
    "antonym",
)

EQUIVALENT_REWRITE_FAMILIES: tuple[str, ...] = (
    "eq_number_word",
    "eq_unit_conv",
    "eq_word_order",
    "eq_double_neg",
)

ALL_PERTURB_FAMILIES: tuple[str, ...] = NON_EQUIVALENT_FAMILIES + EQUIVALENT_REWRITE_FAMILIES


@dataclass(frozen=True)
class PromptPair:
    """Canonical representation of a labeled prompt pair across all datasets."""

    pair_id: str
    prompt_a: str
    prompt_b: str
    label: int  # 1 = EQUIVALENT, 0 = NON-EQUIVALENT
    source: str  # "qqp" | "paws" | "stsb" | "perturb" | "handwritten" | "timesensitive"
    family: str  # perturbation family, "paraphrase", "adversarial_swap", etc.
    source_question_id: str
    qid_a: str | None = None
    qid_b: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.label not in (0, 1):
            raise ValueError(f"label must be 0 or 1, got {self.label!r} for {self.pair_id}")
        if not self.prompt_a.strip() or not self.prompt_b.strip():
            raise ValueError(f"prompts must be non-empty for {self.pair_id}")


def save_pairs_jsonl(pairs: Iterable[PromptPair], path: str | Path) -> Path:
    """Write PromptPair records to a UTF-8 JSONL file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(asdict(pair), ensure_ascii=False) + "\n")
    return out


def load_pairs_jsonl(path: str | Path) -> list[PromptPair]:
    """Read PromptPair records from a UTF-8 JSONL file."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Pairs JSONL file not found: {in_path}")
    pairs: list[PromptPair] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "metadata" not in obj or obj["metadata"] is None:
                obj["metadata"] = {}
            try:
                pairs.append(PromptPair(**obj))
            except TypeError as exc:
                raise ValueError(f"Invalid record at {in_path}:{line_no}: {exc}") from exc
    return pairs
