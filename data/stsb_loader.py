"""STS-B loader mapping graded similarity scores to strict binary equivalence.

Documented cutoff rule (see docs/LABELING_RULE.md):
- score >= pos_cutoff (default 4.5) -> label = 1 (EQUIVALENT)
- score <= neg_cutoff (default 3.0) -> label = 0 (NON-EQUIVALENT)
- neg_cutoff < score < pos_cutoff   -> DROPPED (ambiguous gray zone)
"""

from __future__ import annotations

import csv
from pathlib import Path

from data import PromptPair

DEFAULT_POS_CUTOFF = 4.5
DEFAULT_NEG_CUTOFF = 3.0

STSB_DOWNLOAD_INSTRUCTIONS = """\
STS-B file not found: {path}

To obtain STS-B locally:
  1. Download GLUE STS-B TSV files:
     - https://dl.fbaipublicfiles.com/glue/data/STS-B.zip
     - Or Hugging Face: `datasets.load_dataset("glue", "stsb")`
  2. Save the TSV file (columns: sentence1, sentence2, score) to `{path}`.
  3. Re-run with `--stsb-path {path}` (or call `load_stsb_from_hf()`).
"""


def map_stsb_score(
    score: float,
    *,
    pos_cutoff: float = DEFAULT_POS_CUTOFF,
    neg_cutoff: float = DEFAULT_NEG_CUTOFF,
) -> int | None:
    """Map an STS-B [0, 5] score to 1, 0, or None (dropped gray zone)."""
    if score >= pos_cutoff:
        return 1
    if score <= neg_cutoff:
        return 0
    return None


def load_stsb(
    path: str | Path,
    *,
    pos_cutoff: float = DEFAULT_POS_CUTOFF,
    neg_cutoff: float = DEFAULT_NEG_CUTOFF,
    max_rows: int | None = None,
) -> list[PromptPair]:
    """Load STS-B pairs from a local TSV file, dropping gray-zone scores."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(STSB_DOWNLOAD_INSTRUCTIONS.format(path=file_path))

    pairs: list[PromptPair] = []
    with file_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"sentence1", "sentence2", "score"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"STS-B file {file_path} missing required columns {sorted(required)}; "
                f"found {reader.fieldnames}"
            )
        for idx, row in enumerate(reader):
            if max_rows is not None and len(pairs) >= max_rows:
                break
            s1 = (row.get("sentence1") or "").strip()
            s2 = (row.get("sentence2") or "").strip()
            score_raw = (row.get("score") or "").strip()
            if not s1 or not s2 or not score_raw:
                continue
            try:
                score = float(score_raw)
            except ValueError:
                continue
            label = map_stsb_score(score, pos_cutoff=pos_cutoff, neg_cutoff=neg_cutoff)
            if label is None:
                continue
            row_id = (row.get("index") or str(idx)).strip()
            pairs.append(
                PromptPair(
                    pair_id=f"stsb_{row_id}",
                    prompt_a=s1,
                    prompt_b=s2,
                    label=label,
                    source="stsb",
                    family="stsb_high_sim" if label == 1 else "stsb_low_sim",
                    source_question_id=f"stsb_src_{row_id}",
                    metadata={
                        "raw_score": score,
                        "pos_cutoff": pos_cutoff,
                        "neg_cutoff": neg_cutoff,
                    },
                )
            )
    return pairs


def load_stsb_from_hf(
    split: str = "validation",
    *,
    pos_cutoff: float = DEFAULT_POS_CUTOFF,
    neg_cutoff: float = DEFAULT_NEG_CUTOFF,
    max_rows: int | None = None,
) -> list[PromptPair]:
    """Optional Hugging Face datasets loader for GLUE STS-B."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Install `datasets` (`pip install datasets`) to load STS-B from HF.") from exc

    ds = load_dataset("nyu-mll/glue", "stsb", split=split)
    pairs: list[PromptPair] = []
    for idx, row in enumerate(ds):
        if max_rows is not None and len(pairs) >= max_rows:
            break
        label = map_stsb_score(float(row["label"]), pos_cutoff=pos_cutoff, neg_cutoff=neg_cutoff)
        if label is None:
            continue
        s1 = str(row["sentence1"]).strip()
        s2 = str(row["sentence2"]).strip()
        if not s1 or not s2:
            continue
        row_id = row.get("idx", idx)
        pairs.append(
            PromptPair(
                pair_id=f"stsb_{split}_{row_id}",
                prompt_a=s1,
                prompt_b=s2,
                label=label,
                source="stsb",
                family="stsb_high_sim" if label == 1 else "stsb_low_sim",
                source_question_id=f"stsb_{split}_{row_id}",
                metadata={"raw_score": float(row["label"])},
            )
        )
    return pairs
