"""PAWS (Paraphrase Adversaries from Word Scrambling) loader."""

from __future__ import annotations

import csv
from pathlib import Path

from data import PromptPair

PAWS_DOWNLOAD_INSTRUCTIONS = """\
PAWS file not found: {path}

To obtain PAWS locally:
  1. Download `paws_wiki_labeled_final` TSV files from:
     - https://github.com/google-research-datasets/paws
     - Or Hugging Face: `datasets.load_dataset("paws", "labeled_final")`
  2. Save the TSV file (columns: id, sentence1, sentence2, label) to `{path}`.
  3. Re-run with `--paws-path {path}` (or call `load_paws_from_hf()`).
"""


def load_paws(path: str | Path, *, max_rows: int | None = None) -> list[PromptPair]:
    """Load PAWS adversarial word-swap pairs from a local TSV file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(PAWS_DOWNLOAD_INSTRUCTIONS.format(path=file_path))

    pairs: list[PromptPair] = []
    with file_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"sentence1", "sentence2", "label"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"PAWS file {file_path} missing required columns {sorted(required)}; "
                f"found {reader.fieldnames}"
            )
        for idx, row in enumerate(reader):
            if max_rows is not None and len(pairs) >= max_rows:
                break
            s1 = (row.get("sentence1") or "").strip()
            s2 = (row.get("sentence2") or "").strip()
            lbl_raw = (row.get("label") or "").strip()
            if not s1 or not s2 or lbl_raw not in {"0", "1"}:
                continue
            label = int(lbl_raw)
            row_id = (row.get("id") or str(idx)).strip()
            pairs.append(
                PromptPair(
                    pair_id=f"paws_{row_id}",
                    prompt_a=s1,
                    prompt_b=s2,
                    label=label,
                    source="paws",
                    family="paws_paraphrase" if label == 1 else "paws_adversarial_swap",
                    source_question_id=f"paws_src_{row_id}",
                )
            )
    return pairs


def load_paws_from_hf(split: str = "validation", *, max_rows: int | None = None) -> list[PromptPair]:
    """Optional Hugging Face datasets loader for PAWS labeled_final."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Install `datasets` (`pip install datasets`) to load PAWS from HF.") from exc

    ds = load_dataset("google-research-datasets/paws", "labeled_final", split=split)
    pairs: list[PromptPair] = []
    for idx, row in enumerate(ds):
        if max_rows is not None and len(pairs) >= max_rows:
            break
        label = int(row["label"])
        s1 = str(row["sentence1"]).strip()
        s2 = str(row["sentence2"]).strip()
        if not s1 or not s2 or label not in (0, 1):
            continue
        row_id = row.get("id", idx)
        pairs.append(
            PromptPair(
                pair_id=f"paws_{split}_{row_id}",
                prompt_a=s1,
                prompt_b=s2,
                label=label,
                source="paws",
                family="paws_paraphrase" if label == 1 else "paws_adversarial_swap",
                source_question_id=f"paws_{split}_{row_id}",
            )
        )
    return pairs
