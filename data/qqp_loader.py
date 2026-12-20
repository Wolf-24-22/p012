"""Quora Question Pairs (QQP) loader with qid1/qid2 preservation.

Preserving qid1 and qid2 is essential so `data.splits` can group by connected
components of duplicate question IDs and eliminate transitive leakage.
"""

from __future__ import annotations

import csv
from pathlib import Path

from data import PromptPair

QQP_DOWNLOAD_INSTRUCTIONS = """\
QQP file not found: {path}

To obtain QQP locally:
  1. Download the Quora Question Pairs TSV/CSV from Kaggle or GLUE:
     - GLUE QQP: https://dl.fbaipublicfiles.com/glue/data/QQP-clean.zip
     - Or Hugging Face: `datasets.load_dataset("glue", "qqp")`
  2. Save the file (columns: id, qid1, qid2, question1, question2, is_duplicate)
     to `{path}` (TSV or CSV).
  3. Re-run with `--qqp-path {path}` (or call `load_qqp_from_hf()`).
"""


def load_qqp(
    path: str | Path,
    *,
    max_rows: int | None = None,
    delimiter: str | None = None,
) -> list[PromptPair]:
    """Load QQP pairs from a local TSV or CSV file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(QQP_DOWNLOAD_INSTRUCTIONS.format(path=file_path))

    delim = delimiter or ("\t" if file_path.suffix.lower() in {".tsv", ".txt"} else ",")
    pairs: list[PromptPair] = []
    with file_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter=delim)
        required = {"question1", "question2", "is_duplicate"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"QQP file {file_path} missing required columns {sorted(required)}; "
                f"found {reader.fieldnames}"
            )
        for idx, row in enumerate(reader):
            if max_rows is not None and len(pairs) >= max_rows:
                break
            q1 = (row.get("question1") or "").strip()
            q2 = (row.get("question2") or "").strip()
            lbl_raw = (row.get("is_duplicate") or "").strip()
            if not q1 or not q2 or lbl_raw not in {"0", "1"}:
                continue
            label = int(lbl_raw)
            row_id = (row.get("id") or str(idx)).strip()
            qid1 = (row.get("qid1") or f"qqp_q1_{idx}").strip()
            qid2 = (row.get("qid2") or f"qqp_q2_{idx}").strip()
            pairs.append(
                PromptPair(
                    pair_id=f"qqp_{row_id}",
                    prompt_a=q1,
                    prompt_b=q2,
                    label=label,
                    source="qqp",
                    family="qqp_paraphrase" if label == 1 else "qqp_negative",
                    source_question_id=f"qqp_qid_{qid1}",
                    qid_a=f"qqp_{qid1}",
                    qid_b=f"qqp_{qid2}",
                )
            )
    return pairs


def _question_hash_id(text: str) -> str:
    import hashlib
    import re

    norm = re.sub(r"\s+", " ", text.strip().lower())
    return "qqp_h_" + hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def load_qqp_from_hf(split: str = "train", *, max_rows: int | None = None) -> list[PromptPair]:
    """Optional Hugging Face datasets loader for GLUE QQP.

    Assigns deterministic normalized-text hash IDs to `qid_a`/`qid_b` when GLUE
    omits raw Quora question IDs so `data.splits` still groups duplicate
    questions into connected components via Union-Find.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Install `datasets` (`pip install datasets`) to load QQP from HF.") from exc

    ds = load_dataset("nyu-mll/glue", "qqp", split=split)
    pairs: list[PromptPair] = []
    for idx, row in enumerate(ds):
        if max_rows is not None and len(pairs) >= max_rows:
            break
        label = int(row["label"])
        if label not in (0, 1):
            continue
        q1 = str(row["question1"]).strip()
        q2 = str(row["question2"]).strip()
        if not q1 or not q2:
            continue
        row_id = row.get("idx", idx)
        qa = _question_hash_id(q1)
        qb = _question_hash_id(q2)
        pairs.append(
            PromptPair(
                pair_id=f"qqp_{split}_{row_id}",
                prompt_a=q1,
                prompt_b=q2,
                label=label,
                source="qqp",
                family="qqp_paraphrase" if label == 1 else "qqp_negative",
                source_question_id=qa,
                qid_a=qa,
                qid_b=qb,
            )
        )
    return pairs
