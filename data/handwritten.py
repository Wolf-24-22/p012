"""Loader, blind audit sheet exporter, and two-annotator agreement tooling.

Protocol (docs/PROTOCOL.md):
  1. Export a blind CSV via `export_blind_audit_sheet()` (or CLI `export-blind`).
     Draft `label` and `family` columns are STRICTLY hidden from annotators.
  2. Two independent annotators fill in `annotator_label` (0 or 1).
  3. Compute raw percent agreement and Cohen's kappa between the two annotators
     via `compute_inter_annotator_agreement()` (or CLI `score-agreement`).
  4. Adjudicate disagreements, update `data/handwritten_pairs.jsonl`, and FREEZE it.
     NEVER pass these pairs into training, early stopping, or threshold tuning.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

from data import ALL_PERTURB_FAMILIES, PromptPair, load_pairs_jsonl

DEFAULT_HANDWRITTEN_PATH = Path("data/handwritten_pairs.jsonl")
BLIND_AUDIT_COLUMNS: tuple[str, ...] = (
    "pair_id",
    "prompt_a",
    "prompt_b",
    "annotator_label",
    "notes",
)


def _interpret_kappa(kappa: float) -> str:
    if kappa < 0.0:
        return "poor"
    if kappa < 0.20:
        return "slight"
    if kappa < 0.40:
        return "fair"
    if kappa < 0.60:
        return "moderate"
    if kappa < 0.80:
        return "substantial"
    return "almost_perfect"


def load_handwritten_pairs(
    path: str | Path = DEFAULT_HANDWRITTEN_PATH,
    *,
    min_count: int = 200,
    check_families: bool = True,
) -> list[PromptPair]:
    """Load and validate the held-out handwritten prompt pairs.

    NEVER pass these pairs into training, early stopping, or threshold tuning.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Handwritten held-out file not found: {file_path}. "
            "Supply data/handwritten_pairs.jsonl or run the generator script."
        )

    pairs = load_pairs_jsonl(file_path)
    if len(pairs) < min_count:
        raise ValueError(
            f"Handwritten held-out set must contain at least {min_count} pairs, "
            f"found {len(pairs)} in {file_path}."
        )
    if check_families:
        present = {p.family for p in pairs}
        missing = [fam for fam in ALL_PERTURB_FAMILIES if fam not in present]
        if missing:
            raise ValueError(
                f"Handwritten held-out set missing required families: {missing}"
            )
    return pairs


def export_blind_audit_sheet(
    pairs: list[PromptPair],
    output_csv: str | Path,
    *,
    sample_size: int = 200,
    public_pairs: list[PromptPair] | None = None,
    public_sample_size: int = 100,
    seed: int = 42,
    shuffle: bool = True,
) -> Path:
    """Write a stratified blind CSV strictly hiding draft `label`, `family`, and `source`.

    When `public_pairs` (QQP/PAWS-derived) are provided, adds a stratified sample
    of up to `public_sample_size` (default 100) pairs shuffled blindly into the
    sheet so public-dataset label noise is measured alongside the handwritten set.
    """
    if not pairs:
        raise ValueError("Cannot export blind audit sheet from empty pair list.")

    rng = random.Random(seed)

    def _stratified_sample(items: list[PromptPair], k: int) -> list[PromptPair]:
        if k <= 0 or not items:
            return []
        if k >= len(items):
            return list(items)
        by_key: dict[str, list[PromptPair]] = defaultdict(list)
        for p in items:
            by_key[f"{p.source}:{p.family}:{p.label}"].append(p)
        for lst in by_key.values():
            rng.shuffle(lst)
        picked: list[PromptPair] = []
        keys = sorted(by_key.keys())
        while len(picked) < k:
            added = False
            for key in keys:
                if by_key[key] and len(picked) < k:
                    picked.append(by_key[key].pop())
                    added = True
            if not added:
                break
        return picked

    selected = _stratified_sample(pairs, sample_size)
    if public_pairs:
        selected.extend(_stratified_sample(public_pairs, public_sample_size))

    if shuffle:
        rng.shuffle(selected)

    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(BLIND_AUDIT_COLUMNS))
        writer.writeheader()
        for pair in selected:
            writer.writerow(
                {
                    "pair_id": pair.pair_id,
                    "prompt_a": pair.prompt_a,
                    "prompt_b": pair.prompt_b,
                    "annotator_label": "",
                    "notes": "",
                }
            )
    return out


def load_annotator_sheet(csv_path: str | Path) -> dict[str, int]:
    """Load completed blind CSV annotations mapping `pair_id -> 0 | 1`."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Annotator sheet not found: {path}")

    labels: dict[str, int] = {}
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not {"pair_id", "annotator_label"}.issubset(
            set(reader.fieldnames)
        ):
            raise ValueError(
                f"Annotator sheet {path} must contain columns 'pair_id' and 'annotator_label'; "
                f"found {reader.fieldnames}"
            )
        for line_no, row in enumerate(reader, start=2):
            pid = (row.get("pair_id") or "").strip()
            raw = (row.get("annotator_label") or "").strip()
            if not pid:
                continue
            if raw not in {"0", "1"}:
                raise ValueError(
                    f"Invalid or missing annotator_label {raw!r} for pair_id={pid!r} "
                    f"at {path}:{line_no} (expected '0' or '1')."
                )
            labels[pid] = int(raw)
    if not labels:
        raise ValueError(f"No valid annotations found in {path}")
    return labels


def compute_inter_annotator_agreement(
    annotator_a: Mapping[str, int],
    annotator_b: Mapping[str, int],
    *,
    pairs: list[PromptPair] | None = None,
) -> dict[str, Any]:
    """Compute raw agreement and Cohen's kappa between two independent annotators."""
    shared = sorted(set(annotator_a.keys()) & set(annotator_b.keys()))
    if not shared:
        raise ValueError("No overlapping pair_ids between annotator_a and annotator_b.")

    vals_a: list[int] = []
    vals_b: list[int] = []
    disagreements: list[str] = []
    for pid in shared:
        la = int(annotator_a[pid])
        lb = int(annotator_b[pid])
        if la not in (0, 1) or lb not in (0, 1):
            raise ValueError(f"Labels for {pid} must be 0 or 1, got ({la}, {lb})")
        vals_a.append(la)
        vals_b.append(lb)
        if la != lb:
            disagreements.append(pid)

    n = len(shared)
    agree = n - len(disagreements)
    p_o = agree / n
    ca = Counter(vals_a)
    cb = Counter(vals_b)
    p_e = (ca[0] * cb[0] + ca[1] * cb[1]) / (n * n)
    kappa = 1.0 if p_e == 1.0 else (p_o - p_e) / (1.0 - p_e)

    confusion = {
        "a0_b0": sum(1 for a, b in zip(vals_a, vals_b) if a == 0 and b == 0),
        "a0_b1": sum(1 for a, b in zip(vals_a, vals_b) if a == 0 and b == 1),
        "a1_b0": sum(1 for a, b in zip(vals_a, vals_b) if a == 1 and b == 0),
        "a1_b1": sum(1 for a, b in zip(vals_a, vals_b) if a == 1 and b == 1),
    }

    report: dict[str, Any] = {
        "n_checked": n,
        "raw_agreement": p_o,
        "cohens_kappa": kappa,
        "kappa_interpretation": _interpret_kappa(kappa),
        "confusion": confusion,
        "disagreement_count": len(disagreements),
        "disagreement_pair_ids": disagreements,
    }

    if pairs is not None:
        fam_map = {p.pair_id: p.family for p in pairs}
        src_map = {p.pair_id: p.source for p in pairs}
        lbl_map = {p.pair_id: p.label for p in pairs}
        by_fam: dict[str, list[tuple[int, int]]] = defaultdict(list)
        by_src: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        for pid, la, lb in zip(shared, vals_a, vals_b):
            if pid in fam_map:
                by_fam[fam_map[pid]].append((la, lb))
            if pid in src_map:
                by_src[src_map[pid]].append((la, lb, lbl_map[pid]))
        report["per_family"] = {
            fam: {
                "count": len(items),
                "agreement": sum(1 for a, b in items if a == b) / len(items),
                "disagreements": sum(1 for a, b in items if a != b),
            }
            for fam, items in sorted(by_fam.items())
        }
        report["by_source"] = {
            src: {
                "count": len(items),
                "annotator_agreement": sum(1 for a, b, _ in items if a == b) / len(items),
                "label_noise_rate_vs_a": sum(1 for a, _, orig in items if a != orig) / len(items),
                "label_noise_rate_vs_b": sum(1 for _, b, orig in items if b != orig) / len(items),
            }
            for src, items in sorted(by_src.items())
        }
    return report


def compute_human_agreement(
    pairs: list[PromptPair],
    human_labels: Mapping[str, int],
) -> dict[str, Any]:
    """Compute raw agreement, Cohen's kappa, and per-family agreement vs draft labels."""
    matched: list[tuple[PromptPair, int]] = []
    for pair in pairs:
        if pair.pair_id in human_labels:
            h_lbl = int(human_labels[pair.pair_id])
            if h_lbl not in (0, 1):
                raise ValueError(f"Human label for {pair.pair_id} must be 0 or 1, got {h_lbl}")
            matched.append((pair, h_lbl))

    if not matched:
        raise ValueError("No overlapping pair_ids between pairs and human_labels.")

    n = len(matched)
    agree = sum(1 for p, h in matched if p.label == h)
    p_o = agree / n

    c_draft = Counter(p.label for p, _ in matched)
    c_human = Counter(h for _, h in matched)
    p_e = (c_draft[0] * c_human[0] + c_draft[1] * c_human[1]) / (n * n)
    kappa = 1.0 if p_e == 1.0 else (p_o - p_e) / (1.0 - p_e)

    per_family: dict[str, dict[str, Any]] = {}
    by_fam: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for p, h in matched:
        by_fam[p.family].append((p.label, h))
    for fam, items in sorted(by_fam.items()):
        fam_agree = sum(1 for d, h in items if d == h)
        per_family[fam] = {
            "count": len(items),
            "agreement": fam_agree / len(items),
            "disagreements": len(items) - fam_agree,
        }

    confusion = {
        "draft_0_human_0": sum(1 for p, h in matched if p.label == 0 and h == 0),
        "draft_0_human_1": sum(1 for p, h in matched if p.label == 0 and h == 1),
        "draft_1_human_0": sum(1 for p, h in matched if p.label == 1 and h == 0),
        "draft_1_human_1": sum(1 for p, h in matched if p.label == 1 and h == 1),
    }

    return {
        "n_checked": n,
        "raw_agreement": p_o,
        "cohens_kappa": kappa,
        "kappa_interpretation": _interpret_kappa(kappa),
        "confusion": confusion,
        "per_family": per_family,
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Blind audit sheet & inter-annotator kappa CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export-blind", help="Export blind CSV hiding draft labels & families.")
    p_exp.add_argument("--input", default=str(DEFAULT_HANDWRITTEN_PATH))
    p_exp.add_argument("--output", default="results/audit_blind_sheet.csv")
    p_exp.add_argument("--sample-size", type=int, default=200)
    p_exp.add_argument("--include-public", action="store_true", help="Add QQP/PAWS audit sample.")
    p_exp.add_argument(
        "--scaled-public",
        action="store_true",
        help="Draw the 100 QQP/PAWS audit pairs from the final scaled dataset (with mined QQP hard negs).",
    )
    p_exp.add_argument("--public-sample-size", type=int, default=100)
    p_exp.add_argument("--qqp-path", default=None)
    p_exp.add_argument("--paws-path", default=None)
    p_exp.add_argument("--use-hf", action="store_true")
    p_exp.add_argument("--seed", type=int, default=42)

    p_agr = sub.add_parser("score-agreement", help="Score agreement between two annotator CSVs.")
    p_agr.add_argument("--annotator-a", required=True)
    p_agr.add_argument("--annotator-b", required=True)
    p_agr.add_argument("--pairs", default=str(DEFAULT_HANDWRITTEN_PATH))
    p_agr.add_argument("--output", default=None)

    args = parser.parse_args()
    if args.command == "export-blind":
        pairs = load_handwritten_pairs(args.input)
        pub_pairs: list[PromptPair] = []
        if args.scaled_public:
            from data.splits import build_scaled_dataset

            all_main, _, _, _ = build_scaled_dataset(
                qqp_path=args.qqp_path,
                paws_path=args.paws_path,
                use_hf=not (args.qqp_path and args.paws_path),
                mine_qqp_hard_neg=True,
                seed=args.seed,
            )
            pub_pairs = [p for p in all_main if p.source in {"qqp", "paws"}]
        elif args.include_public or args.qqp_path or args.paws_path or args.use_hf:
            from data.paws_loader import load_paws, load_paws_from_hf
            from data.qqp_loader import load_qqp, load_qqp_from_hf

            if args.qqp_path:
                pub_pairs.extend(load_qqp(args.qqp_path, max_rows=500))
            elif args.use_hf or args.include_public:
                pub_pairs.extend(load_qqp_from_hf(split="train", max_rows=500))
            if args.paws_path:
                pub_pairs.extend(load_paws(args.paws_path, max_rows=500))
            elif args.use_hf or args.include_public:
                pub_pairs.extend(load_paws_from_hf(split="train", max_rows=500))
        out = export_blind_audit_sheet(
            pairs,
            args.output,
            sample_size=args.sample_size,
            public_pairs=pub_pairs or None,
            public_sample_size=args.public_sample_size,
            seed=args.seed,
        )
        n_hw = min(args.sample_size, len(pairs))
        n_pub = min(args.public_sample_size, len(pub_pairs)) if pub_pairs else 0
        print(
            f"Exported blind audit sheet ({n_hw} handwritten + {n_pub} QQP/PAWS = {n_hw + n_pub} rows) to {out}"
        )
    elif args.command == "score-agreement":
        la = load_annotator_sheet(args.annotator_a)
        lb = load_annotator_sheet(args.annotator_b)
        pairs = load_pairs_jsonl(args.pairs) if Path(args.pairs).exists() else None
        report = compute_inter_annotator_agreement(la, lb, pairs=pairs)
        txt = json.dumps(report, indent=2)
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(txt, encoding="utf-8")
        print(txt)


if __name__ == "__main__":
    _cli()
