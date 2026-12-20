"""Leakage-free splitting (Union-Find connected components + LOFO) and difficulty check.

Viva notes on leakage prevention:
  - In QQP, if (Q1, Q2) and (Q2, Q3) are both in the dataset, splitting by pair
    alone puts Q1 in train and Q3 in test through Q2 (transitive leakage).
  - Union-Find merges all pairs that share:
      (a) `source_question_id`,
      (b) QQP duplicate IDs (`qid_a`, `qid_b`), or
      (c) identical normalized prompt text (`prompt_a` or `prompt_b`).
  - Splitting happens over whole connected components, guaranteeing zero overlap
    across train, dev, and test.

Viva notes on D1 — Leave-One-Family-Out (LOFO):
  - For each non-equivalent perturbation family F:
      * Train & Dev contain pairs from all families EXCEPT F (plus positives).
      * Test contains pairs from the unseen family F (plus held-out positives).
      * Connected components spanning F and other families are excluded from
        train/dev so the source prompt itself never leaks into training.
"""

from __future__ import annotations

import argparse
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from data import EQUIVALENT_REWRITE_FAMILIES, NON_EQUIVALENT_FAMILIES, PromptPair


class DataLeakageError(AssertionError):
    """Raised when train/dev/test/held-out splits violate leakage invariants."""


@dataclass(frozen=True)
class DatasetSplit:
    """Container for a leakage-checked dataset split."""

    name: str
    train: list[PromptPair]
    dev: list[PromptPair]
    test: list[PromptPair]
    heldout_family: str | None = None


def normalize_text(text: str) -> str:
    """Normalize prompt text for exact/near-duplicate leakage checks."""
    return re.sub(r"\s+", " ", text.strip().lower())


class _UnionFind:
    """Disjoint-set structure for connected-component grouping."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self._parent:
            self._parent[x] = x
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]
            x = self._parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[rb] = ra


def compute_component_ids(pairs: Iterable[PromptPair]) -> dict[str, str]:
    """Assign each pair_id to a connected-component ID across source/qid/text links."""
    pair_list = list(pairs)
    uf = _UnionFind()

    for p in pair_list:
        node_src = f"src:{p.source_question_id}"
        node_pa = f"txt:{normalize_text(p.prompt_a)}"
        node_pb = f"txt:{normalize_text(p.prompt_b)}"
        uf.union(node_src, node_pa)
        uf.union(node_src, node_pb)
        if p.qid_a:
            uf.union(node_src, f"qid:{p.qid_a}")
        if p.qid_b:
            uf.union(node_src, f"qid:{p.qid_b}")

    return {p.pair_id: uf.find(f"src:{p.source_question_id}") for p in pair_list}


def _split_components(
    components: dict[str, list[PromptPair]],
    train_ratio: float,
    dev_ratio: float,
    seed: int,
) -> tuple[list[PromptPair], list[PromptPair], list[PromptPair]]:
    rng = random.Random(seed)
    keys = sorted(components.keys())
    rng.shuffle(keys)

    n = len(keys)
    n_train = max(1, int(round(n * train_ratio)))
    n_dev = max(1, int(round(n * dev_ratio)))
    if n_train + n_dev >= n:
        n_train = max(1, n - 2)
        n_dev = 1 if n >= 3 else 0

    train: list[PromptPair] = []
    dev: list[PromptPair] = []
    test: list[PromptPair] = []
    for idx, key in enumerate(keys):
        if idx < n_train:
            train.extend(components[key])
        elif idx < n_train + n_dev:
            dev.extend(components[key])
        else:
            test.extend(components[key])
    return train, dev, test


def make_in_distribution_splits(
    pairs: list[PromptPair],
    *,
    train_ratio: float = 0.70,
    dev_ratio: float = 0.15,
    seed: int = 42,
) -> DatasetSplit:
    """Create a component-grouped in-distribution train/dev/test split."""
    comp_map = compute_component_ids(pairs)
    by_comp: dict[str, list[PromptPair]] = defaultdict(list)
    for p in pairs:
        by_comp[comp_map[p.pair_id]].append(p)

    train, dev, test = _split_components(by_comp, train_ratio, dev_ratio, seed)
    assert_no_leakage(train, dev, test)
    return DatasetSplit(name="in_distribution", train=train, dev=dev, test=test)


def make_lofo_splits(
    pairs: list[PromptPair],
    heldout_family: str,
    *,
    dev_ratio: float = 0.15,
    seed: int = 42,
) -> DatasetSplit:
    """Create a Leave-One-Family-Out (LOFO) split for D1 compositional generalization.

    - Test gets ALL negative pairs from `heldout_family`, plus a deterministic
      subset of equivalence-preserving positive components so precision/recall/FPR
      are all well-defined on test.
    - Train and Dev get the remaining components from ALL OTHER families only.
    - Any connected component touching `heldout_family` is strictly excluded from
      train and dev.
    """
    comp_map = compute_component_ids(pairs)
    by_comp: dict[str, list[PromptPair]] = defaultdict(list)
    for p in pairs:
        by_comp[comp_map[p.pair_id]].append(p)

    heldout_comp_ids = {
        comp_map[p.pair_id] for p in pairs if p.family == heldout_family
    }
    if not heldout_comp_ids:
        raise ValueError(f"No pairs found for held-out family '{heldout_family}'.")

    test: list[PromptPair] = []
    other_pos_comps: dict[str, list[PromptPair]] = {}
    other_neg_comps: dict[str, list[PromptPair]] = {}

    for cid, items in by_comp.items():
        if cid in heldout_comp_ids:
            test.extend(items)
        elif all(p.label == 1 for p in items):
            other_pos_comps[cid] = items
        else:
            other_neg_comps[cid] = items

    # Reserve ~20% of positive components for test so held-out test has both classes.
    rng = random.Random(seed)
    pos_keys = sorted(other_pos_comps.keys())
    rng.shuffle(pos_keys)
    n_test_pos = max(1, int(round(len(pos_keys) * 0.20))) if len(pos_keys) >= 5 else 0
    for cid in pos_keys[:n_test_pos]:
        test.extend(other_pos_comps.pop(cid))

    remaining: dict[str, list[PromptPair]] = {}
    remaining.update(other_pos_comps)
    remaining.update(other_neg_comps)

    rem_keys = sorted(remaining.keys())
    rng.shuffle(rem_keys)
    n_dev = max(1, int(round(len(rem_keys) * dev_ratio))) if len(rem_keys) >= 4 else 1
    dev: list[PromptPair] = []
    train: list[PromptPair] = []
    for idx, cid in enumerate(rem_keys):
        if idx < n_dev:
            dev.extend(remaining[cid])
        else:
            train.extend(remaining[cid])

    assert_no_leakage(train, dev, test, heldout_family=heldout_family)
    return DatasetSplit(
        name=f"lofo_{heldout_family}",
        train=train,
        dev=dev,
        test=test,
        heldout_family=heldout_family,
    )


def make_all_lofo_splits(
    pairs: list[PromptPair],
    *,
    families: Iterable[str] = NON_EQUIVALENT_FAMILIES,
    dev_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, DatasetSplit]:
    """Generate LOFO splits for every non-equivalent perturbation family."""
    present = {p.family for p in pairs}
    splits: dict[str, DatasetSplit] = {}
    for fam in families:
        if fam in present:
            splits[fam] = make_lofo_splits(pairs, fam, dev_ratio=dev_ratio, seed=seed)
    return splits


def assert_no_leakage(
    train: list[PromptPair],
    dev: list[PromptPair],
    test: list[PromptPair],
    *,
    heldout: list[PromptPair] | None = None,
    heldout_family: str | None = None,
) -> None:
    """Assert zero source-ID, QQP-qid, pair-ID, text, or family leakage across splits."""
    named: list[tuple[str, list[PromptPair]]] = [
        ("train", train),
        ("dev", dev),
        ("test", test),
    ]
    if heldout is not None:
        named.append(("heldout", heldout))

    def _keys(items: list[PromptPair]) -> tuple[set[str], set[str], set[str], set[str]]:
        pair_ids = {p.pair_id for p in items}
        src_ids = {p.source_question_id for p in items}
        qids = {q for p in items for q in (p.qid_a, p.qid_b) if q}
        texts = {normalize_text(t) for p in items for t in (p.prompt_a, p.prompt_b)}
        return pair_ids, src_ids, qids, texts

    extracted = {name: _keys(items) for name, items in named}
    names = [name for name, _ in named]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pa, sa, qa, ta = extracted[a]
            pb, sb, qb, tb = extracted[b]
            if pa & pb:
                raise DataLeakageError(f"pair_id leakage between {a} and {b}: {len(pa & pb)}")
            if sa & sb:
                raise DataLeakageError(
                    f"source_question_id leakage between {a} and {b}: {len(sa & sb)}"
                )
            if qa & qb:
                raise DataLeakageError(f"QQP qid leakage between {a} and {b}: {len(qa & qb)}")
            if ta & tb:
                raise DataLeakageError(
                    f"normalized prompt text leakage between {a} and {b}: {len(ta & tb)}"
                )

    if heldout_family is not None:
        bad_train = [p.pair_id for p in train if p.family == heldout_family]
        bad_dev = [p.pair_id for p in dev if p.family == heldout_family]
        if bad_train or bad_dev:
            raise DataLeakageError(
                f"Held-out family '{heldout_family}' leaked into train ({len(bad_train)}) "
                f"or dev ({len(bad_dev)})."
            )


def split_counts_report(split: DatasetSplit) -> dict[str, Any]:
    """Return total, positive, negative, per-source, and per-family counts per split."""
    from collections import Counter

    out: dict[str, Any] = {}
    for name, items in (("train", split.train), ("dev", split.dev), ("test", split.test)):
        pos = sum(1 for p in items if p.label == 1)
        neg = sum(1 for p in items if p.label == 0)
        out[name] = {
            "total": len(items),
            "positive": pos,
            "negative": neg,
            "by_source": dict(sorted(Counter(p.source for p in items).items())),
            "by_family": dict(sorted(Counter(p.family for p in items).items())),
        }
    return out


def mine_qqp_hard_negatives(
    qqp_pairs: list[PromptPair],
    encoder: Any,
    *,
    split_name: str,
    min_cosine: float = 0.80,
    max_cosine: float = 0.999,
    top_k: int = 8,
) -> tuple[list[PromptPair], list[PromptPair]]:
    """Mine QQP hard negatives strictly WITHIN a single split (zero cross-split leakage).

    For each unique QQP question in this split, retrieves the nearest non-duplicate
    neighbor in a *different* connected component with `min_cosine < cosine < max_cosine`.
    Original QQP negatives that fall at or below `min_cosine` are preserved in the
    returned `easy_negatives` slice (`source="qqp_easy_neg"`).
    """
    from cache.store import _HAS_FAISS, faiss

    if not qqp_pairs:
        return [], []

    comp_map = compute_component_ids(qqp_pairs)
    dup_edges: set[tuple[str, str]] = set()
    unique_texts: list[str] = []
    text_to_idx: dict[str, int] = {}
    idx_to_comp: list[str] = []
    idx_to_qid: list[str] = []

    def _register(text: str, comp_id: str, qid: str) -> int:
        norm = normalize_text(text)
        if norm not in text_to_idx:
            text_to_idx[norm] = len(unique_texts)
            unique_texts.append(text)
            idx_to_comp.append(comp_id)
            idx_to_qid.append(qid)
        return text_to_idx[norm]

    orig_neg_pairs: list[PromptPair] = []
    for p in qqp_pairs:
        cid = comp_map[p.pair_id]
        ia = _register(p.prompt_a, cid, p.qid_a or p.source_question_id)
        ib = _register(p.prompt_b, cid, p.qid_b or p.source_question_id)
        if p.label == 1:
            dup_edges.add((normalize_text(p.prompt_a), normalize_text(p.prompt_b)))
            dup_edges.add((normalize_text(p.prompt_b), normalize_text(p.prompt_a)))
        else:
            orig_neg_pairs.append(p)

    vecs = np.asarray(encoder.encode(unique_texts), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.where(norms > 1e-12, norms, 1.0)
    n_u = vecs.shape[0]
    k = min(top_k + 1, n_u)

    if _HAS_FAISS and n_u >= 2:
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        sim_mat, nbr_mat = index.search(vecs, k)
    else:
        full_sims = vecs @ vecs.T
        nbr_mat = np.argsort(-full_sims, axis=1)[:, :k]
        sim_mat = np.take_along_axis(full_sims, nbr_mat, axis=1)

    hard_negs: list[PromptPair] = []
    seen_mined: set[tuple[str, str]] = set()
    for i in range(n_u):
        na = normalize_text(unique_texts[i])
        ca = idx_to_comp[i]
        for rank in range(k):
            j = int(nbr_mat[i, rank])
            if j == i or j < 0:
                continue
            sim = float(sim_mat[i, rank])
            if sim <= min_cosine or sim >= max_cosine:
                continue
            nb = normalize_text(unique_texts[j])
            if na == nb or (na, nb) in dup_edges:
                continue
            # Keep only cross-component pairs so we never mine a hidden duplicate.
            if idx_to_comp[j] == ca:
                continue
            key = (na, nb) if na < nb else (nb, na)
            if key in seen_mined:
                continue
            seen_mined.add(key)
            hard_negs.append(
                PromptPair(
                    pair_id=f"qqp_hn_{split_name}_{len(hard_negs):06d}",
                    prompt_a=unique_texts[i],
                    prompt_b=unique_texts[j],
                    label=0,
                    source="qqp",
                    family="qqp_hard_negative",
                    source_question_id=idx_to_qid[i],
                    qid_a=idx_to_qid[i],
                    qid_b=idx_to_qid[j],
                    metadata={
                        "mined_cosine": round(sim, 4),
                        "mined_within_split": split_name,
                        "mining_model": getattr(encoder, "model_name", "unknown"),
                    },
                )
            )
            break  # nearest valid non-duplicate > min_cosine per source question

    # Keep original QQP negatives separated into hard (sim > min_cosine) vs easy slice.
    easy_negs: list[PromptPair] = []
    for p in orig_neg_pairs:
        ia = text_to_idx[normalize_text(p.prompt_a)]
        ib = text_to_idx[normalize_text(p.prompt_b)]
        sim = float(np.dot(vecs[ia], vecs[ib]))
        if sim > min_cosine:
            key = (normalize_text(p.prompt_a), normalize_text(p.prompt_b))
            canon = key if key[0] < key[1] else (key[1], key[0])
            if canon not in seen_mined:
                seen_mined.add(canon)
                hard_negs.append(
                    PromptPair(
                        pair_id=p.pair_id,
                        prompt_a=p.prompt_a,
                        prompt_b=p.prompt_b,
                        label=0,
                        source="qqp",
                        family="qqp_hard_negative",
                        source_question_id=p.source_question_id,
                        qid_a=p.qid_a,
                        qid_b=p.qid_b,
                        metadata={
                            "mined_cosine": round(sim, 4),
                            "mined_within_split": split_name,
                            "origin": "qqp_original_high_sim",
                        },
                    )
                )
        else:
            easy_negs.append(
                PromptPair(
                    pair_id=p.pair_id,
                    prompt_a=p.prompt_a,
                    prompt_b=p.prompt_b,
                    label=0,
                    source="qqp_easy_neg",
                    family="qqp_easy_negative",
                    source_question_id=p.source_question_id,
                    qid_a=p.qid_a,
                    qid_b=p.qid_b,
                    metadata={"cosine": round(sim, 4), "split": split_name},
                )
            )
    return hard_negs, easy_negs


def build_scaled_dataset(
    *,
    qqp_max_rows: int = 16_000,
    paws_max_rows: int = 6_000,
    perturb_target_per_family: int = 550,
    qqp_path: str | None = None,
    paws_path: str | None = None,
    use_hf: bool = True,
    encoder: Any | None = None,
    embed_model: str = "BAAI/bge-small-en-v1.5",
    mine_qqp_hard_neg: bool = True,
    min_cosine: float = 0.80,
    seed: int = 42,
    min_train: int = 10_000,
    min_dev: int = 2_000,
    min_test: int = 2_000,
    min_family_train: int = 200,
    min_family_dev: int = 50,
    min_family_test: int = 50,
    enforce_min_scale: bool = True,
) -> tuple[list[PromptPair], DatasetSplit, dict[str, Any], DatasetSplit]:
    """Build >=10k train / >=2k dev / >=2k test dataset with mined QQP hard negatives.

    Every one of the 11 perturbation families targets >=200 train, >=50 dev, >=50 test.
    Random low-cosine QQP negatives (`cosine <= 0.80`) are moved out of the main
    splits into a separate `easy_negatives_split` (`source="qqp_easy_neg"`).
    """
    from data.paws_loader import load_paws, load_paws_from_hf
    from data.perturb import generate_scaled_perturbation_pairs
    from data.qqp_loader import load_qqp, load_qqp_from_hf
    from embed.encode import EmbeddingEncoder

    public_pairs: list[PromptPair] = []
    if qqp_path:
        public_pairs.extend(load_qqp(qqp_path, max_rows=qqp_max_rows))
    elif use_hf:
        public_pairs.extend(load_qqp_from_hf(split="train", max_rows=qqp_max_rows))

    if paws_path:
        public_pairs.extend(load_paws(paws_path, max_rows=paws_max_rows))
    elif use_hf:
        public_pairs.extend(load_paws_from_hf(split="train", max_rows=paws_max_rows))

    # Build ALL 11 perturbation families >= perturb_target_per_family (550 default).
    scaled_perturb = generate_scaled_perturbation_pairs(
        target_per_family=perturb_target_per_family,
        corpus_pairs=public_pairs,
        seed=seed,
    )
    raw_all = public_pairs + scaled_perturb
    raw_split = make_in_distribution_splits(raw_all, train_ratio=0.70, dev_ratio=0.15, seed=seed)

    if mine_qqp_hard_neg:
        enc = encoder if encoder is not None else EmbeddingEncoder(embed_model, batch_size=128)
        new_parts: dict[str, list[PromptPair]] = {}
        easy_parts: dict[str, list[PromptPair]] = {}
        for part_name, items in (
            ("train", raw_split.train),
            ("dev", raw_split.dev),
            ("test", raw_split.test),
        ):
            qqp_part = [p for p in items if p.source == "qqp"]
            other_part = [p for p in items if p.source != "qqp"]
            qqp_pos = [p for p in qqp_part if p.label == 1]
            hard_negs, easy_negs = mine_qqp_hard_negatives(
                qqp_part, enc, split_name=part_name, min_cosine=min_cosine
            )
            new_parts[part_name] = other_part + qqp_pos + hard_negs
            easy_parts[part_name] = easy_negs
        split = DatasetSplit(
            name="scaled_mined_hard_neg",
            train=new_parts["train"],
            dev=new_parts["dev"],
            test=new_parts["test"],
        )
        easy_split = DatasetSplit(
            name="qqp_easy_negatives",
            train=easy_parts["train"],
            dev=easy_parts["dev"],
            test=easy_parts["test"],
        )
        assert_no_leakage(split.train, split.dev, split.test)
    else:
        split = raw_split
        easy_split = DatasetSplit(name="qqp_easy_negatives", train=[], dev=[], test=[])

    counts = split_counts_report(split)
    easy_counts = split_counts_report(easy_split)
    counts["easy_negatives"] = {
        k: {"total": v["total"], "negative": v["negative"]} for k, v in easy_counts.items()
    }

    if enforce_min_scale:
        if (
            counts["train"]["total"] < min_train
            or counts["dev"]["total"] < min_dev
            or counts["test"]["total"] < min_test
        ):
            raise ValueError(
                f"Scaled dataset below required size (>= {min_train} train, >= {min_dev} dev, "
                f">= {min_test} test): got train={counts['train']['total']}, "
                f"dev={counts['dev']['total']}, test={counts['test']['total']}. "
                "Increase --qqp-max-rows or --paws-max-rows."
            )
        from data import ALL_PERTURB_FAMILIES

        short_fams: list[str] = []
        for fam in ALL_PERTURB_FAMILIES:
            nt = counts["train"]["by_family"].get(fam, 0)
            nd = counts["dev"]["by_family"].get(fam, 0)
            ns = counts["test"]["by_family"].get(fam, 0)
            if nt < min_family_train or nd < min_family_dev or ns < min_family_test:
                short_fams.append(f"{fam}(tr={nt},dv={nd},te={ns})")
        if short_fams:
            raise ValueError(
                f"Perturbation families below minimum (>= {min_family_train}/{min_family_dev}/{min_family_test}): "
                + ", ".join(short_fams)
            )

    all_main = split.train + split.dev + split.test
    return all_main, split, counts, easy_split


def run_difficulty_check(
    dev_pairs: list[PromptPair],
    *,
    split_name: str = "dev",
    encoder: Any | None = None,
    rule_verifier: Any | None = None,
    fpr_warn_threshold: float = 0.02,
    rule_acc_warn_threshold: float = 0.95,
    min_family_n: int = 50,
    fp_budget: float = 0.05,
    n_cv_folds: int = 5,
    allow_mock: bool = False,
) -> dict[str, Any]:
    """Measure dataset hardness STRICTLY on the DEV split (never touches TEST).

    Computes out-of-fold DEV plain-cache FPR/TPR via connected-component-grouped
    K-fold CV inside DEV (each fold's similarity threshold is tuned on the other
    K-1 DEV folds with `tune_similarity_threshold(..., split_name="dev")`).

    Flags any family with `rule_accuracy > 95%` (and `n >= min_family_n`) as
    `template_trivial=True` and excludes it from `headline_lofo_families`.
    """
    from embed.encode import HashTfidfEncoder
    from eval.tune import tune_similarity_threshold
    from verifier.rule_baseline import RuleBaselineVerifier

    low_name = split_name.strip().lower()
    if low_name in {"test", "handwritten", "heldout", "held_out"} or "test" in low_name:
        raise ValueError(
            f"Refusing to run difficulty check on split '{split_name}'. "
            "Difficulty check MUST run on DEV only!"
        )

    if encoder is None:
        if not allow_mock:
            raise ValueError(
                "Refusing to run difficulty check without a real embedding model. "
                "Pass a real EmbeddingEncoder (e.g., BAAI/bge-small-en-v1.5), or set "
                "allow_mock=True for a non-valid smoke check ('MOCK - not valid')."
            )
        enc: Any = HashTfidfEncoder()
    else:
        enc = encoder

    is_mock = bool(getattr(enc, "is_mock", False))
    if is_mock and not allow_mock:
        raise ValueError(
            f"Refusing to run difficulty check with mock/fake embedder "
            f"'{getattr(enc, 'model_name', type(enc).__name__)}'. "
            "Install `sentence-transformers` and run with a real model (e.g., "
            "BAAI/bge-small-en-v1.5), or pass allow_mock=True / --allow-mock "
            "for a non-valid smoke check."
        )

    rule = rule_verifier if rule_verifier is not None else RuleBaselineVerifier(mode="strict")
    rule_legacy = RuleBaselineVerifier(mode="legacy")

    texts = [t for p in dev_pairs for t in (p.prompt_a, p.prompt_b)]
    vecs = np.asarray(enc.encode(texts), dtype=np.float32)
    sims = np.sum(vecs[0::2] * vecs[1::2], axis=1)
    y = np.array([p.label for p in dev_pairs], dtype=int)

    # Connected-component-grouped K-fold CV strictly inside DEV for out-of-fold threshold evaluation.
    comp_map = compute_component_ids(dev_pairs)
    comp_ids = sorted(set(comp_map.values()))
    n_folds = max(2, min(n_cv_folds, len(comp_ids)))
    rng = random.Random(42)
    rng.shuffle(comp_ids)
    comp_to_fold = {cid: i % n_folds for i, cid in enumerate(comp_ids)}

    sim_pred = np.zeros(len(dev_pairs), dtype=int)
    fold_thresholds: list[float] = []
    any_infeasible = False
    for f_idx in range(n_folds):
        val_mask = np.array([comp_to_fold[comp_map[p.pair_id]] == f_idx for p in dev_pairs], dtype=bool)
        tr_mask = ~val_mask
        if not np.any(val_mask) or not np.any(tr_mask):
            continue
        tuned = tune_similarity_threshold(
            y[tr_mask], sims[tr_mask], split_name="dev", fp_budget=fp_budget
        )
        thr = float(tuned["threshold"])
        fold_thresholds.append(thr)
        any_infeasible = any_infeasible or bool(tuned["budget_infeasible"])
        sim_pred[val_mask] = (sims[val_mask] >= thr).astype(int)

    threshold = float(np.median(fold_thresholds)) if fold_thresholds else float(np.max(sims))
    neg_mask = y == 0
    pos_mask = y == 1
    plain_fpr = float(np.mean(sim_pred[neg_mask] == 1)) if np.any(neg_mask) else 0.0
    plain_tpr = float(np.mean(sim_pred[pos_mask] == 1)) if np.any(pos_mask) else 0.0

    rule_probs = np.array([rule.predict_proba(p.prompt_a, p.prompt_b) for p in dev_pairs])
    rule_pred = (rule_probs >= 0.5).astype(int)
    rule_acc = float(np.mean(rule_pred == y))
    rule_fpr = float(np.mean(rule_pred[neg_mask] == 1)) if np.any(neg_mask) else 0.0
    rule_tpr = float(np.mean(rule_pred[pos_mask] == 1)) if np.any(pos_mask) else 0.0

    legacy_probs = np.array([rule_legacy.predict_proba(p.prompt_a, p.prompt_b) for p in dev_pairs])
    legacy_pred = (legacy_probs >= 0.5).astype(int)
    legacy_acc = float(np.mean(legacy_pred == y))
    legacy_fpr = float(np.mean(legacy_pred[neg_mask] == 1)) if np.any(neg_mask) else 0.0
    legacy_tpr = float(np.mean(legacy_pred[pos_mask] == 1)) if np.any(pos_mask) else 0.0

    per_family: dict[str, dict[str, Any]] = {}
    template_trivial_families: list[str] = []
    for fam in sorted({p.family for p in dev_pairs}):
        idx = [i for i, p in enumerate(dev_pairs) if p.family == fam]
        fy = y[idx]
        if len(idx) < min_family_n:
            per_family[fam] = {
                "count": len(idx),
                "n_pos": int(np.sum(fy == 1)),
                "n_neg": int(np.sum(fy == 0)),
                "mean_cosine": None,
                "plain_accept_rate": None,
                "rule_accuracy": None,
                "legacy_rule_accuracy": None,
                "template_trivial": False,
                "suppressed": True,
                "suppressed_reason": f"n={len(idx)} < {min_family_n}",
            }
        else:
            f_rule_acc = float(np.mean(rule_pred[idx] == fy))
            f_legacy_acc = float(np.mean(legacy_pred[idx] == fy))
            is_trivial = f_rule_acc > rule_acc_warn_threshold
            if is_trivial:
                template_trivial_families.append(fam)
            per_family[fam] = {
                "count": len(idx),
                "n_pos": int(np.sum(fy == 1)),
                "n_neg": int(np.sum(fy == 0)),
                "mean_cosine": float(np.mean(sims[idx])),
                "plain_accept_rate": float(np.mean(sim_pred[idx] == 1)),
                "rule_accuracy": f_rule_acc,
                "legacy_rule_accuracy": f_legacy_acc,
                "template_trivial": is_trivial,
                "suppressed": False,
                "suppressed_reason": None,
            }

    headline_lofo_families = [
        f for f in NON_EQUIVALENT_FAMILIES if f not in set(template_trivial_families)
    ]

    warnings: list[str] = []
    if is_mock:
        warnings.append(
            "MOCK - not valid: difficulty check ran with a fake/hash embedder. "
            "Rerun with a real embedding model (e.g., BAAI/bge-small-en-v1.5) once installed."
        )
    if any_infeasible:
        warnings.append(
            f"NOTE: fp_budget={fp_budget:.0%} was infeasible in one or more DEV CV folds; "
            "used strictest achievable threshold (budget_infeasible=True)."
        )
    if plain_fpr < fpr_warn_threshold:
        warnings.append(
            f"WARNING: Plain embedding cache FPR ({plain_fpr:.2%}) on DEV is below "
            f"{fpr_warn_threshold:.0%} — dataset may be too easy."
        )
    if rule_acc > rule_acc_warn_threshold:
        warnings.append(
            f"WARNING: Rule baseline accuracy ({rule_acc:.2%}) on DEV is above "
            f"{rule_acc_warn_threshold:.0%} — add harder families/rewrites."
        )
    if template_trivial_families:
        warnings.append(
            "TEMPLATE-TRIVIAL families (rule accuracy > 95%, excluded from headline LOFO claim): "
            + ", ".join(template_trivial_families)
        )

    return {
        "status": "MOCK - not valid" if is_mock else "VALID",
        "split_checked": "dev",
        "eval_method": f"{n_folds}-fold connected-component CV strictly inside DEV",
        "is_mock": is_mock,
        "encoder_model": getattr(enc, "model_name", type(enc).__name__),
        "n_dev": len(dev_pairs),
        "n_dev_pos": int(np.sum(y == 1)),
        "n_dev_neg": int(np.sum(y == 0)),
        "threshold": threshold,
        "fp_budget": fp_budget,
        "budget_infeasible": any_infeasible,
        "plain_fpr": plain_fpr,
        "plain_tpr": plain_tpr,
        "rule_accuracy": rule_acc,
        "rule_fpr": rule_fpr,
        "rule_tpr": rule_tpr,
        "legacy_rule_accuracy": legacy_acc,
        "legacy_rule_fpr": legacy_fpr,
        "legacy_rule_tpr": legacy_tpr,
        "min_family_n": min_family_n,
        "per_family": per_family,
        "template_trivial_families": template_trivial_families,
        "headline_lofo_families": headline_lofo_families,
        "warnings": warnings,
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Dataset split & DEV-only difficulty check CLI.")
    parser.add_argument("--difficulty-check", action="store_true")
    parser.add_argument("--scaled", action="store_true", help="Build >=10k/2k/2k QQP(hard-neg)+PAWS+perturb dataset.")
    parser.add_argument("--qqp-max-rows", type=int, default=16_000)
    parser.add_argument("--paws-max-rows", type=int, default=6_000)
    parser.add_argument("--perturb-per-family", type=int, default=550)
    parser.add_argument("--qqp-path", default=None)
    parser.add_argument("--paws-path", default=None)
    parser.add_argument("--min-cosine", type=float, default=0.80)
    parser.add_argument("--min-family-n", type=int, default=50)
    parser.add_argument("--fp-budget", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument(
        "--allow-mock",
        action="store_true",
        help="Allow HashTfidfEncoder (output stamped 'MOCK - not valid').",
    )
    args = parser.parse_args()

    from data import ALL_PERTURB_FAMILIES
    from data.perturb import generate_perturbation_pairs
    from embed.encode import EmbeddingEncoder, HashTfidfEncoder

    if args.allow_mock:
        encoder: Any = HashTfidfEncoder()
    else:
        encoder = EmbeddingEncoder(args.model, batch_size=128)
        if args.difficulty_check or args.scaled:
            encoder._ensure_backend()

    if args.scaled:
        _, split, counts, easy_split = build_scaled_dataset(
            qqp_max_rows=args.qqp_max_rows,
            paws_max_rows=args.paws_max_rows,
            perturb_target_per_family=args.perturb_per_family,
            qqp_path=args.qqp_path,
            paws_path=args.paws_path,
            use_hf=not (args.qqp_path and args.paws_path),
            encoder=encoder,
            mine_qqp_hard_neg=True,
            min_cosine=args.min_cosine,
            seed=args.seed,
        )
    else:
        pairs = generate_perturbation_pairs(seed=args.seed)
        split = make_in_distribution_splits(pairs, seed=args.seed)
        counts = split_counts_report(split)
        easy_split = None

    print("Split counts (positive / negative) — TEST split untouched by difficulty check:")
    for part in ("train", "dev", "test"):
        c = counts[part]
        print(
            f"  {part:5s}: total={c['total']:6d} pos={c['positive']:6d} neg={c['negative']:6d} "
            f"sources={c['by_source']}"
        )
    if easy_split is not None:
        ec = counts["easy_negatives"]
        print(
            f"  easy_negatives (separate slice, cosine <= {args.min_cosine:.2f}): "
            f"train={ec['train']['total']} dev={ec['dev']['total']} test={ec['test']['total']}"
        )
    if args.scaled:
        print("Perturbation family counts (train / dev / test):")
        for fam in ALL_PERTURB_FAMILIES:
            print(
                f"  {fam:18s} train={counts['train']['by_family'].get(fam, 0):4d} "
                f"dev={counts['dev']['by_family'].get(fam, 0):4d} "
                f"test={counts['test']['by_family'].get(fam, 0):4d}"
            )

    if args.difficulty_check:
        report = run_difficulty_check(
            split.dev,
            split_name="dev",
            encoder=encoder,
            min_family_n=args.min_family_n,
            fp_budget=args.fp_budget,
            allow_mock=args.allow_mock,
        )
        if report["is_mock"]:
            print("=" * 64)
            print("STATUS: MOCK - not valid (fake/hash embedder used)")
            print("=" * 64)
        else:
            print(f"STATUS: {report['status']} (model={report['encoder_model']})")
        print(f"SPLIT CHECKED: {report['split_checked'].upper()} ({report['eval_method']})")
        print(
            f"Median OOF DEV plain cosine threshold (fp_budget={report['fp_budget']:.0%}): "
            f"{report['threshold']:.4f} (budget_infeasible={report['budget_infeasible']})"
        )
        print(
            f"DEV Plain cache: FPR={report['plain_fpr']:.2%}, TPR={report['plain_tpr']:.2%}"
        )
        print(
            f"DEV Rule baseline (legacy): acc={report['legacy_rule_accuracy']:.2%}, "
            f"FPR={report['legacy_rule_fpr']:.2%}, TPR={report['legacy_rule_tpr']:.2%}"
        )
        print(
            f"DEV Rule baseline (strict): acc={report['rule_accuracy']:.2%}, "
            f"FPR={report['rule_fpr']:.2%}, TPR={report['rule_tpr']:.2%}"
        )
        print(f"DEV Per-family breakdown (rates suppressed when n < {report['min_family_n']}):")
        for fam, stats in report["per_family"].items():
            if stats["suppressed"]:
                print(
                    f"  {fam:22s} n={stats['count']:4d} (pos={stats['n_pos']:3d}, neg={stats['n_neg']:3d}) "
                    f"SUPPRESSED ({stats['suppressed_reason']})"
                )
            else:
                tag = " [TEMPLATE-TRIVIAL]" if stats["template_trivial"] else ""
                print(
                    f"  {fam:22s} n={stats['count']:4d} (pos={stats['n_pos']:3d}, neg={stats['n_neg']:3d}) "
                    f"mean_cos={stats['mean_cosine']:.3f} "
                    f"plain_acc_rate={stats['plain_accept_rate']:.2%} "
                    f"old_rule={stats['legacy_rule_accuracy']:.2%} "
                    f"new_rule={stats['rule_accuracy']:.2%}{tag}"
                )
        print(f"Headline LOFO families (excluding template-trivial): {report['headline_lofo_families']}")
        for w in report["warnings"]:
            print(w)


if __name__ == "__main__":
    _cli()
