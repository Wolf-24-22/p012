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


def run_difficulty_check(
    test_pairs: list[PromptPair],
    *,
    dev_pairs: list[PromptPair] | None = None,
    encoder: Any | None = None,
    rule_verifier: Any | None = None,
    fpr_warn_threshold: float = 0.02,
    rule_acc_warn_threshold: float = 0.95,
    allow_mock: bool = False,
) -> dict[str, Any]:
    """Measure dataset hardness against plain similarity cache and rule baseline.

    Refuses to run with a mock/fake embedder unless `allow_mock=True`, in which case
    the returned report is explicitly stamped `status="MOCK - not valid"`.

    Emits warnings if:
      - Plain similarity cache FPR < 2% (dataset too easy for embeddings), OR
      - Rule baseline accuracy > 95% (dataset too easy for lexical rules).
    """
    from embed.encode import HashTfidfEncoder
    from verifier.rule_baseline import RuleBaselineVerifier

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

    rule = rule_verifier if rule_verifier is not None else RuleBaselineVerifier()

    def _cos(pairs: list[PromptPair]) -> np.ndarray:
        texts = [t for p in pairs for t in (p.prompt_a, p.prompt_b)]
        vecs = enc.encode(texts)
        u = vecs[0::2]
        v = vecs[1::2]
        return np.sum(u * v, axis=1)

    # Tune plain similarity threshold strictly on dev (or use default if dev omitted).
    if dev_pairs:
        dev_sims = _cos(dev_pairs)
        dev_y = np.array([p.label for p in dev_pairs], dtype=int)
        best_t, best_f1 = 0.70, -1.0
        for cand in np.linspace(0.30, 0.98, 69):
            pred = (dev_sims >= cand).astype(int)
            tp = int(np.sum((pred == 1) & (dev_y == 1)))
            fp = int(np.sum((pred == 1) & (dev_y == 0)))
            fn = int(np.sum((pred == 0) & (dev_y == 1)))
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(cand)
        threshold = best_t
    else:
        threshold = 0.70

    sims = _cos(test_pairs)
    y = np.array([p.label for p in test_pairs], dtype=int)
    sim_pred = (sims >= threshold).astype(int)
    neg_mask = y == 0
    pos_mask = y == 1
    plain_fpr = float(np.mean(sim_pred[neg_mask] == 1)) if np.any(neg_mask) else 0.0
    plain_tpr = float(np.mean(sim_pred[pos_mask] == 1)) if np.any(pos_mask) else 0.0

    rule_probs = np.array([rule.predict_proba(p.prompt_a, p.prompt_b) for p in test_pairs])
    rule_pred = (rule_probs >= 0.5).astype(int)
    rule_acc = float(np.mean(rule_pred == y))
    rule_fpr = float(np.mean(rule_pred[neg_mask] == 1)) if np.any(neg_mask) else 0.0
    rule_tpr = float(np.mean(rule_pred[pos_mask] == 1)) if np.any(pos_mask) else 0.0

    per_family: dict[str, dict[str, float]] = {}
    for fam in sorted({p.family for p in test_pairs}):
        idx = [i for i, p in enumerate(test_pairs) if p.family == fam]
        fy = y[idx]
        per_family[fam] = {
            "count": float(len(idx)),
            "mean_cosine": float(np.mean(sims[idx])),
            "plain_accept_rate": float(np.mean(sim_pred[idx] == 1)),
            "rule_accuracy": float(np.mean(rule_pred[idx] == fy)),
        }

    warnings: list[str] = []
    if is_mock:
        warnings.append(
            "MOCK - not valid: difficulty check ran with a fake/hash embedder. "
            "Rerun with a real embedding model (e.g., BAAI/bge-small-en-v1.5) once installed."
        )
    if plain_fpr < fpr_warn_threshold:
        warnings.append(
            f"WARNING: Plain embedding cache FPR ({plain_fpr:.2%}) is below "
            f"{fpr_warn_threshold:.0%} — dataset may be too easy."
        )
    if rule_acc > rule_acc_warn_threshold:
        warnings.append(
            f"WARNING: Rule baseline accuracy ({rule_acc:.2%}) is above "
            f"{rule_acc_warn_threshold:.0%} — add harder families/rewrites."
        )

    return {
        "status": "MOCK - not valid" if is_mock else "VALID",
        "is_mock": is_mock,
        "encoder_model": getattr(enc, "model_name", type(enc).__name__),
        "n_test": len(test_pairs),
        "threshold": threshold,
        "plain_fpr": plain_fpr,
        "plain_tpr": plain_tpr,
        "rule_accuracy": rule_acc,
        "rule_fpr": rule_fpr,
        "rule_tpr": rule_tpr,
        "per_family": per_family,
        "warnings": warnings,
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Dataset split & difficulty check CLI.")
    parser.add_argument("--difficulty-check", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument(
        "--allow-mock",
        action="store_true",
        help="Allow HashTfidfEncoder (output stamped 'MOCK - not valid').",
    )
    args = parser.parse_args()

    from data.perturb import generate_perturbation_pairs
    from embed.encode import EmbeddingEncoder, HashTfidfEncoder

    pairs = generate_perturbation_pairs(seed=args.seed)
    split = make_in_distribution_splits(pairs, seed=args.seed)
    print(f"Split counts: train={len(split.train)} dev={len(split.dev)} test={len(split.test)}")

    if args.difficulty_check:
        if args.allow_mock:
            encoder: Any = HashTfidfEncoder()
        else:
            encoder = EmbeddingEncoder(args.model)
            # Trigger lazy import/model load loudly if sentence-transformers is missing.
            encoder._ensure_backend()

        report = run_difficulty_check(
            split.test,
            dev_pairs=split.dev,
            encoder=encoder,
            allow_mock=args.allow_mock,
        )
        if report["is_mock"]:
            print("=" * 60)
            print("STATUS: MOCK - not valid (fake/hash embedder used)")
            print("=" * 60)
        else:
            print(f"STATUS: {report['status']} (model={report['encoder_model']})")
        print(f"Tuned plain cosine threshold (dev): {report['threshold']:.3f}")
        print(
            f"Plain cache: FPR={report['plain_fpr']:.2%}, TPR={report['plain_tpr']:.2%}"
        )
        print(
            f"Rule baseline: acc={report['rule_accuracy']:.2%}, "
            f"FPR={report['rule_fpr']:.2%}, TPR={report['rule_tpr']:.2%}"
        )
        print("Per-family breakdown:")
        for fam, stats in report["per_family"].items():
            print(
                f"  {fam:16s} n={int(stats['count']):3d} "
                f"mean_cos={stats['mean_cosine']:.3f} "
                f"plain_acc_rate={stats['plain_accept_rate']:.2%} "
                f"rule_acc={stats['rule_accuracy']:.2%}"
            )
        for w in report["warnings"]:
            print(w)


if __name__ == "__main__":
    _cli()
