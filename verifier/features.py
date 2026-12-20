"""Pairwise feature representations for the bi-encoder equivalence verifier.

Viva explanation of each feature block for L2-normalized embeddings (u, v) in R^d:
  - u, v       : raw prompt vectors; preserve asymmetric cues (e.g., whether the
                 cached prompt vs. query prompt carries a qualifier or date).
  - |u - v|    : element-wise absolute difference; highlights *where* the two
                 prompts diverge even when global cosine similarity is > 0.90.
  - u * v      : Hadamard (element-wise) product; positive on aligned semantics,
                 negative on opposed sign dimensions (e.g., negation/antonyms).
  - cosine(u,v): explicit scalar dot product of normalized vectors so the small
                 MLP head does not waste capacity approximating a bilinear norm.

Supported ablation modes:
  - "full"        : [u, v, |u - v|, u * v, cosine]      -> dim = 4d + 1
  - "symmetric"   : [(u+v)/2, |u - v|, u * v, cosine]   -> dim = 3d + 1
  - "diff_only"   : [|u - v|, cosine]                   -> dim = d + 1
  - "concat_only" : [u, v, cosine]                      -> dim = 2d + 1
  - "cosine_only" : [cosine]                            -> dim = 1
"""

from __future__ import annotations

import numpy as np

FEATURE_MODES: tuple[str, ...] = (
    "full",
    "symmetric",
    "diff_only",
    "concat_only",
    "cosine_only",
)


def feature_dim(embed_dim: int, mode: str = "full") -> int:
    """Return output feature dimension for a given embedding dimension and mode."""
    if mode not in FEATURE_MODES:
        raise ValueError(f"Unknown feature mode '{mode}'. Valid: {FEATURE_MODES}")
    d = int(embed_dim)
    if mode == "full":
        return 4 * d + 1
    if mode == "symmetric":
        return 3 * d + 1
    if mode == "diff_only":
        return d + 1
    if mode == "concat_only":
        return 2 * d + 1
    return 1


def _l2_norm(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms > 1e-12, norms, 1.0)


def build_pair_features(u: np.ndarray, v: np.ndarray, mode: str = "full") -> np.ndarray:
    """Build pairwise features for a single pair (d,) or batch (N, d)."""
    if mode not in FEATURE_MODES:
        raise ValueError(f"Unknown feature mode '{mode}'. Valid: {FEATURE_MODES}")

    u_arr = np.asarray(u, dtype=np.float32)
    v_arr = np.asarray(v, dtype=np.float32)
    if u_arr.shape != v_arr.shape:
        raise ValueError(f"Shape mismatch: u={u_arr.shape} vs v={v_arr.shape}")

    single = u_arr.ndim == 1
    if single:
        u_arr = u_arr[None, :]
        v_arr = v_arr[None, :]

    u_n = _l2_norm(u_arr)
    v_n = _l2_norm(v_arr)
    cosine = np.sum(u_n * v_n, axis=1, keepdims=True)
    abs_diff = np.abs(u_n - v_n)
    hadamard = u_n * v_n

    if mode == "full":
        feats = np.concatenate([u_n, v_n, abs_diff, hadamard, cosine], axis=1)
    elif mode == "symmetric":
        feats = np.concatenate([0.5 * (u_n + v_n), abs_diff, hadamard, cosine], axis=1)
    elif mode == "diff_only":
        feats = np.concatenate([abs_diff, cosine], axis=1)
    elif mode == "concat_only":
        feats = np.concatenate([u_n, v_n, cosine], axis=1)
    else:
        feats = cosine

    feats = feats.astype(np.float32)
    return feats[0] if single else feats
