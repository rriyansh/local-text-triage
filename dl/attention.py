"""Single-head scaled dot-product self-attention with optional causal masking."""
import numpy as np


def self_attention(inputs, w_query=None, w_key=None, w_value=None, *, causal=False):
    """Return (weighted values, normalized attention scores) for a token matrix."""
    x = np.asarray(inputs, dtype=float)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("inputs must be a nonempty finite token-by-feature matrix")

    def project(weights):
        if weights is None:
            return x
        w = np.asarray(weights, dtype=float)
        if w.ndim != 2 or w.shape[0] != x.shape[1] or w.shape[1] < 1:
            raise ValueError("projection must match input width")
        if not np.isfinite(w).all():
            raise ValueError("projection must be finite")
        with np.errstate(over="ignore", invalid="ignore"):
            return x @ w

    q, k, v = map(project, (w_query, w_key, w_value))
    if q.shape[1] != k.shape[1]:
        raise ValueError("query and key widths differ")
    if not all(np.isfinite(projection).all() for projection in (q, k, v)):
        raise ValueError("projections or dot products overflowed")
    # Scale before the dot product so a representable scaled score can survive.
    with np.errstate(over="ignore", invalid="ignore"):
        scores = (q / np.sqrt(q.shape[1])) @ k.T
    if not np.isfinite(scores).all():
        raise ValueError("projections or dot products overflowed")
    if causal:
        scores = np.where(np.tri(x.shape[0], dtype=bool), scores, -np.inf)
    # Gaps between finite logits may exceed float range; their weights are zero.
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ v, weights
