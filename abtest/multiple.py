"""Multiple-testing corrections across metrics."""
from __future__ import annotations

import numpy as np


def holm(pvals, alpha: float = 0.05):
    """Holm-Bonferroni step-down. Returns (reject, adjusted p-values) in input order."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj_sorted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    adj = np.empty(m)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return adj <= alpha, adj


def benjamini_hochberg(pvals, alpha: float = 0.05):
    """Benjamini-Hochberg FDR step-up. Returns (reject, adjusted p-values / q-values)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return adj <= alpha, adj


def correct(pvals, method: str = "holm", alpha: float = 0.05):
    if method == "holm":
        return holm(pvals, alpha)
    if method in ("bh", "fdr_bh"):
        return benjamini_hochberg(pvals, alpha)
    if method == "none":
        p = np.asarray(pvals, float)
        return p <= alpha, p
    raise ValueError(f"unknown method {method}")
