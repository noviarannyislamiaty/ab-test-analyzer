"""Frequentist tests: two-proportion z, Welch t, Mann-Whitney U. All return plain dicts."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def two_proportion_ztest(x_c: int, n_c: int, x_t: int, n_t: int, alpha: float = 0.05) -> dict:
    """Pooled z-test for H0: p_t == p_c; Wald CI (unpooled) for the difference and delta-method CI for relative lift."""
    pc, pt = x_c / n_c, x_t / n_t
    pp = (x_c + x_t) / (n_c + n_t)
    se0 = math.sqrt(pp * (1 - pp) * (1 / n_c + 1 / n_t))
    z = (pt - pc) / se0 if se0 > 0 else 0.0
    p = 2 * stats.norm.sf(abs(z))
    se1 = math.sqrt(pc * (1 - pc) / n_c + pt * (1 - pt) / n_t)
    zc = stats.norm.ppf(1 - alpha / 2)
    diff = pt - pc
    # relative lift CI via delta method on log ratio
    rel = pt / pc - 1
    se_log = math.sqrt((1 - pc) / (pc * n_c) + (1 - pt) / (pt * n_t))
    lr = math.log(pt / pc)
    return {"test": "two-proportion z", "control_mean": pc, "treatment_mean": pt, "diff": diff,
            "ci_low": diff - zc * se1, "ci_high": diff + zc * se1, "rel_lift": rel,
            "rel_ci_low": math.exp(lr - zc * se_log) - 1, "rel_ci_high": math.exp(lr + zc * se_log) - 1,
            "stat": z, "p_value": float(p), "n_control": n_c, "n_treatment": n_t}


def welch_ttest(control, treatment, alpha: float = 0.05) -> dict:
    """Welch's unequal-variance t-test with CI for the mean difference (treatment - control)."""
    a, b = np.asarray(control, float), np.asarray(treatment, float)
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    se = math.sqrt(va + vb)
    diff = b.mean() - a.mean()
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    t = diff / se
    p = 2 * stats.t.sf(abs(t), df)
    tc = stats.t.ppf(1 - alpha / 2, df)
    base = a.mean()
    return {"test": "Welch t", "control_mean": float(base), "treatment_mean": float(b.mean()), "diff": float(diff),
            "ci_low": float(diff - tc * se), "ci_high": float(diff + tc * se),
            "rel_lift": float(diff / base) if base else float("nan"),
            "rel_ci_low": float((diff - tc * se) / base) if base else float("nan"),
            "rel_ci_high": float((diff + tc * se) / base) if base else float("nan"),
            "stat": float(t), "df": float(df), "se": float(se), "p_value": float(p), "n_control": na, "n_treatment": nb}


def mann_whitney(control, treatment) -> dict:
    """Two-sided Mann-Whitney U with normal approximation and tie correction (no continuity correction).

    Effect size: rank-biserial r = 2*U_t/(n_c*n_t) - 1 (positive => treatment tends to be larger).
    """
    a, b = np.asarray(control, float), np.asarray(treatment, float)
    na, nb = len(a), len(b)
    ranks = stats.rankdata(np.concatenate([a, b]))
    u_t = ranks[na:].sum() - nb * (nb + 1) / 2
    mu = na * nb / 2
    _, counts = np.unique(np.concatenate([a, b]), return_counts=True)
    n = na + nb
    tie = (counts ** 3 - counts).sum() / (n * (n - 1))
    sigma = math.sqrt(na * nb / 12 * ((n + 1) - tie))
    z = (u_t - mu) / sigma if sigma > 0 else 0.0
    p = 2 * stats.norm.sf(abs(z))
    return {"test": "Mann-Whitney U", "u_treatment": float(u_t), "stat": float(z), "p_value": float(p),
            "rank_biserial": float(2 * u_t / (na * nb) - 1), "n_control": na, "n_treatment": nb}
