"""CUPED (Deng et al. 2013): variance reduction using a pre-experiment covariate."""
from __future__ import annotations

import numpy as np

from .frequentist import welch_ttest


def cuped_theta(y, x) -> float:
    y, x = np.asarray(y, float), np.asarray(x, float)
    vx = x.var(ddof=1)
    return float(np.cov(y, x, ddof=1)[0, 1] / vx) if vx > 0 else 0.0


def cuped_adjust(y, x, theta: float | None = None, x_mean: float | None = None):
    """Return (y_adj, theta). theta/x_mean should be pooled across arms (not per-arm) to stay unbiased."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    theta = cuped_theta(y, x) if theta is None else theta
    x_mean = x.mean() if x_mean is None else x_mean
    return y - theta * (x - x_mean), theta


def cuped_test(y_c, x_c, y_t, x_t, alpha: float = 0.05) -> dict:
    """Welch test on CUPED-adjusted metric; theta and covariate mean pooled over both arms."""
    y = np.concatenate([y_c, y_t]).astype(float)
    x = np.concatenate([x_c, x_t]).astype(float)
    theta = cuped_theta(y, x)
    xm = x.mean()
    adj_c, _ = cuped_adjust(y_c, x_c, theta, xm)
    adj_t, _ = cuped_adjust(y_t, x_t, theta, xm)
    raw = welch_ttest(y_c, y_t, alpha)
    res = welch_ttest(adj_c, adj_t, alpha)
    # relative lift is expressed against the raw control mean
    base = raw["control_mean"]
    res.update({"test": "Welch t + CUPED", "control_mean": raw["control_mean"], "treatment_mean": raw["treatment_mean"],
                "rel_lift": res["diff"] / base, "rel_ci_low": res["ci_low"] / base, "rel_ci_high": res["ci_high"] / base,
                "theta": theta, "raw_se": raw["se"],
                "variance_reduction": float(1 - (res["se"] / raw["se"]) ** 2)})
    return res
