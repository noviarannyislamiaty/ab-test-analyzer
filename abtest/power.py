"""Sample-size and power calculations for two-arm experiments (equal allocation by default)."""
from __future__ import annotations

import math

from scipy import stats


def _z(alpha: float, two_sided: bool) -> float:
    return stats.norm.ppf(1 - alpha / 2) if two_sided else stats.norm.ppf(1 - alpha)


def sample_size_proportions(p_control: float, mde_rel: float | None = None, *, mde_abs: float | None = None,
                            alpha: float = 0.05, power: float = 0.8, two_sided: bool = True,
                            ratio: float = 1.0, method: str = "pooled") -> int:
    """Users needed in the CONTROL arm (treatment = ratio * control).

    method="pooled": classic formula (pooled variance under H0, unpooled under H1).
    method="arcsine": Cohen's h, matches statsmodels NormalIndPower.
    """
    if (mde_rel is None) == (mde_abs is None):
        raise ValueError("give exactly one of mde_rel or mde_abs")
    p1 = p_control
    p2 = p1 * (1 + mde_rel) if mde_rel is not None else p1 + mde_abs
    if not (0 < p1 < 1 and 0 < p2 < 1) or p1 == p2:
        raise ValueError("proportions must be in (0,1) and differ")
    za, zb = _z(alpha, two_sided), stats.norm.ppf(power)
    if method == "arcsine":
        h = abs(2 * math.asin(math.sqrt(p2)) - 2 * math.asin(math.sqrt(p1)))
        return math.ceil(((za + zb) / h) ** 2 * (1 + 1 / ratio))
    if method != "pooled":
        raise ValueError("method must be 'pooled' or 'arcsine'")
    pbar = (p1 + ratio * p2) / (1 + ratio)
    num = za * math.sqrt(pbar * (1 - pbar) * (1 + 1 / ratio)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / ratio)
    return math.ceil((num / (p2 - p1)) ** 2)


def sample_size_means(sd: float, mde_abs: float, *, alpha: float = 0.05, power: float = 0.8,
                      two_sided: bool = True, ratio: float = 1.0, t_correction: bool = True) -> int:
    """Users needed in the control arm to detect a mean difference `mde_abs` with common SD `sd`."""
    if sd <= 0 or mde_abs == 0:
        raise ValueError("sd must be > 0 and mde_abs non-zero")
    za, zb = _z(alpha, two_sided), stats.norm.ppf(power)
    n = (za + zb) ** 2 * sd ** 2 * (1 + 1 / ratio) / mde_abs ** 2
    if t_correction:  # iterate with t quantiles (matches statsmodels TTestIndPower closely)
        for _ in range(50):
            df = n * (1 + ratio) - 2
            ta = stats.t.ppf(1 - alpha / 2, df) if two_sided else stats.t.ppf(1 - alpha, df)
            tb = stats.t.ppf(power, df)
            n_new = (ta + tb) ** 2 * sd ** 2 * (1 + 1 / ratio) / mde_abs ** 2
            if abs(n_new - n) < 1e-6:
                break
            n = n_new
    return math.ceil(n)


def power_proportions(p_control: float, p_treatment: float, n_per_arm: int, *, alpha: float = 0.05,
                      two_sided: bool = True) -> float:
    """Approximate power of the pooled two-proportion z-test."""
    p1, p2, n = p_control, p_treatment, n_per_arm
    pbar = (p1 + p2) / 2
    se0 = math.sqrt(2 * pbar * (1 - pbar) / n)
    se1 = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n)
    d = abs(p2 - p1)
    za = _z(alpha, two_sided)
    pw = stats.norm.cdf((d - za * se0) / se1)
    if two_sided:
        pw += stats.norm.cdf((-d - za * se0) / se1)
    return float(pw)


def power_means(sd: float, mde_abs: float, n_per_arm: int, *, alpha: float = 0.05, two_sided: bool = True) -> float:
    """Power of a two-sample t-test (noncentral t), equal n and SD."""
    df = 2 * n_per_arm - 2
    nc = abs(mde_abs) / (sd * math.sqrt(2 / n_per_arm))
    if two_sided:
        tc = stats.t.ppf(1 - alpha / 2, df)
        return float(stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))
    tc = stats.t.ppf(1 - alpha, df)
    return float(stats.nct.sf(tc, df, nc))
