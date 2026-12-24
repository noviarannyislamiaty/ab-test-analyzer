"""Vectorised Monte Carlo checks: type-I error under H0, power under H1, CUPED variance reduction, peeking."""
from __future__ import annotations

import numpy as np
from scipy import stats

from .power import sample_size_proportions, sample_size_means


def _ztest_vec(xc, nc, xt, nt):
    pc, pt = xc / nc, xt / nt
    pp = (xc + xt) / (nc + nt)
    se = np.sqrt(pp * (1 - pp) * (1 / nc + 1 / nt))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (pt - pc) / se, 0.0)
    return 2 * stats.norm.sf(np.abs(z))


def _welch_vec(a, b):
    na, nb = a.shape[1], b.shape[1]
    va, vb = a.var(axis=1, ddof=1) / na, b.var(axis=1, ddof=1) / nb
    t = (b.mean(axis=1) - a.mean(axis=1)) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    return 2 * stats.t.sf(np.abs(t), df)


def sim_proportions(p_c: float, p_t: float, n_per_arm: int, sims: int = 10_000, alpha: float = 0.05,
                    seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    xc = rng.binomial(n_per_arm, p_c, sims)
    xt = rng.binomial(n_per_arm, p_t, sims)
    rate = float((_ztest_vec(xc, n_per_arm, xt, n_per_arm) < alpha).mean())
    return {"rejection_rate": rate, "mc_se": float(np.sqrt(rate * (1 - rate) / sims)), "sims": sims,
            "n_per_arm": n_per_arm}


def sim_means(effect_sd: float, n_per_arm: int, sims: int = 2_000, alpha: float = 0.05, test: str = "welch",
              dist: str = "normal", seed: int = 0, chunk: int = 500) -> dict:
    """effect_sd: true mean shift in units of SD. dist 'lognormal' gives a skewed revenue-like metric."""
    rng = np.random.default_rng(seed)
    rejects = 0
    for start in range(0, sims, chunk):
        k = min(chunk, sims - start)
        if dist == "normal":
            a = rng.normal(0, 1, (k, n_per_arm))
            b = rng.normal(effect_sd, 1, (k, n_per_arm))
        elif dist == "lognormal":
            sd = np.sqrt((np.e - 1) * np.e)  # SD of lognormal(0,1)
            a = rng.lognormal(0, 1, (k, n_per_arm))
            b = rng.lognormal(0, 1, (k, n_per_arm)) + effect_sd * sd
        else:
            raise ValueError(dist)
        if test == "welch":
            p = _welch_vec(a, b)
        elif test == "mannwhitney":
            p = stats.mannwhitneyu(b, a, axis=1, alternative="two-sided", method="asymptotic").pvalue
        else:
            raise ValueError(test)
        rejects += int((p < alpha).sum())
    rate = rejects / sims
    return {"rejection_rate": rate, "mc_se": float(np.sqrt(rate * (1 - rate) / sims)), "sims": sims,
            "n_per_arm": n_per_arm}


def sim_cuped(rho: float, effect_sd: float, n_per_arm: int, sims: int = 2_000, alpha: float = 0.05,
              seed: int = 0, chunk: int = 500) -> dict:
    """Correlated (x, y) bivariate normal; compares raw Welch vs CUPED Welch (pooled theta)."""
    rng = np.random.default_rng(seed)
    rej_raw = rej_cup = 0
    var_ratios = []
    for start in range(0, sims, chunk):
        k = min(chunk, sims - start)
        xa = rng.normal(0, 1, (k, n_per_arm)); xb = rng.normal(0, 1, (k, n_per_arm))
        ea = rng.normal(0, 1, (k, n_per_arm)); eb = rng.normal(0, 1, (k, n_per_arm))
        s = np.sqrt(1 - rho ** 2)
        ya = rho * xa + s * ea
        yb = rho * xb + s * eb + effect_sd
        x = np.concatenate([xa, xb], axis=1); y = np.concatenate([ya, yb], axis=1)
        xm = x.mean(axis=1, keepdims=True); ym = y.mean(axis=1, keepdims=True)
        theta = ((x - xm) * (y - ym)).sum(axis=1, keepdims=True) / ((x - xm) ** 2).sum(axis=1, keepdims=True)
        aa, bb = ya - theta * (xa - xm), yb - theta * (xb - xm)
        rej_raw += int((_welch_vec(ya, yb) < alpha).sum())
        rej_cup += int((_welch_vec(aa, bb) < alpha).sum())
        var_ratios.append(aa.var(axis=1, ddof=1) / ya.var(axis=1, ddof=1))
    vr = np.concatenate(var_ratios)
    return {"raw_rejection_rate": rej_raw / sims, "cuped_rejection_rate": rej_cup / sims,
            "variance_reduction": float(1 - vr.mean()), "theory_variance_reduction": rho ** 2, "sims": sims}


def sim_peeking(p: float, n_per_arm: int, looks: int = 14, sims: int = 5_000, alpha: float = 0.05,
                seed: int = 0) -> dict:
    """Under H0, stop at the first of `looks` equally spaced interim analyses with p < alpha."""
    rng = np.random.default_rng(seed)
    step = n_per_arm // looks
    xc = rng.binomial(step, p, (sims, looks)).cumsum(axis=1)
    xt = rng.binomial(step, p, (sims, looks)).cumsum(axis=1)
    ns = step * np.arange(1, looks + 1)
    pv = _ztest_vec(xc, ns, xt, ns)
    return {"fpr_single_look": float((pv[:, -1] < alpha).mean()), "fpr_with_peeking": float((pv < alpha).any(axis=1).mean()),
            "looks": looks, "sims": sims}


def calibration_suite(sims_prop: int = 20_000, sims_means: int = 4_000, seed: int = 7) -> dict:
    """The numbers quoted in the README. Designs each study with the calculator, then simulates it."""
    alpha, power = 0.05, 0.8
    p0, mde = 0.10, 0.10
    n_prop = sample_size_proportions(p0, mde, alpha=alpha, power=power)
    n_mean = sample_size_means(1.0, 0.1, alpha=alpha, power=power)
    out = {"design": {"alpha": alpha, "target_power": power, "prop_baseline": p0, "prop_mde_rel": mde,
                      "n_prop_per_arm": n_prop, "mean_mde_sd": 0.1, "n_mean_per_arm": n_mean}}
    out["ztest_null"] = sim_proportions(p0, p0, n_prop, sims_prop, alpha, seed)
    out["ztest_alt"] = sim_proportions(p0, p0 * (1 + mde), n_prop, sims_prop, alpha, seed + 1)
    out["welch_null"] = sim_means(0.0, n_mean, sims_means, alpha, "welch", seed=seed + 2)
    out["welch_alt"] = sim_means(0.1, n_mean, sims_means, alpha, "welch", seed=seed + 3)
    out["welch_null_skewed"] = sim_means(0.0, n_mean, sims_means, alpha, "welch", "lognormal", seed=seed + 4)
    out["mw_null_skewed"] = sim_means(0.0, n_mean, sims_means, alpha, "mannwhitney", "lognormal", seed=seed + 5)
    out["cuped_null"] = sim_cuped(0.7, 0.0, n_mean, sims_means, alpha, seed + 6)
    out["cuped_alt"] = sim_cuped(0.7, 0.1, n_mean, sims_means, alpha, seed + 7)
    out["peeking"] = sim_peeking(p0, n_prop, 14, sims_prop // 2, alpha, seed + 8)
    return out
