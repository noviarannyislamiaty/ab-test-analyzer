"""Bayesian Beta-Binomial analysis for conversion metrics."""
from __future__ import annotations

import numpy as np
from scipy import integrate, stats


def posterior_params(x: int, n: int, prior_a: float = 1.0, prior_b: float = 1.0) -> tuple[float, float]:
    return prior_a + x, prior_b + n - x


def beta_binomial_ab(x_c: int, n_c: int, x_t: int, n_t: int, prior_a: float = 1.0, prior_b: float = 1.0,
                     draws: int = 200_000, seed: int = 0, cred: float = 0.95) -> dict:
    """Monte Carlo posterior summaries.

    prob_t_beats_c = P(p_t > p_c | data)
    expected_loss_t = E[max(p_c - p_t, 0)]  (absolute conversion you lose by shipping treatment if it is worse)
    expected_loss_c = E[max(p_t - p_c, 0)]
    """
    ac, bc = posterior_params(x_c, n_c, prior_a, prior_b)
    at, bt = posterior_params(x_t, n_t, prior_a, prior_b)
    rng = np.random.default_rng(seed)
    pc = rng.beta(ac, bc, draws)
    pt = rng.beta(at, bt, draws)
    lift = pt / pc - 1
    lo, hi = (1 - cred) / 2, 1 - (1 - cred) / 2
    return {"posterior_control": (float(ac), float(bc)), "posterior_treatment": (float(at), float(bt)),
            "prob_t_beats_c": float((pt > pc).mean()),
            "expected_loss_t": float(np.maximum(pc - pt, 0).mean()),
            "expected_loss_c": float(np.maximum(pt - pc, 0).mean()),
            "lift_mean": float(lift.mean()),
            "lift_cri_low": float(np.quantile(lift, lo)), "lift_cri_high": float(np.quantile(lift, hi)),
            "draws": draws}


def prob_beat_exact(ac: float, bc: float, at: float, bt: float) -> float:
    """P(p_t > p_c) by 1-D numerical integration: integral f_t(x) * F_c(x) dx."""
    val, _ = integrate.quad(lambda x: stats.beta.pdf(x, at, bt) * stats.beta.cdf(x, ac, bc), 0, 1, limit=200,
                            points=[at / (at + bt), ac / (ac + bc)])
    return float(val)


def decide(prob_beat: float, loss_t: float, loss_threshold: float, prob_threshold: float = 0.95) -> str:
    if prob_beat >= prob_threshold and loss_t <= loss_threshold:
        return "ship treatment"
    if prob_beat <= 1 - prob_threshold:
        return "keep control"
    return "keep collecting data"
