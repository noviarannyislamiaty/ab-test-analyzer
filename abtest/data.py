"""Seeded synthetic experiment data for the fictional client "Cobalt Fictional Apps".

Every number here is simulated. The ground truth is returned with the data so the
analysis can be checked against it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PLATFORMS = ["android", "ios", "web"]
PLATFORM_P = [0.45, 0.40, 0.15]
PLATFORM_BASE_CVR = {"android": 0.095, "ios": 0.115, "web": 0.075}
# Relative conversion lift of the new paywall by platform (web gets none: heterogeneous effect)
TRUE_CVR_LIFT = {"android": 0.10, "ios": 0.10, "web": 0.0}
TRUE_REVENUE_LIFT = 0.04   # +4% revenue per user
TRUE_SESSIONS_LIFT = 0.0   # guardrail metric, no real effect


def generate_experiment(n_users: int = 48_000, seed: int = 2026, treatment_share: float = 0.5,
                        srm_drop: float = 0.0) -> pd.DataFrame:
    """User-level data for experiment "paywall_v2" at Cobalt Fictional Apps.

    srm_drop: fraction of treatment users silently lost (simulates a logging bug -> SRM).
    """
    rng = np.random.default_rng(seed)
    variant = np.where(rng.random(n_users) < treatment_share, "treatment", "control")
    platform = rng.choice(PLATFORMS, size=n_users, p=PLATFORM_P)
    returning = rng.random(n_users) < 0.55
    # latent spend level drives both pre-period and experiment-period revenue (CUPED covariate)
    spend = rng.gamma(shape=0.8, scale=5.0, size=n_users) * np.where(returning, 1.3, 0.7)
    pre_revenue = spend * rng.lognormal(0.0, 0.45, n_users)
    is_t = variant == "treatment"
    revenue = spend * rng.lognormal(0.0, 0.45, n_users) * np.where(is_t, 1 + TRUE_REVENUE_LIFT, 1.0)
    base = np.array([PLATFORM_BASE_CVR[p] for p in platform]) * np.where(returning, 1.15, 0.85)
    lift = np.array([TRUE_CVR_LIFT[p] for p in platform])
    p_conv = np.clip(base * np.where(is_t, 1 + lift, 1.0), 0, 1)
    converted = (rng.random(n_users) < p_conv).astype(int)
    sessions = rng.poisson(3.0 + 0.3 * spend) * 1.0
    df = pd.DataFrame({
        "user_id": [f"u{i:06d}" for i in range(n_users)], "variant": variant, "platform": platform,
        "user_type": np.where(returning, "returning", "new"), "pre_revenue": pre_revenue.round(2),
        "converted": converted, "revenue": revenue.round(2), "sessions": sessions.astype(int),
    })
    if srm_drop > 0:
        drop = is_t & (rng.random(n_users) < srm_drop)
        df = df[~drop].reset_index(drop=True)
    return df
