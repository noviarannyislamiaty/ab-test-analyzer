"""Sample ratio mismatch (SRM) check via chi-square goodness of fit."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import stats


@dataclass
class SRMResult:
    observed: dict
    expected: dict
    chi2: float
    p_value: float
    threshold: float
    mismatch: bool

    def to_dict(self):
        return asdict(self)


def srm_check(counts: dict, expected_ratio: dict | None = None, threshold: float = 0.001) -> SRMResult:
    """Flag SRM when the chi-square p-value is below `threshold` (industry default 0.001)."""
    names = list(counts)
    obs = np.array([counts[k] for k in names], dtype=float)
    if expected_ratio is None:
        expected_ratio = {k: 1.0 for k in names}
    w = np.array([expected_ratio[k] for k in names], dtype=float)
    exp = obs.sum() * w / w.sum()
    chi2, p = stats.chisquare(obs, exp)
    return SRMResult({k: int(v) for k, v in zip(names, obs)}, {k: float(v) for k, v in zip(names, exp)},
                     float(chi2), float(p), threshold, bool(p < threshold))
