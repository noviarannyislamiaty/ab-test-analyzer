"""FastAPI service.  Run:  uvicorn abtest.api:app --reload"""
from __future__ import annotations

from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .bayes import beta_binomial_ab, decide
from .cuped import cuped_test
from .frequentist import mann_whitney, two_proportion_ztest, welch_ttest
from .multiple import correct
from .power import sample_size_means, sample_size_proportions
from .srm import srm_check

app = FastAPI(title="A/B Test Analyzer", version="0.1.0")


class SampleSizeReq(BaseModel):
    kind: str = Field("proportions", pattern="^(proportions|means)$")
    baseline: Optional[float] = None
    mde: float
    sd: Optional[float] = None
    alpha: float = 0.05
    power: float = 0.8


class ProportionsReq(BaseModel):
    conversions_control: int = Field(ge=0)
    users_control: int = Field(gt=0)
    conversions_treatment: int = Field(ge=0)
    users_treatment: int = Field(gt=0)
    alpha: float = 0.05
    loss_threshold: float = 0.001


class MeansReq(BaseModel):
    control: list[float]
    treatment: list[float]
    covariate_control: Optional[list[float]] = None
    covariate_treatment: Optional[list[float]] = None
    alpha: float = 0.05


class SRMReq(BaseModel):
    counts: dict[str, int]
    expected_ratio: Optional[dict[str, float]] = None
    threshold: float = 0.001


class CorrectionReq(BaseModel):
    p_values: list[float]
    method: str = Field("holm", pattern="^(holm|bh|none)$")
    alpha: float = 0.05


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/sample-size")
def sample_size(r: SampleSizeReq):
    try:
        if r.kind == "proportions":
            if r.baseline is None:
                raise ValueError("baseline required")
            n = sample_size_proportions(r.baseline, r.mde, alpha=r.alpha, power=r.power)
        else:
            if r.sd is None:
                raise ValueError("sd required")
            n = sample_size_means(r.sd, r.mde, alpha=r.alpha, power=r.power)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"n_per_arm": n, "total": 2 * n}


@app.post("/srm")
def srm(r: SRMReq):
    return srm_check(r.counts, r.expected_ratio, r.threshold).to_dict()


@app.post("/test/proportions")
def test_proportions(r: ProportionsReq):
    if r.conversions_control > r.users_control or r.conversions_treatment > r.users_treatment:
        raise HTTPException(422, "conversions cannot exceed users")
    z = two_proportion_ztest(r.conversions_control, r.users_control, r.conversions_treatment, r.users_treatment, r.alpha)
    b = beta_binomial_ab(r.conversions_control, r.users_control, r.conversions_treatment, r.users_treatment, draws=100_000)
    b["decision"] = decide(b["prob_t_beats_c"], b["expected_loss_t"], r.loss_threshold)
    return {"frequentist": z, "bayesian": b}


@app.post("/test/means")
def test_means(r: MeansReq):
    if len(r.control) < 2 or len(r.treatment) < 2:
        raise HTTPException(422, "need at least 2 observations per arm")
    out = {"welch": welch_ttest(r.control, r.treatment, r.alpha), "mann_whitney": mann_whitney(r.control, r.treatment)}
    if r.covariate_control is not None and r.covariate_treatment is not None:
        if len(r.covariate_control) != len(r.control) or len(r.covariate_treatment) != len(r.treatment):
            raise HTTPException(422, "covariate length must match metric length")
        out["cuped"] = cuped_test(np.array(r.control), np.array(r.covariate_control),
                                  np.array(r.treatment), np.array(r.covariate_treatment), r.alpha)
    return out


@app.post("/correct")
def correct_pvalues(r: CorrectionReq):
    rej, adj = correct(r.p_values, r.method, r.alpha)
    return {"reject": [bool(x) for x in rej], "p_adjusted": [float(x) for x in adj]}
