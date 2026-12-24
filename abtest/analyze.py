"""End-to-end experiment analysis on a user-level DataFrame."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .bayes import beta_binomial_ab, decide
from .cuped import cuped_test
from .frequentist import mann_whitney, two_proportion_ztest, welch_ttest
from .multiple import correct
from .srm import srm_check


@dataclass
class Config:
    variant_col: str = "variant"
    control: str = "control"
    treatment: str = "treatment"
    conversion_metric: str = "converted"
    continuous_metrics: list = field(default_factory=lambda: ["revenue", "sessions"])
    covariates: dict = field(default_factory=lambda: {"revenue": "pre_revenue"})  # metric -> CUPED covariate
    primary_metric: str = "converted"
    segment_cols: list = field(default_factory=lambda: ["platform", "user_type"])
    alpha: float = 0.05
    correction: str = "holm"
    expected_ratio: dict = field(default_factory=lambda: {"control": 1.0, "treatment": 1.0})
    srm_threshold: float = 0.001
    loss_threshold: float = 0.001  # max acceptable expected absolute conversion loss
    experiment_name: str = "experiment"
    client: str = "client"


def analyze(df: pd.DataFrame, cfg: Config | None = None) -> dict:
    cfg = cfg or Config()
    c = df[df[cfg.variant_col] == cfg.control]
    t = df[df[cfg.variant_col] == cfg.treatment]
    srm = srm_check({cfg.control: len(c), cfg.treatment: len(t)}, cfg.expected_ratio, cfg.srm_threshold)

    metrics = []
    m = cfg.conversion_metric
    z = two_proportion_ztest(int(c[m].sum()), len(c), int(t[m].sum()), len(t), cfg.alpha)
    bayes = beta_binomial_ab(int(c[m].sum()), len(c), int(t[m].sum()), len(t))
    bayes["decision"] = decide(bayes["prob_t_beats_c"], bayes["expected_loss_t"], cfg.loss_threshold)
    metrics.append({"metric": m, "type": "binary", "primary_test": z, "bayes": bayes})

    for m in cfg.continuous_metrics:
        entry = {"metric": m, "type": "continuous", "welch": welch_ttest(c[m], t[m], cfg.alpha),
                 "mann_whitney": mann_whitney(c[m], t[m])}
        cov = cfg.covariates.get(m)
        if cov:
            entry["cuped"] = cuped_test(c[m].values, c[cov].values, t[m].values, t[cov].values, cfg.alpha)
            entry["primary_test"] = entry["cuped"]
        else:
            entry["primary_test"] = entry["welch"]
        metrics.append(entry)

    reject, adj = correct([e["primary_test"]["p_value"] for e in metrics], cfg.correction, cfg.alpha)
    for e, r, a in zip(metrics, reject, adj):
        e["p_adjusted"] = float(a)
        e["significant"] = bool(r)

    segments = []
    m = cfg.conversion_metric
    for col in cfg.segment_cols:
        for level, g in df.groupby(col):
            gc, gt = g[g[cfg.variant_col] == cfg.control], g[g[cfg.variant_col] == cfg.treatment]
            if len(gc) < 30 or len(gt) < 30:
                continue
            r = two_proportion_ztest(int(gc[m].sum()), len(gc), int(gt[m].sum()), len(gt), cfg.alpha)
            segments.append({"segment": col, "level": str(level), **r})
    if segments:
        rej, q = correct([s["p_value"] for s in segments], "bh", cfg.alpha)
        for s, r, qq in zip(segments, rej, q):
            s["q_value"] = float(qq)
            s["significant_bh"] = bool(r)

    result = {"experiment": cfg.experiment_name, "client": cfg.client, "alpha": cfg.alpha,
              "correction": cfg.correction, "n_control": len(c), "n_treatment": len(t), "srm": srm.to_dict(),
              "metrics": metrics, "segments": segments}
    result["recommendation"] = recommend(result, cfg)
    return result


def recommend(res: dict, cfg: Config) -> dict:
    """Plain-English decision rule. SRM blocks everything; otherwise primary metric drives the call."""
    if res["srm"]["mismatch"]:
        return {"decision": "DO NOT DECIDE - investigate sample ratio mismatch",
                "reason": "Traffic split differs from the planned ratio (chi-square p = "
                          f"{res['srm']['p_value']:.2g}). Results are not trustworthy until the assignment or logging bug is found."}
    prim = next(e for e in res["metrics"] if e["metric"] == cfg.primary_metric)
    pt = prim["primary_test"]
    harmed = [e["metric"] for e in res["metrics"] if e["metric"] != cfg.primary_metric
              and e["significant"] and e["primary_test"]["diff"] < 0]
    if prim["significant"] and pt["diff"] > 0 and not harmed:
        d = "SHIP treatment"
        why = (f"Primary metric '{prim['metric']}' improved by {pt['rel_lift']:+.1%} "
               f"(95% CI {pt['rel_ci_low']:+.1%} to {pt['rel_ci_high']:+.1%}), significant after {res['correction']} correction "
               f"(adjusted p = {prim['p_adjusted']:.3g}), and no guardrail metric got significantly worse.")
    elif prim["significant"] and pt["diff"] < 0:
        d = "KEEP control"
        why = f"Primary metric '{prim['metric']}' got worse ({pt['rel_lift']:+.1%}, adjusted p = {prim['p_adjusted']:.3g})."
    elif harmed:
        d = "DO NOT SHIP - guardrail harmed"
        why = f"Guardrail metric(s) {', '.join(harmed)} got significantly worse."
    else:
        d = "INCONCLUSIVE - keep control or extend the test"
        why = (f"Primary metric '{prim['metric']}' moved {pt['rel_lift']:+.1%} (95% CI {pt['rel_ci_low']:+.1%} to "
               f"{pt['rel_ci_high']:+.1%}); not significant after correction (adjusted p = {prim['p_adjusted']:.3g}).")
    return {"decision": d, "reason": why}


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
