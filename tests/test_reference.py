"""Correctness against scipy / statsmodels reference implementations."""
import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_effectsize, proportions_ztest

from abtest.bayes import beta_binomial_ab, prob_beat_exact
from abtest.cuped import cuped_test
from abtest.frequentist import mann_whitney, two_proportion_ztest, welch_ttest
from abtest.multiple import benjamini_hochberg, holm
from abtest.power import power_means, power_proportions, sample_size_means, sample_size_proportions
from abtest.srm import srm_check


@pytest.mark.parametrize("p0,mde", [(0.05, 0.2), (0.10, 0.10), (0.30, 0.05)])
def test_sample_size_arcsine_matches_statsmodels(p0, mde):
    ref = NormalIndPower().solve_power(proportion_effectsize(p0 * (1 + mde), p0), alpha=0.05, power=0.8)
    assert sample_size_proportions(p0, mde, method="arcsine") == int(np.ceil(ref))


def test_sample_size_pooled_close_to_reference_and_power_hits_target():
    n = sample_size_proportions(0.10, 0.10)
    ref = NormalIndPower().solve_power(proportion_effectsize(0.11, 0.10), alpha=0.05, power=0.8)
    assert abs(n - ref) / ref < 0.01
    assert power_proportions(0.10, 0.11, n) == pytest.approx(0.80, abs=0.002)


@pytest.mark.parametrize("d", [0.05, 0.1, 0.3])
def test_sample_size_means_matches_ttest_power(d):
    ref = TTestIndPower().solve_power(d, alpha=0.05, power=0.8)
    assert abs(sample_size_means(1.0, d) - ref) <= 1
    assert power_means(1.0, d, 100) == pytest.approx(TTestIndPower().power(d, 100, 0.05), abs=1e-6)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        sample_size_proportions(0.1)
    with pytest.raises(ValueError):
        sample_size_proportions(0.95, 0.2)
    with pytest.raises(ValueError):
        sample_size_means(0, 1)


def test_ztest_and_ci_match_statsmodels():
    r = two_proportion_ztest(480, 5000, 540, 5100)
    z, p = proportions_ztest([540, 480], [5100, 5000])
    assert r["stat"] == pytest.approx(z) and r["p_value"] == pytest.approx(p)
    lo, hi = confint_proportions_2indep(540, 5100, 480, 5000, method="wald", compare="diff")
    assert r["ci_low"] == pytest.approx(lo) and r["ci_high"] == pytest.approx(hi)


def test_welch_matches_scipy():
    rng = np.random.default_rng(1)
    a, b = rng.normal(10, 2, 300), rng.normal(10.4, 3, 250)
    r = welch_ttest(a, b)
    ref = stats.ttest_ind(b, a, equal_var=False)
    ci = ref.confidence_interval(0.95)
    assert r["stat"] == pytest.approx(ref.statistic) and r["p_value"] == pytest.approx(ref.pvalue)
    assert r["ci_low"] == pytest.approx(ci.low) and r["ci_high"] == pytest.approx(ci.high)


def test_mann_whitney_matches_scipy_with_ties():
    rng = np.random.default_rng(2)
    a, b = rng.poisson(3, 400).astype(float), rng.poisson(3.3, 380).astype(float)  # many ties
    r = mann_whitney(a, b)
    ref = stats.mannwhitneyu(b, a, alternative="two-sided", method="asymptotic", use_continuity=False)
    assert r["u_treatment"] == pytest.approx(ref.statistic) and r["p_value"] == pytest.approx(ref.pvalue)


def test_srm_matches_scipy_and_flags_bug():
    r = srm_check({"control": 10_000, "treatment": 10_150})
    assert r.p_value == pytest.approx(stats.chisquare([10_000, 10_150]).pvalue)
    assert not r.mismatch
    assert srm_check({"control": 10_000, "treatment": 9_400}).mismatch
    # unequal planned split 90/10 respected
    assert not srm_check({"c": 9_000, "t": 1_010}, {"c": 0.9, "t": 0.1}).mismatch


def test_holm_and_bh_match_statsmodels():
    p = np.random.default_rng(3).uniform(0, 0.1, 12)
    for fn, method in [(holm, "holm"), (benjamini_hochberg, "fdr_bh")]:
        rej, adj = fn(p, 0.05)
        rrej, radj, _, _ = multipletests(p, 0.05, method)
        np.testing.assert_allclose(adj, radj)
        np.testing.assert_array_equal(rej, rrej)


def test_bayes_mc_matches_numerical_integration():
    r = beta_binomial_ab(200, 2000, 235, 2000, draws=400_000, seed=4)
    exact = prob_beat_exact(*r["posterior_control"], *r["posterior_treatment"])
    assert r["prob_t_beats_c"] == pytest.approx(exact, abs=0.004)
    # identical data -> symmetric: P ~ 0.5, equal expected losses
    s = beta_binomial_ab(100, 1000, 100, 1000, seed=5)
    assert s["prob_t_beats_c"] == pytest.approx(0.5, abs=0.01)
    assert s["expected_loss_t"] == pytest.approx(s["expected_loss_c"], rel=0.05)


def test_cuped_variance_reduction_and_unbiased():
    rng = np.random.default_rng(6)
    n, rho = 20_000, 0.8
    x = rng.normal(0, 1, (2, n)); e = rng.normal(0, 1, (2, n))
    y = rho * x + np.sqrt(1 - rho ** 2) * e
    y[1] += 0.05
    r = cuped_test(y[0], x[0], y[1], x[1])
    assert r["variance_reduction"] == pytest.approx(rho ** 2, abs=0.02)
    assert r["diff"] == pytest.approx(0.05, abs=3 * r["se"])
    assert r["se"] < r["raw_se"]
