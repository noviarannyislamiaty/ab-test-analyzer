"""Fast Monte Carlo checks: type-I error ~ alpha under H0, power ~ target under H1."""
import pytest

from abtest.power import sample_size_means, sample_size_proportions
from abtest.simulate import sim_cuped, sim_means, sim_peeking, sim_proportions


def test_ztest_type1_error_near_alpha():
    r = sim_proportions(0.10, 0.10, 5_000, sims=10_000, seed=11)
    assert 0.042 <= r["rejection_rate"] <= 0.058  # ~ +/- 3.6 MC standard errors


def test_ztest_power_near_target_at_designed_n():
    n = sample_size_proportions(0.10, 0.10, power=0.8)
    r = sim_proportions(0.10, 0.11, n, sims=10_000, seed=12)
    assert r["rejection_rate"] == pytest.approx(0.80, abs=0.015)


def test_welch_and_mann_whitney_type1_on_skewed_data():
    for test in ("welch", "mannwhitney"):
        r = sim_means(0.0, 300, sims=2_000, test=test, dist="lognormal", seed=13)
        assert 0.035 <= r["rejection_rate"] <= 0.068, test


def test_welch_power_near_target():
    n = sample_size_means(1.0, 0.2)
    r = sim_means(0.2, n, sims=2_000, seed=14)
    assert r["rejection_rate"] == pytest.approx(0.80, abs=0.03)


def test_cuped_keeps_alpha_and_boosts_power():
    null = sim_cuped(0.7, 0.0, 400, sims=2_000, seed=15)
    assert 0.035 <= null["cuped_rejection_rate"] <= 0.065
    assert null["variance_reduction"] == pytest.approx(0.49, abs=0.02)
    alt = sim_cuped(0.7, 0.2, 400, sims=2_000, seed=16)
    assert alt["cuped_rejection_rate"] > alt["raw_rejection_rate"] + 0.1


def test_peeking_inflates_false_positives():
    r = sim_peeking(0.10, 14_000, looks=10, sims=4_000, seed=17)
    assert r["fpr_single_look"] < 0.065
    assert r["fpr_with_peeking"] > 0.12
