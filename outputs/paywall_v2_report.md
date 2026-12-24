# A/B test decision report: paywall_v2 (new subscription paywall)
_Client: Cobalt Fictional Apps (fictional). All data synthetic._

## Recommendation: **SHIP treatment**

Primary metric 'converted' improved by +13.8% (95% CI +8.0% to +20.0%), significant after holm correction (adjusted p = 2.28e-06), and no guardrail metric got significantly worse.

## 1. Data quality: sample ratio mismatch (SRM)

Users: control 23,826, treatment 24,174. Chi-square = 2.52, p = 0.112 (alarm threshold 0.001). No SRM detected; the split matches the plan.

## 2. Metrics (frequentist)

Multiple-testing correction across 3 metrics: **holm**, alpha = 0.05.

| Metric | Test | Control | Treatment | Rel. lift | 95% CI (rel.) | p | adj. p | Significant |
|---|---|---|---|---|---|---|---|---|
| converted | two-proportion z | 0.0985 | 0.1121 | +13.85% | +8.05% to +19.96% | 1.14e-06 | 2.28e-06 | yes |
| revenue | Welch t + CUPED | 4.5008 | 4.8506 | +6.14% | +4.31% to +7.98% | 5.46e-11 | 1.64e-10 | yes |
| sessions | Welch t | 4.2167 | 4.2580 | +0.98% | -0.10% to +2.06% | 0.0748 | 0.0748 | no |

![Lift by metric](figures/paywall_v2_report_lift.png)

Supporting checks:

- **revenue**: CUPED (theta = 0.730) cut the variance of the estimate by **51.2%**; standard error 0.0604 -> 0.0422. Raw Welch p = 6.88e-09, CUPED p = 5.46e-11.
- **revenue** robustness check, Mann-Whitney U: p = 7.76e-08, rank-biserial r = +0.028.
- **sessions** robustness check, Mann-Whitney U: p = 0.107, rank-biserial r = +0.008.

## 3. Bayesian view of conversion (Beta(1,1) prior)

- Probability treatment beats control: **100.00%**
- Expected loss if we ship treatment: 2.08e-09 (absolute conversion)
- Expected loss if we keep control: 1.36e-02
- Relative lift: mean +13.88%, 95% credible interval +8.06% to +19.97%
- Bayesian decision rule (P >= 95% and loss <= threshold): **ship treatment**

![Posterior distributions](figures/paywall_v2_report_posterior.png)

## 4. Segment breakdown (exploratory, BH-corrected)

| Segment | Level | Control CVR | Treatment CVR | Rel. lift | 95% CI | q-value |
|---|---|---|---|---|---|---|
| platform | android | 0.0921 | 0.1116 | +21.17% | +11.92% to +31.19% | 5.1e-06 |
| platform | ios | 0.1167 | 0.1301 | +11.48% | +3.34% to +20.25% | 0.00821 |
| platform | web | 0.0688 | 0.0677 | -1.58% | -17.01% to +16.71% | 0.854 |
| user_type | new | 0.0895 | 0.0949 | +6.11% | -2.45% to +15.41% | 0.209 |
| user_type | returning | 0.1060 | 0.1258 | +18.72% | +11.05% to +26.92% | 2.25e-06 |

Segment results are for generating hypotheses, not for shipping decisions: the test was not powered per segment.

![Segments](figures/paywall_v2_report_segments.png)

## 5. Power context

Baseline conversion 9.85%. The dotted line marks this test's size per arm.

![Power curve](figures/paywall_v2_report_power.png)

## How to read this

- *p-value*: how surprising the data would be if the change did nothing. Below alpha after correction = significant.
- *Confidence interval*: plausible range for the true lift. If it excludes 0 the result is significant.
- *Probability to beat*: Bayesian chance that treatment is truly better, given the data and a flat prior.
- *Expected loss*: average conversion you would give up by shipping, in the scenarios where it is actually worse.
