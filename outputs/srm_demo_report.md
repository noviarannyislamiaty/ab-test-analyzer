# A/B test decision report: paywall_v2 with logging bug (SRM demo)
_Client: Cobalt Fictional Apps (fictional). All data synthetic._

## Recommendation: **DO NOT DECIDE - investigate sample ratio mismatch**

Traffic split differs from the planned ratio (chi-square p = 7.2e-05). Results are not trustworthy until the assignment or logging bug is found.

## 1. Data quality: sample ratio mismatch (SRM)

Users: control 23,826, treatment 22,967. Chi-square = 15.77, p = 7.16e-05 (alarm threshold 0.001). **SRM detected: do not trust the results below.**

## 2. Metrics (frequentist)

Multiple-testing correction across 3 metrics: **holm**, alpha = 0.05.

| Metric | Test | Control | Treatment | Rel. lift | 95% CI (rel.) | p | adj. p | Significant |
|---|---|---|---|---|---|---|---|---|
| converted | two-proportion z | 0.0985 | 0.1119 | +13.55% | +7.70% to +19.73% | 2.5e-06 | 5e-06 | yes |
| revenue | Welch t + CUPED | 4.5008 | 4.8609 | +6.42% | +4.55% to +8.29% | 1.74e-11 | 5.21e-11 | yes |
| sessions | Welch t | 4.2167 | 4.2582 | +0.98% | -0.11% to +2.08% | 0.0782 | 0.0782 | no |

![Lift by metric](figures/srm_demo_report_lift.png)

Supporting checks:

- **revenue**: CUPED (theta = 0.729) cut the variance of the estimate by **51.0%**; standard error 0.0613 -> 0.0429. Raw Welch p = 4.4e-09, CUPED p = 1.74e-11.
- **revenue** robustness check, Mann-Whitney U: p = 7.17e-08, rank-biserial r = +0.029.
- **sessions** robustness check, Mann-Whitney U: p = 0.138, rank-biserial r = +0.008.

## 3. Bayesian view of conversion (Beta(1,1) prior)

- Probability treatment beats control: **100.00%**
- Expected loss if we ship treatment: 4.27e-09 (absolute conversion)
- Expected loss if we keep control: 1.33e-02
- Relative lift: mean +13.59%, 95% credible interval +7.71% to +19.73%
- Bayesian decision rule (P >= 95% and loss <= threshold): **ship treatment**

![Posterior distributions](figures/srm_demo_report_posterior.png)

## 4. Segment breakdown (exploratory, BH-corrected)

| Segment | Level | Control CVR | Treatment CVR | Rel. lift | 95% CI | q-value |
|---|---|---|---|---|---|---|
| platform | android | 0.0921 | 0.1122 | +21.83% | +12.43% to +32.01% | 3.45e-06 |
| platform | ios | 0.1167 | 0.1291 | +10.63% | +2.45% to +19.47% | 0.0166 |
| platform | web | 0.0688 | 0.0669 | -2.79% | -18.22% to +15.56% | 0.749 |
| user_type | new | 0.0895 | 0.0942 | +5.29% | -3.32% to +14.67% | 0.295 |
| user_type | returning | 0.1060 | 0.1258 | +18.78% | +11.02% to +27.08% | 2.83e-06 |

Segment results are for generating hypotheses, not for shipping decisions: the test was not powered per segment.

![Segments](figures/srm_demo_report_segments.png)

## 5. Power context

Baseline conversion 9.85%. The dotted line marks this test's size per arm.

![Power curve](figures/srm_demo_report_power.png)

## How to read this

- *p-value*: how surprising the data would be if the change did nothing. Below alpha after correction = significant.
- *Confidence interval*: plausible range for the true lift. If it excludes 0 the result is significant.
- *Probability to beat*: Bayesian chance that treatment is truly better, given the data and a flat prior.
- *Expected loss*: average conversion you would give up by shipping, in the scenarios where it is actually worse.
