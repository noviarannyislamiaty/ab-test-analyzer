# A/B Test Analyzer: Stats, Power & Auto Report

A Python toolkit, CLI and FastAPI service that takes a growth team's experiment from
"how many users do we need?" to "ship it or not?", with a plain-English decision report.

> **Client is fictional.** "Cobalt Fictional Apps" is an invented mobile-app company.
> Every dataset in this repo is synthetic and seeded. No real company, user or brand data is used.

![Treatment effect by metric](docs/lift_ci.png)

## Client problem

Cobalt Fictional Apps runs several paywall and onboarding experiments a month. Their
analysts were copying numbers into online calculators and spreadsheets, and three
things kept going wrong:

1. Tests were stopped early whenever the dashboard showed "significant" (peeking).
2. Five or six metrics were checked per test with no multiple-testing correction, so
   some "wins" were noise.
3. A logging bug once dropped part of the treatment group, and nobody noticed the
   broken 50/50 split (sample ratio mismatch) before the result was presented.

They wanted one tool that plans the test, checks data quality, runs the right tests,
and writes a report that a product manager can read.

## Solution

| Need | Module | Method |
|---|---|---|
| Plan the test | `abtest/power.py` | Sample size and power for proportions (pooled formula or Cohen's h) and means (t-corrected), unequal allocation supported |
| Data quality | `abtest/srm.py` | Sample ratio mismatch, chi-square goodness of fit, alarm at p < 0.001 |
| Frequentist tests | `abtest/frequentist.py` | Two-proportion z-test with Wald CI and delta-method CI for relative lift; Welch t-test with CI; Mann-Whitney U (tie-corrected) with rank-biserial effect size |
| Variance reduction | `abtest/cuped.py` | CUPED with pooled theta on a pre-period covariate |
| Bayesian view | `abtest/bayes.py` | Beta-Binomial posterior, probability to beat control, expected loss, credible interval for lift |
| Many metrics | `abtest/multiple.py` | Holm (family-wise error) and Benjamini-Hochberg (FDR) |
| Segments | `abtest/analyze.py` | Per-segment z-tests with BH q-values, labelled exploratory |
| Decision | `abtest/analyze.py` | SRM blocks any decision; primary metric plus guardrails drive SHIP / KEEP / INCONCLUSIVE |
| Report | `abtest/report.py`, `abtest/charts.py` | Markdown, standalone HTML (charts embedded) and JSON |
| Validation | `abtest/simulate.py` | Vectorised Monte Carlo for type-I error, power, CUPED gain and peeking |

## Architecture

```
                   +----------------------+
  user-level CSV ->|  analyze.py (Config) |--> result dict --> report.py --> .md / .html / .json
  (or synthetic    |   |- srm.py          |                     |
   data.py)        |   |- frequentist.py  |                     +--> charts.py --> PNG
                   |   |- cuped.py        |
                   |   |- bayes.py        |
                   |   |- multiple.py     |
                   +----------------------+
                        ^            ^
         cli.py --------+            +-------- api.py (FastAPI)
   generate | sample-size | analyze        /sample-size /srm /test/proportions
                                           /test/means /correct /health
   power.py  <--- sample-size planning
   simulate.py ---> Monte Carlo calibration (docs/calibration.png, outputs/calibration.json)
```

## How to run

```bash
python3 -m pip install -r requirements.txt

# 1. plan: users per arm for a 10% relative lift on a 10% baseline
python3 -m abtest.cli sample-size --baseline 0.10 --mde 0.10          # {"n_per_arm": 14751, ...}
python3 -m abtest.cli sample-size --sd 12.5 --mde 1.0                 # means

# 2. analyze: synthetic data -> report
python3 -m abtest.cli generate --out data/demo.csv --seed 2026
python3 -m abtest.cli analyze --data data/demo.csv --out-dir outputs/run --correction holm

# 3. API
uvicorn abtest.api:app --reload      # docs at http://127.0.0.1:8000/docs

# 4. rebuild every demo artefact (data/, outputs/, docs/ PNGs, calibration numbers; about 10 s)
python3 scripts/build_demo.py

# 5. tests
python3 -m pytest -q
```

Input format for `analyze`: one row per user with a `variant` column (`control` /
`treatment`), a binary `converted` column, any continuous metrics, optional
pre-period covariates for CUPED, and optional segment columns.

Example API call:

```bash
curl -X POST localhost:8000/test/proportions -H 'content-type: application/json' \
  -d '{"conversions_control":480,"users_control":5000,"conversions_treatment":560,"users_treatment":5000}'
```

## Measured results

All numbers below were produced by `python3 scripts/build_demo.py` and are stored in
`outputs/calibration.json` and `outputs/paywall_v2_report.json`.

### Monte Carlo calibration

Each study was first sized with this tool's own calculator (alpha = 0.05, power = 0.80),
then simulated.

| Check | Setting | Result | Expected |
|---|---|---|---|
| z-test type-I error | p = 10% both arms, n = 14,751/arm, 50,000 sims | **4.86%** (MC SE 0.10%) | 5% |
| z-test power | 10% -> 11%, n = 14,751/arm, 50,000 sims | **80.1%** (MC SE 0.18%) | 80% |
| Welch t type-I error | normal, n = 1,571/arm, 10,000 sims | **5.07%** | 5% |
| Welch t power | shift 0.1 SD, n = 1,571/arm, 10,000 sims | **80.7%** | 80% |
| Welch t type-I error, skewed data | lognormal, 10,000 sims | **5.25%** | 5% |
| Mann-Whitney type-I error, skewed data | lognormal, 10,000 sims | **5.08%** | 5% |
| CUPED type-I error | covariate correlation 0.7, 10,000 sims | **5.22%** | 5% |
| CUPED variance reduction | correlation 0.7 | **49.0%** | rho^2 = 49% |
| Power at the same n: raw vs CUPED | shift 0.1 SD | **79.9% -> 97.3%** | CUPED higher |
| Peeking, 14 interim looks under H0 | 25,000 sims | **22.2%** false positives vs 5.2% with one look | shows why not to peek |

![Calibration](docs/calibration.png)

### Demo experiment: "paywall_v2" at Cobalt Fictional Apps (synthetic)

48,000 users, seed 2026. Ground truth set in `abtest/data.py`: about +8.9% relative
conversion lift on Android and iOS and none on web, +4% revenue per user, no change
in sessions.

| Metric | Test | Relative lift | 95% CI | Holm-adjusted p |
|---|---|---|---|---|
| converted | two-proportion z | +13.85% | +8.05% to +19.96% | 2.3e-06 |
| revenue | Welch t + CUPED | +6.14% | +4.31% to +7.98% | 1.6e-10 |
| sessions | Welch t | +0.98% | -0.10% to +2.06% | 0.075 |

- SRM: 23,826 vs 24,174 users, chi-square p = 0.112, no mismatch.
- CUPED on revenue (pre-period revenue as covariate) cut the variance of the estimate by **51.2%**
  (standard error 0.0604 -> 0.0422).
- Bayesian: P(treatment beats control) > 99.99%, expected loss of shipping 2.1e-09.
- Segments: Android and iOS significant after BH; web not (true effect there is zero).
- Recommendation produced: **SHIP treatment**.
- The same data with 5% of treatment users silently dropped: SRM p = 7.2e-05, and the
  report refuses to decide (`outputs/srm_demo_report.md`).

Honest reading of this one seed: the conversion CI contains the true lift, but the
revenue CI (+4.31% to +7.98%) just misses the true +4%. A 95% interval misses about
1 time in 20. Across 40 seeds of the same generator, the CUPED revenue interval
covered +4% in 37 of 40 runs (92.5%), and the mean estimate was +4.35%.

Reports: `outputs/paywall_v2_report.html` (standalone), `.md`, `.json`; figures in `docs/`.

![Posteriors](docs/posteriors.png)
![Power curve](docs/power_curve.png)
![Segments](docs/segments.png)

## What is tested / not tested

27 pytest tests, about 6 seconds.

Tested:
- Sample size (Cohen's h) equals statsmodels `NormalIndPower` exactly; pooled formula within 1%;
  means within 1 user of statsmodels `TTestIndPower`; power for means equals statsmodels.
- z-test statistic, p-value and Wald CI equal statsmodels `proportions_ztest` / `confint_proportions_2indep`.
- Welch t statistic, p-value and CI equal `scipy.stats.ttest_ind(equal_var=False)`.
- Mann-Whitney U and p-value equal scipy's asymptotic test with heavy ties.
- SRM equals `scipy.stats.chisquare`, including an unequal 90/10 plan.
- Holm and BH adjusted p-values and rejections equal statsmodels `multipletests`.
- Bayesian probability-to-beat (Monte Carlo) equals numerical integration within 0.004.
- CUPED variance reduction approx. rho^2, estimate unbiased within 3 SE.
- Smaller Monte Carlo runs (2,000 to 10,000 sims): type-I error near alpha, power near 80%, CUPED keeps alpha and adds power, peeking inflates false positives.
- End to end: seeded data, SHIP decision on the demo, SRM blocks the decision, report files (HTML has 4 embedded charts), CLI, every API endpoint including 422 validation.

Not tested / limitations:
- No sequential testing or always-valid p-values; the tool warns about peeking but does not correct for it.
- Ratio metrics (e.g. revenue per session) need the delta method, which is not implemented.
- Relative-lift CI for continuous metrics divides by the observed control mean and ignores its variance (fine at large n, slightly narrow at small n).
- Bayesian part covers binary metrics only, with a flat Beta(1,1) prior.
- Only two arms (A/B, not A/B/n).
- Mann-Whitney tests a shift in distribution, not a difference in means; it is shown as a robustness check only.
- Not tested on any real company data; the demo numbers come from a synthetic generator.
- API has no authentication or rate limiting; not load-tested.

## Project layout

```
abtest/        library: power, srm, frequentist, cuped, bayes, multiple, analyze, charts, report, simulate, cli, api, data
tests/         pytest suite (reference comparisons, simulations, pipeline, API)
scripts/       build_demo.py regenerates data, reports, figures and calibration numbers
data/          synthetic CSV (seed 2026)
outputs/       sample reports (.md/.html/.json), calibration.json, report figures
docs/          PNGs used in this README
```
