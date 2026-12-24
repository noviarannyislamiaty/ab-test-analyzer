"""Static matplotlib charts for the decision report (PNG)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from .power import power_proportions  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({"axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})


def _finish(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return path


def lift_forest(result: dict, path: str):
    """Relative lift with 95% CI for every metric's primary test."""
    rows = result["metrics"]
    fig, ax = plt.subplots(figsize=(7.5, 0.9 + 0.75 * len(rows)))
    for i, e in enumerate(rows[::-1]):
        pt = e["primary_test"]
        color = BLUE if e["significant"] else INK2
        ax.plot([pt["rel_ci_low"] * 100, pt["rel_ci_high"] * 100], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.plot(pt["rel_lift"] * 100, i, "o", ms=8, color=color, mec="white", mew=2)
        ax.text(pt["rel_ci_high"] * 100, i + 0.22, f" {pt['rel_lift']:+.1%}  (adj. p={e['p_adjusted']:.2g})",
                color=INK, fontsize=9, va="bottom")
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{e['metric']}\n[{e['primary_test']['test']}]" for e in rows[::-1]], fontsize=9)
    ax.set_xlabel("Relative lift vs control (%), 95% CI")
    ax.set_title("Treatment effect by metric")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    return _finish(fig, path)


def posteriors(bayes: dict, path: str):
    (ac, bc), (at, bt) = bayes["posterior_control"], bayes["posterior_treatment"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    lo = min(stats.beta.ppf(1e-4, ac, bc), stats.beta.ppf(1e-4, at, bt))
    hi = max(stats.beta.ppf(1 - 1e-4, ac, bc), stats.beta.ppf(1 - 1e-4, at, bt))
    x = np.linspace(lo, hi, 600)
    for (a, b, name, col) in [(ac, bc, "control", BLUE), (at, bt, "treatment", ORANGE)]:
        y = stats.beta.pdf(x, a, b)
        ax1.plot(x * 100, y, color=col, lw=2, label=name)
        ax1.fill_between(x * 100, y, color=col, alpha=0.15, lw=0)
    ax1.set_xlabel("Conversion rate (%)"); ax1.set_yticks([]); ax1.set_title("Posterior conversion rate")
    ax1.legend(frameon=False)
    rng = np.random.default_rng(0)
    lift = rng.beta(at, bt, 100_000) / rng.beta(ac, bc, 100_000) - 1
    ax2.hist(lift * 100, bins=80, color=ORANGE, alpha=0.85, edgecolor="white", linewidth=0.3)
    ax2.axvline(0, color=INK2, lw=1)
    ax2.set_xlabel("Relative lift (%)"); ax2.set_yticks([])
    ax2.set_title(f"Posterior lift  P(treatment > control) = {bayes['prob_t_beats_c']:.3f}")
    return _finish(fig, path)


def power_curve(p_control: float, path: str, mdes=(0.05, 0.10, 0.15), alpha: float = 0.05, n_max: int = 60_000,
                n_actual: int | None = None):
    n = np.linspace(500, n_max, 300).astype(int)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for mde, col in zip(mdes, [BLUE, ORANGE, AQUA]):
        pw = [power_proportions(p_control, p_control * (1 + mde), k, alpha=alpha) for k in n]
        ax.plot(n / 1000, np.array(pw) * 100, color=col, lw=2, label=f"MDE {mde:+.0%} relative")
    ax.axhline(80, color=INK2, lw=1, ls="--"); ax.text(n_max * 0.75 / 1000, 82, "80% target", ha="center", color=INK2, fontsize=9)
    if n_actual:
        ax.axvline(n_actual / 1000, color=INK, lw=1, ls=":")
        ax.text(n_actual / 1000, 5, f" this test: {n_actual:,}/arm", color=INK, fontsize=9)
    ax.set_xlabel("Users per arm (thousands)"); ax.set_ylabel("Power (%)"); ax.set_ylim(0, 102)
    ax.set_title(f"Power curve, two-proportion z-test (baseline {p_control:.1%}, alpha {alpha})")
    ax.grid(color=GRID, lw=0.8); ax.legend(frameon=False, loc="lower right")
    return _finish(fig, path)


def segments_chart(segments: list, path: str):
    fig, ax = plt.subplots(figsize=(7.5, 0.9 + 0.6 * len(segments)))
    for i, s in enumerate(segments[::-1]):
        col = BLUE if s.get("significant_bh") else INK2
        ax.plot([s["rel_ci_low"] * 100, s["rel_ci_high"] * 100], [i, i], color=col, lw=2, solid_capstyle="round")
        ax.plot(s["rel_lift"] * 100, i, "o", ms=8, color=col, mec="white", mew=2)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(range(len(segments)))
    ax.set_yticklabels([f"{s['segment']}={s['level']} (n={s['n_control'] + s['n_treatment']:,})" for s in segments[::-1]],
                       fontsize=9)
    ax.set_xlabel("Relative conversion lift (%), 95% CI  (blue = significant after BH)")
    ax.set_title("Segment breakdown (exploratory)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    return _finish(fig, path)


def calibration_chart(cal: dict, path: str):
    labels = ["z-test", "Welch t", "Welch t\n(skewed)", "Mann-Whitney\n(skewed)", "CUPED"]
    null = [cal["ztest_null"]["rejection_rate"], cal["welch_null"]["rejection_rate"],
            cal["welch_null_skewed"]["rejection_rate"], cal["mw_null_skewed"]["rejection_rate"],
            cal["cuped_null"]["cuped_rejection_rate"]]
    alt_l = ["z-test", "Welch t", "Welch t\nraw", "Welch t\n+CUPED"]
    alt = [cal["ztest_alt"]["rejection_rate"], cal["welch_alt"]["rejection_rate"],
           cal["cuped_alt"]["raw_rejection_rate"], cal["cuped_alt"]["cuped_rejection_rate"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [5, 4]})
    a1.bar(range(len(null)), np.array(null) * 100, color=BLUE, width=0.6)
    a1.axhline(5, color=INK, ls="--", lw=1); a1.text(-0.4, 7.4, "dashed line = alpha (5%)", ha="left", fontsize=9, color=INK)
    for i, v in enumerate(null):
        a1.text(i, v * 100 + 0.15, f"{v:.1%}", ha="center", fontsize=9, color=INK)
    a1.set_xticks(range(len(null))); a1.set_xticklabels(labels, fontsize=9); a1.set_ylim(0, 8)
    a1.set_ylabel("Rejection rate (%)"); a1.set_title("Type-I error under H0 (no effect)")
    a2.bar(range(len(alt)), np.array(alt) * 100, color=ORANGE, width=0.6)
    a2.axhline(80, color=INK, ls="--", lw=1); a2.text(-0.4, 106, "dashed line = target power (80%)", ha="left", fontsize=9, color=INK)
    for i, v in enumerate(alt):
        a2.text(i, v * 100 + 1, f"{v:.1%}", ha="center", fontsize=9, color=INK)
    a2.set_xticks(range(len(alt))); a2.set_xticklabels(alt_l, fontsize=9); a2.set_ylim(0, 112)
    a2.set_title("Power under H1 (designed MDE)")
    for a in (a1, a2):
        a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True)
    fig.suptitle("Monte Carlo calibration (simulated data)", fontsize=10, color=INK2)
    return _finish(fig, path)
