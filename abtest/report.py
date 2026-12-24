"""Plain-English Markdown + standalone HTML decision report."""
from __future__ import annotations

import base64
import html
import json
import os
import re

from . import charts
from .analyze import to_jsonable


def _pct(x):
    return f"{x:+.2%}"


def build_report(result: dict, out_dir: str, power_baseline: float | None = None, name: str = "report") -> dict:
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
    fig = lambda f: os.path.join(out_dir, "figures", f)  # noqa: E731
    paths = {"lift": charts.lift_forest(result, fig(f"{name}_lift.png"))}
    conv = next(e for e in result["metrics"] if e["type"] == "binary")
    paths["posterior"] = charts.posteriors(conv["bayes"], fig(f"{name}_posterior.png"))
    base = power_baseline or conv["primary_test"]["control_mean"]
    paths["power"] = charts.power_curve(base, fig(f"{name}_power.png"),
                                        n_actual=min(result["n_control"], result["n_treatment"]))
    if result["segments"]:
        paths["segments"] = charts.segments_chart(result["segments"], fig(f"{name}_segments.png"))

    rec, srm, b = result["recommendation"], result["srm"], conv["bayes"]
    L = [f"# A/B test decision report: {result['experiment']}",
         f"_Client: {result['client']} (fictional). All data synthetic._", "",
         f"## Recommendation: **{rec['decision']}**", "", rec["reason"], "",
         "## 1. Data quality: sample ratio mismatch (SRM)", "",
         f"Users: control {result['n_control']:,}, treatment {result['n_treatment']:,}. "
         f"Chi-square = {srm['chi2']:.2f}, p = {srm['p_value']:.3g} (alarm threshold {srm['threshold']}). "
         + ("**SRM detected: do not trust the results below.**" if srm["mismatch"] else "No SRM detected; the split matches the plan."),
         "", "## 2. Metrics (frequentist)", "",
         f"Multiple-testing correction across {len(result['metrics'])} metrics: **{result['correction']}**, alpha = {result['alpha']}.", "",
         "| Metric | Test | Control | Treatment | Rel. lift | 95% CI (rel.) | p | adj. p | Significant |",
         "|---|---|---|---|---|---|---|---|---|"]
    for e in result["metrics"]:
        pt = e["primary_test"]
        L.append(f"| {e['metric']} | {pt['test']} | {pt['control_mean']:.4f} | {pt['treatment_mean']:.4f} | {_pct(pt['rel_lift'])} | "
                 f"{_pct(pt['rel_ci_low'])} to {_pct(pt['rel_ci_high'])} | {pt['p_value']:.3g} | {e['p_adjusted']:.3g} | "
                 f"{'yes' if e['significant'] else 'no'} |")
    L += ["", f"![Lift by metric](figures/{os.path.basename(paths['lift'])})", ""]
    extra = []
    for e in result["metrics"]:
        if "cuped" in e:
            c = e["cuped"]
            extra.append(f"- **{e['metric']}**: CUPED (theta = {c['theta']:.3f}) cut the variance of the estimate by "
                         f"**{c['variance_reduction']:.1%}**; standard error {c['raw_se']:.4f} -> {c['se']:.4f}. "
                         f"Raw Welch p = {e['welch']['p_value']:.3g}, CUPED p = {c['p_value']:.3g}.")
        if "mann_whitney" in e:
            mw = e["mann_whitney"]
            extra.append(f"- **{e['metric']}** robustness check, Mann-Whitney U: p = {mw['p_value']:.3g}, "
                         f"rank-biserial r = {mw['rank_biserial']:+.3f}.")
    if extra:
        L += ["Supporting checks:", ""] + extra + [""]
    L += ["## 3. Bayesian view of conversion (Beta(1,1) prior)", "",
          f"- Probability treatment beats control: **{b['prob_t_beats_c']:.2%}**",
          f"- Expected loss if we ship treatment: {b['expected_loss_t']:.2e} (absolute conversion)",
          f"- Expected loss if we keep control: {b['expected_loss_c']:.2e}",
          f"- Relative lift: mean {_pct(b['lift_mean'])}, 95% credible interval {_pct(b['lift_cri_low'])} to {_pct(b['lift_cri_high'])}",
          f"- Bayesian decision rule (P >= 95% and loss <= threshold): **{b['decision']}**", "",
          f"![Posterior distributions](figures/{os.path.basename(paths['posterior'])})", ""]
    if result["segments"]:
        L += ["## 4. Segment breakdown (exploratory, BH-corrected)", "",
              "| Segment | Level | Control CVR | Treatment CVR | Rel. lift | 95% CI | q-value |", "|---|---|---|---|---|---|---|"]
        for s in result["segments"]:
            L.append(f"| {s['segment']} | {s['level']} | {s['control_mean']:.4f} | {s['treatment_mean']:.4f} | {_pct(s['rel_lift'])} | "
                     f"{_pct(s['rel_ci_low'])} to {_pct(s['rel_ci_high'])} | {s['q_value']:.3g} |")
        L += ["", "Segment results are for generating hypotheses, not for shipping decisions: the test was not powered per segment.", "",
              f"![Segments](figures/{os.path.basename(paths['segments'])})", ""]
    L += ["## 5. Power context", "", f"Baseline conversion {base:.2%}. The dotted line marks this test's size per arm.", "",
          f"![Power curve](figures/{os.path.basename(paths['power'])})", "",
          "## How to read this", "",
          "- *p-value*: how surprising the data would be if the change did nothing. Below alpha after correction = significant.",
          "- *Confidence interval*: plausible range for the true lift. If it excludes 0 the result is significant.",
          "- *Probability to beat*: Bayesian chance that treatment is truly better, given the data and a flat prior.",
          "- *Expected loss*: average conversion you would give up by shipping, in the scenarios where it is actually worse.", ""]
    md = "\n".join(L)
    md_path = os.path.join(out_dir, f"{name}.md")
    with open(md_path, "w") as f:
        f.write(md)
    html_path = os.path.join(out_dir, f"{name}.html")
    with open(html_path, "w") as f:
        f.write(_md_to_html(md, out_dir, result["experiment"]))
    json_path = os.path.join(out_dir, f"{name}.json")
    with open(json_path, "w") as f:
        json.dump(to_jsonable(result), f, indent=2)
    return {"markdown": md_path, "html": html_path, "json": json_path, "figures": paths}


def _inline(text: str) -> str:
    t = html.escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![\w*])\*(.+?)\*(?!\*)", r"<em>\1</em>", t)
    t = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"<em>\1</em>", t)
    return t


def _md_to_html(md: str, base_dir: str, title: str) -> str:
    """Tiny converter for the subset of Markdown the report uses; images embedded as base64."""
    out, in_table, in_list = [], False, False
    for line in md.splitlines():
        if in_table and not line.startswith("|"):
            out.append("</table>"); in_table = False
        if in_list and not line.startswith("- "):
            out.append("</ul>"); in_list = False
        m = re.match(r"!\[(.*?)\]\((.*?)\)", line)
        if m:
            with open(os.path.join(base_dir, m.group(2)), "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            out.append(f'<img alt="{html.escape(m.group(1))}" src="data:image/png;base64,{b64}">')
        elif line.startswith("#"):
            lvl = len(line) - len(line.lstrip("#"))
            out.append(f"<h{lvl}>{_inline(line[lvl:].strip())}</h{lvl}>")
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-"):
                continue
            tag = "th" if not in_table else "td"
            if not in_table:
                out.append("<table>"); in_table = True
            out.append("<tr>" + "".join(f"<{tag}>{_inline(c)}</{tag}>" for c in cells) + "</tr>")
        elif line.startswith("- "):
            if not in_list:
                out.append("<ul>"); in_list = True
            out.append(f"<li>{_inline(line[2:])}</li>")
        elif line.strip():
            out.append(f"<p>{_inline(line)}</p>")
    if in_table:
        out.append("</table>")
    if in_list:
        out.append("</ul>")
    css = ("body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#191919}"
           "table{border-collapse:collapse;margin:1rem 0;font-size:.9rem}td,th{border-bottom:1px solid #e7e7e7;padding:.35rem .6rem;text-align:left}"
           "th{color:#666}img{max-width:100%;margin:.5rem 0}h2{margin-top:2rem}")
    return (f"<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>{html.escape(title)}</title>"
            f"<style>{css}</style></head><body>\n" + "\n".join(out) + "\n</body></html>\n")
