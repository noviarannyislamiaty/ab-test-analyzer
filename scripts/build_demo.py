"""Regenerate every demo artefact: data/, outputs/, docs/ PNGs and calibration numbers.

    python3 scripts/build_demo.py            # full (about a minute)
    python3 scripts/build_demo.py --quick    # fewer simulations
"""
import argparse
import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from abtest import charts  # noqa: E402
from abtest.analyze import Config, analyze, to_jsonable  # noqa: E402
from abtest.data import generate_experiment  # noqa: E402
from abtest.report import build_report  # noqa: E402
from abtest.simulate import calibration_suite  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    data, out, docs = (os.path.join(ROOT, d) for d in ("data", "outputs", "docs"))
    for d in (data, out, docs):
        os.makedirs(d, exist_ok=True)

    df = generate_experiment(48_000, seed=2026)
    df.to_csv(os.path.join(data, "cobalt_paywall_v2.csv"), index=False)
    cfg = Config(experiment_name="paywall_v2 (new subscription paywall)", client="Cobalt Fictional Apps")
    res = analyze(df, cfg)
    paths = build_report(res, out, name="paywall_v2_report")

    df_srm = generate_experiment(48_000, seed=2026, srm_drop=0.05)
    res_srm = analyze(df_srm, Config(experiment_name="paywall_v2 with logging bug (SRM demo)", client="Cobalt Fictional Apps"))
    build_report(res_srm, out, name="srm_demo_report")

    t0 = time.time()
    cal = calibration_suite(sims_prop=4_000 if args.quick else 50_000, sims_means=1_000 if args.quick else 10_000)
    cal["runtime_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "calibration.json"), "w") as f:
        json.dump(to_jsonable(cal), f, indent=2)
    charts.calibration_chart(cal, os.path.join(docs, "calibration.png"))

    for key, fname in [("lift", "lift_ci.png"), ("posterior", "posteriors.png"), ("power", "power_curve.png"),
                       ("segments", "segments.png")]:
        shutil.copy(paths["figures"][key], os.path.join(docs, fname))
    print(json.dumps({"recommendation": res["recommendation"], "srm_demo": res_srm["recommendation"]["decision"],
                      "calibration": to_jsonable(cal)}, indent=1))


if __name__ == "__main__":
    main()
