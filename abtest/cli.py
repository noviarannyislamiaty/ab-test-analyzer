"""Command-line interface:  python -m abtest.cli <command> ..."""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from .analyze import Config, analyze, to_jsonable
from .data import generate_experiment
from .power import sample_size_means, sample_size_proportions
from .report import build_report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="abtest", description="A/B Test Analyzer")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write seeded synthetic experiment CSV")
    g.add_argument("--out", required=True); g.add_argument("--n", type=int, default=48_000)
    g.add_argument("--seed", type=int, default=2026); g.add_argument("--srm-drop", type=float, default=0.0)

    s = sub.add_parser("sample-size", help="users per arm for a planned test")
    s.add_argument("--baseline", type=float, help="baseline conversion rate (proportions)")
    s.add_argument("--mde", type=float, required=True, help="relative MDE for proportions, absolute for means")
    s.add_argument("--sd", type=float, help="standard deviation (means)")
    s.add_argument("--alpha", type=float, default=0.05); s.add_argument("--power", type=float, default=0.8)

    a = sub.add_parser("analyze", help="analyze a user-level CSV and write a report")
    a.add_argument("--data", required=True); a.add_argument("--out-dir", required=True)
    a.add_argument("--name", default="report"); a.add_argument("--experiment", default="experiment")
    a.add_argument("--client", default="Cobalt Fictional Apps")
    a.add_argument("--correction", choices=["holm", "bh", "none"], default="holm")
    a.add_argument("--alpha", type=float, default=0.05)
    a.add_argument("--metrics", default="revenue,sessions", help="continuous metrics, comma separated")
    a.add_argument("--cuped", default="revenue:pre_revenue", help="metric:covariate pairs, comma separated")
    a.add_argument("--segments", default="platform,user_type")

    args = p.parse_args(argv)
    if args.cmd == "generate":
        df = generate_experiment(args.n, args.seed, srm_drop=args.srm_drop)
        df.to_csv(args.out, index=False)
        print(f"wrote {len(df):,} rows to {args.out}")
    elif args.cmd == "sample-size":
        if args.baseline is not None:
            n = sample_size_proportions(args.baseline, args.mde, alpha=args.alpha, power=args.power)
        elif args.sd is not None:
            n = sample_size_means(args.sd, args.mde, alpha=args.alpha, power=args.power)
        else:
            p.error("give --baseline (proportions) or --sd (means)")
        print(json.dumps({"n_per_arm": n, "total": 2 * n}))
    elif args.cmd == "analyze":
        df = pd.read_csv(args.data)
        cov = dict(x.split(":") for x in args.cuped.split(",") if x)
        cfg = Config(continuous_metrics=[m for m in args.metrics.split(",") if m], covariates=cov,
                     segment_cols=[c for c in args.segments.split(",") if c], alpha=args.alpha,
                     correction=args.correction, experiment_name=args.experiment, client=args.client)
        res = analyze(df, cfg)
        paths = build_report(res, args.out_dir, name=args.name)
        print(json.dumps({"recommendation": res["recommendation"], "files": to_jsonable(paths)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
