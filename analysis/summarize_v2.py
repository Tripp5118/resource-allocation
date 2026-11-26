"""Score strategies from the per-iteration convergence CSVs written by run_campaign.

Usage: python analysis/summarize_v2.py results/v2 [--iters 40] [--csv out.csv]

Per run: final and mean oracle HV ratio, iterations to reach 0.90 / 0.95 of the oracle
hypervolume, mean and final NLPD on the oracle grid, and calibration error
|coverage - nominal| at 50% and 90%, all averaged over objectives. Reported as
mean +- sd over seeds.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd


def score_run(path, iters):
    df = pd.read_csv(path)
    df = df[(df["iteration"] >= 1) & (df["iteration"] <= iters)]
    hv = df["metric_hv_ratio"].to_numpy()
    nlpd_cols = [c for c in df.columns if re.fullmatch(r"metric_nlpd_obj\d+", c)]
    cov50 = [c for c in df.columns if re.fullmatch(r"metric_cov50_obj\d+", c)]
    cov90 = [c for c in df.columns if re.fullmatch(r"metric_cov90_obj\d+", c)]
    nlpd = df[nlpd_cols].mean(axis=1).to_numpy()

    def iters_to(level):
        hit = np.flatnonzero(hv >= level)
        return df["iteration"].iloc[hit[0]] if len(hit) else np.nan

    return {
        "hv_final": hv[-1],
        "hv_mean": hv.mean(),
        "it_to_90": iters_to(0.90),
        "it_to_95": iters_to(0.95),
        "nlpd_final": nlpd[-1],
        "nlpd_mean": nlpd.mean(),
        "cal50_err": (df[cov50].iloc[-1] - 0.50).abs().mean(),
        "cal90_err": (df[cov90].iloc[-1] - 0.90).abs().mean(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--csv", help="also write the per-run table here")
    a = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(a.results_dir, "*", "seed_*", "*", "*_convergence.csv"))):
        exp, seed, strat = path.split(os.sep)[-4:-1]
        rows.append({"experiment": exp, "seed": seed, "strategy": strat, **score_run(path, a.iters)})
    if not rows:
        raise SystemExit(f"no convergence CSVs under {a.results_dir}")
    runs = pd.DataFrame(rows)
    if a.csv:
        runs.to_csv(a.csv, index=False)

    metrics = [c for c in runs.columns if c not in ("experiment", "seed", "strategy")]
    pd.set_option("display.width", 200)
    for exp, g in runs.groupby("experiment"):
        agg = g.groupby("strategy")[metrics].agg(["mean", "std"])
        n = g.groupby("strategy").size()
        table = pd.DataFrame({m: [f"{agg.loc[s, (m, 'mean')]:.3f} +- {agg.loc[s, (m, 'std')]:.3f}" for s in agg.index]
                              for m in metrics}, index=agg.index)
        table.insert(0, "n", n)
        order = agg[("hv_mean", "mean")].sort_values(ascending=False).index
        print(f"\n== {exp} (iters 1-{a.iters})")
        print(table.loc[order].to_string())


if __name__ == "__main__":
    main()
