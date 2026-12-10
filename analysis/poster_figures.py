"""Poster figures and summary table.

figures/v2/poster_tradeoff.png   final HV vs final NLPD per strategy (mean, 95% CI), with the fixed
                                 exploration shares 0/25/50/75/100% joined by a line where they exist
figures/v2/poster_cumMI.png      cumulative MI of the chosen batches over the campaign
figures/v2/poster_summary.csv    per problem x strategy: n, means and 95% CIs of final HV, mean HV,
                                 final NLPD, 90% coverage, cumulative MI, JES share
figures/v2/poster_agentic_vs.csv Agentic-RA minus each strategy, paired by seed, Wilcoxon p (Holm within problem x metric)
"""
import glob
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "figures/v2"
PROBLEMS = [("SYN-EASY_MAIN", "Synthetic easy"), ("SYN-HARD_MAIN", "Synthetic hard"),
            ("SYN-HARD_BUDGET", "Synthetic hard, budget cut"), ("MP-D_MAIN", "RHEA"),
            ("MP-D_BUDGET", "RHEA, budget cut"), ("MP-D_DUAL", "RHEA, two cuts"),
            ("Magnets-MAIN", "FeCoNi"), ("Magnets-BUDGET", "FeCoNi, budget cut"), ("Magnets-DUAL", "FeCoNi, two cuts")]
MAIN = ["Agentic-RA", "Fixed-Mixed", "Random", "JES-only", "Rule-Based", "GP-Hedge", "qEHVI"]
SWEEP = ["qEHVI", "Random-25pct-JES", "Random", "Random-75pct-JES", "JES-only"]  # 0, 25, ~50, 75, 100 % JES
LABEL = {"qEHVI": "qEHVI only", "JES-only": "JES only", "Random-25pct-JES": "Random 25% JES",
         "Random-75pct-JES": "Random 75% JES", "Random": "Random (50% JES)"}
COLOR = {"Agentic-RA": "#0072B2", "Rule-Based": "#E69F00", "GP-Hedge": "#56B4E9", "Random": "#999999",
         "Fixed-Mixed": "#009E73", "qEHVI": "#D55E00", "JES-only": "#B8A800",
         "Random-25pct-JES": "#BBBBBB", "Random-75pct-JES": "#666666"}
MARKER = {"Agentic-RA": "o", "Rule-Based": "s", "GP-Hedge": "v", "Random": "x", "Fixed-Mixed": "^",
          "qEHVI": "P", "JES-only": "*", "Random-25pct-JES": "<", "Random-75pct-JES": ">"}


def completed(f):
    m = f.replace("_convergence.csv", "_metadata.json")
    if os.path.exists(m):
        return json.load(open(m)).get("status") == "completed"
    return len(pd.read_csv(f)) > 20  # older non-LLM runs: only the CSV was copied here


def load():
    rows, curves = [], []
    for prob, _ in PROBLEMS:
        for s in set(MAIN + SWEEP):
            for f in glob.glob(str(REPO / f"results/v2/{prob}/seed_*/{s}/{s}_convergence.csv")):
                if not completed(f):
                    continue
                c = pd.read_csv(f)
                c = c[c.iteration > 0]
                nl = [x for x in c.columns if re.fullmatch(r"metric_nlpd_obj\d", x)]
                cv = [x for x in c.columns if re.fullmatch(r"metric_cov90_obj\d", x)]
                seed = f.split("/")[-3]
                mi = c.information_gain.fillna(0)
                rows.append(dict(problem=prob, strategy=s, seed=seed, final_HV=c.metric_hv_ratio.iloc[-1],
                                 mean_HV=c.metric_hv_ratio.mean(), final_NLPD=c[nl].mean(axis=1).iloc[-1],
                                 cov90=c[cv].mean(axis=1).iloc[-1], cum_MI=mi.sum(),
                                 JES_share=c.selected_n_exp.sum() / (2 * len(c))))
                curves.append(pd.DataFrame(dict(problem=prob, strategy=s, seed=seed,
                                                iteration=c.iteration.values, cum_MI=mi.cumsum().values)))
    return pd.DataFrame(rows), pd.concat(curves)


def ci(x):
    x = np.asarray(x, float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def holm(ps):
    ps = np.asarray(ps)
    order, adj, run = np.argsort(ps), np.empty_like(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(run, 1.0)
    return adj


def summary(R):
    out = []
    for (p, s), g in R.groupby(["problem", "strategy"]):
        row = dict(problem=p, strategy=s, n=len(g))
        for m in ["final_HV", "mean_HV", "final_NLPD", "cov90", "cum_MI", "JES_share"]:
            row[m], row[m + "_ci95"] = ci(g[m])
        out.append(row)
    S = pd.DataFrame(out)
    S["problem"] = pd.Categorical(S.problem, [p for p, _ in PROBLEMS])
    S.sort_values(["problem", "strategy"]).to_csv(OUT / "poster_summary.csv", index=False, float_format="%.4f")
    paired = []
    for p, _ in PROBLEMS:
        g = R[R.problem == p]
        for m in ["final_HV", "final_NLPD", "cum_MI", "mean_HV"]:
            W = g.pivot(index="seed", columns="strategy", values=m)
            if "Agentic-RA" not in W:
                continue
            res = []
            for s in [x for x in MAIN + ["Random-25pct-JES", "Random-75pct-JES"] if x != "Agentic-RA" and x in W]:
                d = (W["Agentic-RA"] - W[s]).dropna()
                try:
                    pv = wilcoxon(d).pvalue if (d != 0).any() else 1.0
                except ValueError:
                    pv = 1.0
                res.append(dict(problem=p, metric=m, vs=s, n=len(d), diff_mean=d.mean(), p=pv))
            for r, pa in zip(res, holm([r["p"] for r in res])):
                r["p_holm"] = pa
            paired += res
    pd.DataFrame(paired).to_csv(OUT / "poster_agentic_vs.csv", index=False, float_format="%.4g")


def tradeoff(R):
    fig, axes = plt.subplots(3, 3, figsize=(14, 13), constrained_layout=True)
    for ax, (p, title) in zip(axes.flat, PROBLEMS):
        g = R[R.problem == p]
        line = []
        for s in SWEEP:
            h = g[g.strategy == s]
            if len(h):
                line.append((h.final_NLPD.mean(), h.final_HV.mean()))
        if len(line) >= 3:
            ax.plot(*zip(*line), "-", color="#cccccc", lw=2, zorder=1)
        for s in SWEEP + [x for x in MAIN if x not in SWEEP]:
            h = g[g.strategy == s]
            if not len(h):
                continue
            (x, ex), (y, ey) = ci(h.final_NLPD), ci(h.final_HV)
            ms = 13 if s == "Agentic-RA" else 9
            ax.errorbar(x, y, xerr=ex, yerr=ey, fmt=MARKER[s], color=COLOR[s], ms=ms, mew=2, capsize=2,
                        elinewidth=1, label=LABEL.get(s, s), zorder=3 if s == "Agentic-RA" else 2)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("final NLPD on true landscape (lower = better model)")
        ax.set_ylabel("final HV / true-front HV")
        ax.invert_xaxis()
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#eee", lw=0.6)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04), fontsize=11)
    fig.suptitle("Front found vs model left behind (up and right is better). Grey line: fixed exploration share 0 / 25 / 50 / 75 / 100%",
                 fontsize=13)
    fig.savefig(OUT / "poster_tradeoff.png", dpi=170, bbox_inches="tight")


def cum_mi(C):
    fig, axes = plt.subplots(3, 3, figsize=(14, 12), constrained_layout=True)
    for ax, (p, title) in zip(axes.flat, PROBLEMS):
        for s in MAIN:
            h = C[(C.problem == p) & (C.strategy == s)]
            if not len(h):
                continue
            g = h.groupby("iteration").cum_MI
            m, e = g.mean(), 1.96 * g.std() / np.sqrt(g.count())
            ax.plot(m.index, m.values, color=COLOR[s], lw=2.5 if s == "Agentic-RA" else 1.6, label=LABEL.get(s, s),
                    marker=MARKER[s], markevery=5, ms=6)
            ax.fill_between(m.index, m - e, m + e, color=COLOR[s], alpha=0.12, lw=0)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("BO iteration")
        ax.set_ylabel("cumulative MI of chosen batches")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#eee", lw=0.6)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.03), fontsize=11)
    fig.savefig(OUT / "poster_cumMI.png", dpi=170, bbox_inches="tight")


def main():
    R, C = load()
    summary(R)
    tradeoff(R)
    cum_mi(C)
    print(R.groupby(["problem", "strategy"]).size().unstack().fillna(0).astype(int).to_string())
    print("wrote poster_tradeoff.png, poster_cumMI.png, poster_summary.csv, poster_agentic_vs.csv")


if __name__ == "__main__":
    main()
