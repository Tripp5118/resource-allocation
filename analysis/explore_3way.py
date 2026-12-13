"""qEHVI vs Random vs JES-only per iteration: NLPD, 90% coverage, cumulative MI, and the
difference from qEHVI with a 95% CI, so one can see where in the campaign the gap opens."""

import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PROBLEMS = ["SYN-EASY_MAIN", "SYN-HARD_MAIN", "SYN-HARD_BUDGET", "MP-D_MAIN", "MP-D_BUDGET", "MP-D_DUAL",
            "Magnets-MAIN", "Magnets-BUDGET", "Magnets-DUAL"]
STRATS = ["qEHVI", "Random", "JES-only"]
COLORS = {"qEHVI": "#D55E00", "Random": "#999999", "JES-only": "#B8A800"}  # JES darkened for white paper
STYLES = {"qEHVI": ":", "Random": "-.", "JES-only": "--"}
METRICS = [("nlpd", "NLPD on oracle grid"), ("cov90", "90% interval coverage"), ("cumMI", "Cumulative MI")]


def load():
    out = {}
    for p in PROBLEMS:
        for s in STRATS:
            frames = []
            for f in glob.glob(str(REPO / "results/v2" / p / "seed_*" / s / f"{s}_convergence.csv")):
                d = pd.read_csv(f)
                d = d[d.iteration > 0].copy()
                d["nlpd"] = d[["metric_nlpd_obj0", "metric_nlpd_obj1"]].mean(axis=1)
                d["cov90"] = d[["metric_cov90_obj0", "metric_cov90_obj1"]].mean(axis=1)
                d["cumMI"] = d["information_gain"].fillna(0).cumsum()
                d["seed"] = f.split("/")[-3]
                frames.append(d[["iteration", "seed", "nlpd", "cov90", "cumMI"]])
            out[(p, s)] = pd.concat(frames)
    return out


def mean_ci(df, col):
    g = df.groupby("iteration")[col]
    m, se, n = g.mean(), g.std(), g.count()
    h = 1.96 * se / np.sqrt(n)
    return m.index.values, m.values, (m - h).values, (m + h).values


def paired_diff_ci(a, b, col):
    """b - a per seed and iteration; mean and 95% CI over seeds."""
    m = a.merge(b, on=["iteration", "seed"], suffixes=("_a", "_b"))
    m["d"] = m[col + "_b"] - m[col + "_a"]
    return mean_ci(m, "d")


def main():
    data = load()
    fig, axes = plt.subplots(6, len(PROBLEMS), figsize=(3.1 * len(PROBLEMS), 15), constrained_layout=True)
    for j, p in enumerate(PROBLEMS):
        for i, (col, label) in enumerate(METRICS):
            ax = axes[2 * i, j]
            for s in STRATS:
                x, m, lo, hi = mean_ci(data[(p, s)], col)
                ax.plot(x, m, STYLES[s], color=COLORS[s], lw=2, label=s)
                ax.fill_between(x, lo, hi, color=COLORS[s], alpha=0.15, lw=0)
            if col == "cov90":
                ax.axhline(0.9, color="#444", lw=0.8, ls="-", alpha=0.5)
            if i == 0:
                ax.set_title(p.replace("_", " "), fontsize=11)
            if j == 0:
                ax.set_ylabel(label)
            ax = axes[2 * i + 1, j]
            for s in ("Random", "JES-only"):
                x, m, lo, hi = paired_diff_ci(data[(p, "qEHVI")], data[(p, s)], col)
                ax.plot(x, m, STYLES[s], color=COLORS[s], lw=2, label=f"{s} - qEHVI")
                ax.fill_between(x, lo, hi, color=COLORS[s], alpha=0.15, lw=0)
            ax.axhline(0, color="#444", lw=0.8, alpha=0.5)
            if j == 0:
                ax.set_ylabel(f"Δ {col} vs qEHVI\n(same seed)")
            if i == len(METRICS) - 1:
                ax.set_xlabel("BO iteration")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#ddd", lw=0.5)
    axes[0, 0].legend(frameon=False, fontsize=9)
    axes[1, 0].legend(frameon=False, fontsize=9)
    out = REPO / "figures/v2/explore_3way.png"
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main()
