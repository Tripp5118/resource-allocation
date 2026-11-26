"""Figures for the revised (v2) campaign: results/v2/<problem>/seed_*/<strategy>/<strategy>_convergence.csv.

Usage: python analysis/v2_figures.py [--results-dir results/v2] [--out-dir figures/v2] [TARGET ...]
Targets: hv, nlpd, coverage, allocation, speed (default: all).

Reuses the style and band-plotting helpers from paper_figures.py. All quantities are already
oracle-normalized by the runner (metric_hv_ratio, metric_nlpd_obj*, metric_cov90_obj*).
Bands are 95% t-intervals over seeds.
"""
import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_figures as pf
from paper_figures import (_add_event_markers, _draw_band, _format_axis, _save, _shared_legend,
                           _style, _t_interval, dominance_rate, mean_ci, paired_wilcoxon,
                           significance_stars)

REPO = Path(__file__).resolve().parents[1]

# (problem, panel title, event iterations, event labels); grid rows are problem families.
PROBLEMS = [
    ("SYN-EASY_MAIN",   "Synthetic easy",         [],       []),
    ("SYN-HARD_MAIN",   "Synthetic hard",         [],       []),
    ("SYN-HARD_BUDGET", "Synthetic hard, budget", [15],     ["Budget cut"]),
    ("MP-D_MAIN",       "MP-D",                   [],       []),
    ("MP-D_BUDGET",     "MP-D, budget",           [15],     ["Budget cut"]),
    ("MP-D_DUAL",       "MP-D, dual",             [11, 16], ["Time cut", "Budget cut"]),
    ("Magnets-MAIN",    "FeCoNi",                 [],       []),
    ("Magnets-BUDGET",  "FeCoNi, budget",         [15],     ["Budget cut"]),
    ("Magnets-DUAL",    "FeCoNi, dual",           [11, 16], ["Time cut", "Budget cut"]),
]
EVENT_PROBLEMS = [p for p in PROBLEMS if p[2]]

STRATEGIES = ["Agent", "Rule-Swap", "Rule-Based", "GP-Hedge", "Random", "Fixed-Mixed", "qEHVI", "JES-only"]
ADAPTIVE = ["Agent", "Rule-Swap", "Rule-Based", "GP-Hedge", "Random", "Fixed-Mixed"]

pf.LABELS.update({s: s for s in STRATEGIES})
pf.COLORS.update({
    "Agent": "#0072B2", "Rule-Swap": "#CC79A7", "Rule-Based": "#E69F00", "GP-Hedge": "#56B4E9",
    "Random": "#999999", "Fixed-Mixed": "#009E73",
    "qEHVI": "#D55E00", "JES-only": "#F0E442",
})
pf.LINESTYLES.update({s: "-" if s in ("Agent", "Rule-Swap") else "--" for s in STRATEGIES})
pf.LINESTYLES.update({"qEHVI": ":", "JES-only": ":", "Random": "-."})
pf.MARKERS.update({"Agent": "o", "Rule-Swap": "D", "Rule-Based": "s", "GP-Hedge": "v", "Random": "x",
                   "Fixed-Mixed": "^", "qEHVI": "P", "JES-only": "*"})


def load(results_dir):
    """{problem: {strategy: [per-seed DataFrame with derived columns]}}; missing strategies are empty lists."""
    out = {}
    for name, *_ in PROBLEMS:
        out[name] = {s: [] for s in STRATEGIES}
        for csv in sorted(Path(results_dir, name).glob("seed_*/*/*_convergence.csv")):
            strat = csv.parent.name
            if strat not in out[name]:
                continue
            df = pd.read_csv(csv)
            nlpd = [c for c in df.columns if re.fullmatch(r"metric_nlpd_obj\d+", c)]
            cov = [c for c in df.columns if re.fullmatch(r"metric_cov90_obj\d+", c)]
            df["nlpd"] = df[nlpd].mean(axis=1)
            df["cov90"] = df[cov].mean(axis=1)
            q = df["selected_n_opt"] + df["selected_n_exp"]
            df["exploit_frac"] = df["selected_n_opt"] / q.where(q > 0)
            df.attrs["seed"] = csv.parent.parent.name
            out[name][strat].append(df)
    return out


def _grid(n):
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(pf.FIG_W_DOUBLE, 2.4 * rows + 0.5),
                             constrained_layout=True, squeeze=False)
    return fig, axes.ravel()


def _curve_figure(data, column, ylabel, problems, strategies, out_path, ylim=None):
    fig, axes = _grid(len(problems))
    for ax, (name, title, ev_iters, ev_labels) in zip(axes, problems):
        max_iter = 0
        for strat in strategies:
            iters, means, lo, hi = mean_ci(data[name][strat], column)
            if len(iters):
                keep = iters >= 1
                max_iter = max(max_iter, int(iters.max()))
                _draw_band(ax, strat, iters[keep], means[keep], lo[keep], hi[keep], 0.12, sparse_markers=True)
        _format_axis(ax, max_iter or 40)
        if ylim:
            ax.set_ylim(*ylim)
        n = max((len(v) for v in data[name].values()), default=0)
        ax.set_title(f"{title} (n={n})")
        ax.set_xlabel("BO iteration")
        ax.set_ylabel(ylabel)
        if ev_iters:
            _add_event_markers(ax, ev_iters, ev_labels)
    for ax in axes[len(problems):]:
        ax.axis("off")
    legend_ax = max(axes[:len(problems)], key=lambda ax: len(ax.get_legend_handles_labels()[0]))
    if legend_ax.get_legend_handles_labels()[0]:
        _shared_legend(fig, legend_ax)
    _save(fig, out_path, tight=False)


@_style(scale=0.85)
def make_hv(data, out_dir):
    _curve_figure(data, "metric_hv_ratio", "HV / oracle HV", PROBLEMS, STRATEGIES,
                  out_dir / "v2_hypervolume.png", ylim=(0, 1.02))


@_style(scale=0.85)
def make_nlpd(data, out_dir):
    _curve_figure(data, "nlpd", "NLPD on oracle grid", PROBLEMS, STRATEGIES, out_dir / "v2_nlpd.png")


@_style(scale=0.85)
def make_coverage(data, out_dir):
    _curve_figure(data, "cov90", "90% interval coverage", PROBLEMS, STRATEGIES,
                  out_dir / "v2_coverage90.png", ylim=(0.5, 1.0))


@_style(scale=0.85)
def make_allocation(data, out_dir):
    _curve_figure(data, "exploit_frac", "Fraction of batch to qEHVI", EVENT_PROBLEMS, ADAPTIVE,
                  out_dir / "v2_allocation.png", ylim=(-0.05, 1.05))


def speed_table(data, horizon=40):
    """Per problem x strategy: mean +- CI of mean HV ratio over the horizon, final HV ratio, iterations to 90%."""
    rows = []
    for name, *_ in PROBLEMS:
        for strat in STRATEGIES:
            dfs = [df[(df["iteration"] >= 1) & (df["iteration"] <= horizon)] for df in data[name][strat]]
            if not dfs:
                continue
            hv_mean = [df["metric_hv_ratio"].mean() for df in dfs]
            hv_final = [df["metric_hv_ratio"].iloc[-1] for df in dfs]
            to90 = [df["iteration"][df["metric_hv_ratio"] >= 0.9].min() for df in dfs]
            reached = np.isfinite(to90)
            rows.append({"problem": name, "strategy": strat, "n": len(dfs),
                         "hv_mean": _t_interval(hv_mean), "hv_final": _t_interval(hv_final),
                         "frac_reach90": reached.mean(),
                         "it_to_90": _t_interval(np.array(to90)[reached]) if reached.any() else (np.nan,) * 3})
    return rows


@_style(scale=0.85)
def make_speed(data, out_dir):
    rows = speed_table(data)
    fig, axes = _grid(len(PROBLEMS))
    for ax, (name, title, *_) in zip(axes, PROBLEMS):
        sub = [r for r in rows if r["problem"] == name]
        for i, r in enumerate(sub):
            m, lo, hi = r["hv_mean"]
            ax.barh(i, m, xerr=[[m - lo], [hi - m]], color=pf.COLORS[r["strategy"]], edgecolor="k",
                    linewidth=0.3, error_kw={"lw": 0.8})
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels([pf.LABELS[r["strategy"]] for r in sub])
        ax.invert_yaxis()
        ax.set_xlim(0.5, 1.0)
        ax.set_xlabel("Mean HV / oracle HV over 40 iterations")
        ax.set_title(title)
        ax.grid(False)
    for ax in axes[len(PROBLEMS):]:
        ax.axis("off")
    _save(fig, out_dir / "v2_speed.png", tight=False)
    with open(out_dir / "v2_speed.txt", "w") as f:
        f.write(f"{'problem':16s} {'strategy':20s} {'n':>3s} {'meanHV':>14s} {'finalHV':>14s} {'reach90':>7s} {'it_to_90':>12s}\n")
        for r in rows:
            f.write(f"{r['problem']:16s} {r['strategy']:20s} {r['n']:3d} "
                    f"{r['hv_mean'][0]:.3f} [{r['hv_mean'][1]:.3f},{r['hv_mean'][2]:.3f}] "
                    f"{r['hv_final'][0]:.3f} [{r['hv_final'][1]:.3f},{r['hv_final'][2]:.3f}] "
                    f"{r['frac_reach90']:7.2f} {r['it_to_90'][0]:6.1f} [{r['it_to_90'][1]:.1f},{r['it_to_90'][2]:.1f}]\n")
    print(f"wrote {out_dir / 'v2_speed.txt'}")


def _per_seed(dfs, column, horizon=40):
    """{seed: statistic} for final value and mean over the horizon."""
    final, mean = {}, {}
    for df in dfs:
        d = df[(df["iteration"] >= 1) & (df["iteration"] <= horizon)]
        final[df.attrs["seed"]] = d[column].iloc[-1]
        mean[df.attrs["seed"]] = d[column].mean()
    return final, mean


def _holm(pvals):
    """Holm step-down adjusted p-values, same order as input."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def make_stats(data, out_dir, reference="Fixed-Mixed"):
    """Paired Wilcoxon (by seed) of every strategy against the reference, on final and mean HV ratio,
    Holm-corrected within each problem x metric. Also the fraction of seeds where the strategy beats it."""
    lines = [f"Paired Wilcoxon signed-rank by seed, two-sided, vs {reference}; p adjusted by Holm within each "
             f"problem and metric. win = fraction of seeds where strategy > {reference}.",
             f"{'problem':16s} {'strategy':12s} {'n':>3s} | {'finalHV':>8s} {'diff':>7s} {'win':>5s} {'p_adj':>8s}     | "
             f"{'meanHV':>8s} {'diff':>7s} {'win':>5s} {'p_adj':>8s}"]
    for name, *_ in PROBLEMS:
        ref_final, ref_mean = _per_seed(data[name][reference], "metric_hv_ratio")
        if not ref_final:
            continue
        rows = []
        for strat in STRATEGIES:
            if strat == reference or not data[name][strat]:
                continue
            s_final, s_mean = _per_seed(data[name][strat], "metric_hv_ratio")
            seeds = sorted(set(ref_final) & set(s_final))
            a_f = np.array([s_final[k] for k in seeds]); b_f = np.array([ref_final[k] for k in seeds])
            a_m = np.array([s_mean[k] for k in seeds]); b_m = np.array([ref_mean[k] for k in seeds])
            rows.append((strat, len(seeds), a_f.mean(), (a_f - b_f).mean(), dominance_rate(a_f, b_f), paired_wilcoxon(a_f, b_f),
                         a_m.mean(), (a_m - b_m).mean(), dominance_rate(a_m, b_m), paired_wilcoxon(a_m, b_m)))
        if not rows:
            continue
        p_f = _holm(np.array([r[5] for r in rows])); p_m = _holm(np.array([r[9] for r in rows]))
        lines.append("")
        for r, pf_, pm_ in zip(rows, p_f, p_m):
            lines.append(f"{name:16s} {r[0]:12s} {r[1]:3d} | {r[2]:8.3f} {r[3]:+7.3f} {r[4]:5.2f} {pf_:8.4f} {significance_stars(pf_):3s} | "
                         f"{r[6]:8.3f} {r[7]:+7.3f} {r[8]:5.2f} {pm_:8.4f} {significance_stars(pm_):3s}")
    path = out_dir / f"v2_stats_vs_{reference.replace(' ', '_')}.txt"
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path}")


TARGETS = {"hv": make_hv, "nlpd": make_nlpd, "coverage": make_coverage,
           "allocation": make_allocation, "speed": make_speed, "stats": make_stats,
           "stats_qehvi": lambda d, o: make_stats(d, o, reference="qEHVI")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="*", choices=list(TARGETS), metavar="TARGET")
    ap.add_argument("--results-dir", type=Path, default=REPO / "results" / "v2")
    ap.add_argument("--out-dir", type=Path, default=REPO / "figures" / "v2")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    data = load(a.results_dir)
    for t in a.targets or TARGETS:
        TARGETS[t](data, a.out_dir)


if __name__ == "__main__":
    main()
