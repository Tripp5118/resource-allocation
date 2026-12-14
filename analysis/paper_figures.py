"""Figures A to E of paper/skeleton.md. A, C and E are drawn from rebuttal/summary_figs/table.csv (written by
summary_figures.py) and figures/v4/storyline_checks.txt, B from the convergence logs of the runs listed in the
final_metrics.csv files, D from figures/testbed/secondary/search_targets.csv and figures/v4/storyline_checks.txt.
Output: paper/figures/fig_{balance,placement,adaptive,predict,constraints}.pdf

    .venv/bin/python analysis/summary_figures.py && .venv/bin/python analysis/paper_figures.py

Each panel plots final hypervolume against NLPD (axis reversed, so a more accurate model is to the right) for the six
fixed balances, joined in order. Strategies that choose the balance during the campaign are markers on that plane."""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "paper/figures"
W = 6.5                                    # text width of the page in inches, so fonts print at their stated size
tab = pd.read_csv(REPO / "rebuttal/summary_figs/table.csv", dtype={"level": str})
FIXED = {"qEHVI": "0%", "Random-12pct-IVR": "12%", "Random-25pct-IVR": "25%", "Random-50pct-IVR": "50%",
         "Random-75pct-IVR": "75%", "IVR-only": "100%"}
BAL = dict(zip(FIXED, plt.cm.viridis(np.linspace(0, 0.92, 6))))        # one colour per fixed balance, dark = exploitation
MARK = {"Rule-Based": ("s", "tab:purple", "Rule-based strategy"), "GP-Hedge": ("^", "tab:orange", "GP-Hedge"),
        "Agentic-RA": ("*", "tab:red", "LLM agent")}
NAME = {"Magnets": "Fe-Co-Ni Problem", "MP-D": "Refractory Alloy Problem", "SYN-PEAKS": "Synthetic Problem"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
title = lambda a, letter, text: a.set_title(rf"$\bf{{({letter})}}$ {text}", loc="left")
main = lambda p: p + ("-MAIN" if p == "Magnets" else "_MAIN")


def panel(a, problem, level="none", markers=(), grey=False, annotate=True):
    """Final hypervolume against NLPD for the six fixed balances, joined in order, with the adaptive strategies as markers."""
    t = tab[(tab.problem == problem) & (tab.level == level)].set_index("strategy")
    f = t.loc[[s for s in FIXED if s in t.index]]
    a.plot(f.NLPD, f.HV, color="0.8" if grey else "0.35", lw=1, zorder=1)
    for s, r in f.iterrows():
        col = "0.8" if grey else BAL[s]
        a.errorbar(r.NLPD, r.HV, xerr=r.NLPD_sem, yerr=r.HV_sem, marker="o", ms=4, color=col, capsize=0, zorder=2)
        if annotate and not grey:
            a.annotate(FIXED[s], (r.NLPD, r.HV), textcoords="offset points", xytext=(4, 4), fontsize=6.5)
    for s in markers:
        if s in t.index:
            mk, col, _ = MARK[s]
            r = t.loc[s]
            a.errorbar(r.NLPD, r.HV, xerr=r.NLPD_sem, yerr=r.HV_sem, marker=mk, color=col, ms=11 if mk == "*" else 6,
                       mec="k", mew=0.5, ls="none", capsize=0, zorder=5)
    if f.NLPD.max() > 5:      # the synthetic problem: exploitation only has NLPD near 21
        a.set_xscale("log")
    if not a.xaxis_inverted():
        a.invert_xaxis()
    a.set_xlabel("NLPD (Nats), Axis Reversed"); a.set_ylabel("Final Hypervolume")


H = lambda **k: plt.Line2D([], [], **k)
mark_handles = [H(marker=m, color=c, mec="k", mew=0.5, ls="none", ms=11 if m == "*" else 7, label=l) for m, c, l in MARK.values()]
W8 = 0.8 * W                               # figures are set at 80% of the text width


def two_over_one(markers=()):
    """Three plots, two on top and one centred below."""
    fig = plt.figure(figsize=(W8, 4.5))
    gs = fig.add_gridspec(2, 4)
    axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[1, 1:3])]
    for a, p_, letter in zip(axes, ["Magnets", "MP-D", "SYN-PEAKS"], "abc"):
        panel(a, main(p_), markers=markers); title(a, letter, NAME[p_].replace(" Problem", ""))
    axes[1].set_ylabel("")
    return fig, axes


fig, axes = two_over_one()
fig.tight_layout(); fig.savefig(FIG / "fig_balance.pdf"); plt.close(fig)

# Adaptive strategies without a constraint: the balance figure with the three strategies as markers
fig, axes = two_over_one(MARK)
fig.legend(handles=mark_handles, loc="lower left", bbox_to_anchor=(0.02, 0.12), frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(FIG / "fig_adaptive.pdf"); plt.close(fig)

# Adaptive strategies under constraints: the two alloy problems under the budget cut and the element stock limit
fig, ax = plt.subplots(2, 2, figsize=(W8, 4.4))
for i, (p_, pname) in enumerate([("Magnets", "Fe-Co-Ni"), ("MP-D", "Refractory Alloy")]):
    for j, (prob, level, cname) in enumerate([(p_ + ("-BUDGET" if p_ == "Magnets" else "_BUDGET"), "none", "Budget Cut"),
                                              (main(p_), "1.0", "Stock Limit")]):
        a = ax[i, j]
        panel(a, main(p_), grey=True)
        panel(a, prob, level, markers=MARK)
        title(a, "abcd"[2 * i + j], f"{pname}, {cname}")
        if j == 1:
            a.set_ylabel("")
        if i == 0:
            a.set_xlabel("")
ax[0, 0].legend(handles=mark_handles + [H(marker="o", color="0.8", ms=5, label="No constraint")], frameon=False, fontsize=6, loc="lower left")
fig.tight_layout(); fig.savefig(FIG / "fig_adaptive_constraints.pdf"); plt.close(fig)

# Placement figure: hypervolume against iteration for placements at a fixed balance
fm = pd.concat([pd.read_csv(REPO / f"results/{r}/final_metrics.csv") for r in ["v4", "v4_controls", "burst22"]])
fm = fm.drop_duplicates(["problem", "strategy", "seed"])
ROWS = [[("Fixed-Mixed", "Exploration-first schedule", "tab:green"), ("Exploit-First", "Exploitation-first schedule", "tab:cyan"),
         ("Random-50pct-IVR", "Random allocation at 50%", "0.3")],
        [("Seq-22", "Initial-exploration schedule", "tab:olive"), ("qEHVI", "Exploitation only", "tab:blue"),
         ("Random-12pct-IVR", "Random allocation at 12%", "0.3")]]
fig, ax = plt.subplots(2, 3, figsize=(W8, 3.6), sharex=True)
for i, strategies in enumerate(ROWS):
    for j, p_ in enumerate(["Magnets", "MP-D", "SYN-PEAKS"]):
        a = ax[i, j]
        for s_, lab, col in strategies:
            t = fm[(fm.problem == main(p_)) & (fm.strategy == s_)]
            # the log is written before each batch is evaluated, so the refit final value is appended as the last point
            curves = np.array([list(pd.read_csv(f.replace("_evaluations", "_convergence")).metric_hv_ratio) + [hv]
                               for f, hv in zip(t.file, t.HV)])
            m, se = curves.mean(0), curves.std(0, ddof=1) / np.sqrt(len(curves))
            x = np.arange(len(m))
            a.plot(x, m, color=col, lw=1.2, label=lab)
            a.fill_between(x, m - se, m + se, color=col, alpha=0.2, lw=0)
        title(a, "abcdef"[3 * i + j], NAME[p_].replace(" Problem", ""))
        if i == 1:
            a.set_xlabel("Iteration")
        if j == 0:
            a.set_ylabel("Hypervolume")
            a.legend(fontsize=5, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "fig_placement.pdf"); plt.close(fig)

# Campaign-state figure: number of predictive features against the number of batches after the decision
st = pd.read_csv(REPO / "figures/testbed/secondary/search_targets.csv").set_index("target")
HOR = [("1step", "Next"), ("br2", "2"), ("br4", "4"), ("br9", "9"), ("brend", "End")]
fig, a = plt.subplots(figsize=(3.9, 2.7))
for out, lab, col in [("HV", "Hypervolume", "tab:blue"), ("NLPD", "NLPD", "tab:red")]:
    for c, lw in [("d10", 2), ("d21", 0.8), ("d20", 0.8)]:
        y = [st.loc[f"{h}_{out}_{c}"].n_pass for h, _ in HOR]       # features above the shuffled level in all three groups of problems
        a.plot(range(5), y, marker="o", ms=4 if c == "d10" else 2.5, color=col, lw=lw, ls="-" if c == "d10" else "--",
               alpha=1 if c == "d10" else 0.6)
a.set_yscale("symlog", linthresh=1); a.set_ylim(-0.3, 1e5)
a.set_yticks([0, 1, 10, 100, 1000, 10000]); a.set_yticklabels(["0", "1", "10", "100", "1,000", "10,000"])
a.set_xticks(range(5)); a.set_xticklabels([h for _, h in HOR])
a.set_xlabel("Batches After the Decision"); a.set_ylabel("Predictive Features")
a.legend(handles=[H(color="tab:blue", lw=2, label="Effect on hypervolume"), H(color="tab:red", lw=2, label="Effect on NLPD"),
                  H(color="0.3", lw=2, label="One experiment to IVR against none"),
                  H(color="0.3", lw=0.8, ls="--", label="The other two comparisons of allocations")], frameon=False, fontsize=6)
fig.tight_layout(); fig.savefig(FIG / "fig_predict.pdf"); plt.close(fig)
print("wrote fig_balance, fig_adaptive, fig_adaptive_constraints, fig_placement, fig_predict")
