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
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "paper/figures"
tab = pd.read_csv(REPO / "rebuttal/summary_figs/table.csv", dtype={"level": str})
FIXED = {"qEHVI": "0%", "Random-12pct-IVR": "12%", "Random-25pct-IVR": "25%", "Random-50pct-IVR": "50%",
         "Random-75pct-IVR": "75%", "IVR-only": "100%"}
MARK = {"Rule-Based": ("s", "tab:purple", "rule-based strategy"), "GP-Hedge": ("^", "tab:brown", "GP-Hedge"),
        "Agentic-RA": ("*", "tab:red", "LLM agent")}
NAME = {"Magnets": "Fe-Co-Ni problem", "MP-D": "Refractory alloy problem", "SYN-PEAKS": "Synthetic problem"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def panel(a, problem, level="none", markers=(), color="0.25", label="fixed balance", annotate=True):
    t = tab[(tab.problem == problem) & (tab.level == level)].set_index("strategy")
    f = t.loc[[s for s in FIXED if s in t.index]]
    a.errorbar(f.NLPD, f.HV, xerr=f.NLPD_sem, yerr=f.HV_sem, marker="o", ms=3.5, color=color, lw=1, capsize=0, label=label)
    if annotate:
        for s, r in f.iterrows():
            a.annotate(FIXED[s], (r.NLPD, r.HV), textcoords="offset points", xytext=(4, 4), fontsize=7, color=color)
    for s in markers:
        if s in t.index:
            mk, col, lab = MARK[s]
            r = t.loc[s]
            a.errorbar(r.NLPD, r.HV, xerr=r.NLPD_sem, yerr=r.HV_sem, marker=mk, color=col, ms=11 if mk == "*" else 6,
                       ls="none", capsize=0, label=lab, zorder=5)
    if f.NLPD.max() > 5:      # the synthetic problem: exploitation only has NLPD near 21
        a.set_xscale("log")
    if not a.xaxis_inverted():
        a.invert_xaxis()
    a.set_xlabel("NLPD (nats), axis reversed")


def row(problems, name, markers=(), extra=None):
    n = len(problems) + (extra is not None)
    fig, ax = plt.subplots(1, n, figsize=(2.9 * n, 2.6), squeeze=False)
    for a, p in zip(ax[0], problems):
        panel(a, p + ("-MAIN" if p == "Magnets" else "_MAIN"), markers=markers)
        a.set_title(NAME[p])
    ax[0, 0].set_ylabel("final hypervolume")
    if extra is not None:
        extra(ax[0, -1])
    ax[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)


def quarters(a):
    txt = (REPO / "figures/v4/storyline_checks.txt").read_text()
    for key, lab, col in [("Magnets-MAIN", "Fe-Co-Ni", "tab:blue"), ("MP-D_MAIN", "refractory alloy", "tab:orange"),
                          ("SYN-PEAKS_MAIN", "synthetic", "tab:green")]:
        q = [float(x) for x in re.search(rf"{key}\s+n \d+: quarters ([\d. ]+);", txt).group(1).split()]
        a.plot([1, 2, 3, 4], [100 * x for x in q], marker="o", ms=3.5, color=col, label=lab)
    a.set_ylim(0, 100); a.set_xticks([1, 2, 3, 4])
    a.set_xlabel("quarter of the campaign"); a.set_ylabel("exploration chosen (%)")
    a.set_title("LLM agent"); a.legend(fontsize=7, frameon=False)


row(["Magnets", "MP-D", "SYN-PEAKS"], "fig_balance.pdf")
# Figure C: top row as figure A with markers and the agent's exploration by quarter; bottom row under constraints
fig, ax = plt.subplots(2, 4, figsize=(11.6, 5.4))
for a, p_ in zip(ax[0], ["Magnets", "MP-D", "SYN-PEAKS"]):
    panel(a, p_ + ("-MAIN" if p_ == "Magnets" else "_MAIN"), markers=MARK)
    a.set_title(NAME[p_])
quarters(ax[0, 3])
k = 0
for p_, pname in [("Magnets", "Fe-Co-Ni"), ("MP-D", "Refractory alloy")]:
    for prob, level, cname in [(p_ + ("-BUDGET" if p_ == "Magnets" else "_BUDGET"), "none", "budget cut"),
                               (p_ + ("-MAIN" if p_ == "Magnets" else "_MAIN"), "1.0", "element stock limit")]:
        a = ax[1, k]; k += 1
        panel(a, p_ + ("-MAIN" if p_ == "Magnets" else "_MAIN"), color="0.75", label="no constraint", annotate=False)
        panel(a, prob, level, markers=MARK, label=f"under the constraint")
        a.set_title(f"{pname}, {cname}")
ax[0, 0].set_ylabel("final hypervolume"); ax[1, 0].set_ylabel("final hypervolume")
ax[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
ax[1, 0].legend(fontsize=6.5, frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(FIG / "fig_adaptive.pdf")
plt.close(fig)
print("wrote fig_balance.pdf, fig_adaptive.pdf to", FIG.relative_to(REPO))


# Figure B: hypervolume against iteration for placements at a fixed balance
import numpy as np
fm = pd.concat([pd.read_csv(REPO / f"results/{r}/final_metrics.csv") for r in ["v4", "v4_controls", "burst22"]])
fm = fm.drop_duplicates(["problem", "strategy", "seed"])
ROWS = [[("Fixed-Mixed", "exploration-first schedule", "tab:green"), ("Exploit-First", "exploitation-first schedule", "tab:cyan"),
         ("Random-50pct-IVR", "random allocation at 50% exploration", "0.3")],
        [("Seq-22", "initial-exploration schedule", "tab:olive"), ("qEHVI", "exploitation only", "tab:blue"),
         ("Random-12pct-IVR", "random allocation at 12% exploration", "0.3")]]
PROBS = [("Magnets-MAIN", "Fe-Co-Ni problem"), ("MP-D_MAIN", "Refractory alloy problem"), ("SYN-PEAKS_MAIN", "Synthetic problem")]
fig, ax = plt.subplots(2, 3, figsize=(8.4, 4.8), sharex=True)
for i, strategies in enumerate(ROWS):
    for j, (prob, pname) in enumerate(PROBS):
        a = ax[i, j]
        for s_, lab, col in strategies:
            t = fm[(fm.problem == prob) & (fm.strategy == s_)]
            # the log is written before each batch is evaluated, so the refit final value is appended as the last point
            curves = np.array([list(pd.read_csv(f.replace("_evaluations", "_convergence")).metric_hv_ratio) + [hv]
                               for f, hv in zip(t.file, t.HV)])
            m, se = curves.mean(0), curves.std(0, ddof=1) / np.sqrt(len(curves))
            x = np.arange(len(m))
            a.plot(x, m, color=col, lw=1.2, label=lab)
            a.fill_between(x, m - se, m + se, color=col, alpha=0.2, lw=0)
        if i == 0:
            a.set_title(pname)
        if i == 1:
            a.set_xlabel("iteration")
        if j == 0:
            a.set_ylabel("hypervolume")
            a.legend(fontsize=6.5, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "fig_placement.pdf")
plt.close(fig)

# Figure D: what the campaign state predicts
st = pd.read_csv(REPO / "figures/testbed/secondary/search_targets.csv").set_index("target")
HOR = [("1step", "next"), ("br2", "2"), ("br4", "4"), ("br9", "9"), ("brend", "end")]
fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.7), gridspec_kw={"width_ratios": [1.5, 1, 1]})
for out, lab, col in [("HV", "hypervolume", "tab:blue"), ("NLPD", "NLPD", "tab:orange"), ("COV", "coverage of the 90% interval", "tab:green")]:
    for c, lw in [("d10", 1.6), ("d21", 0.6), ("d20", 0.6)]:
        y = [st.loc[f"{h}_{out}_{c}"].n_pass for h, _ in HOR]       # features above the shuffled level in all three groups of problems
        ax[0].plot(range(5), y, marker="o", ms=3, color=col, lw=lw, alpha=1 if c == "d10" else 0.5, label=lab if c == "d10" else None)
ax[0].set_yscale("symlog", linthresh=1); ax[0].set_ylim(-0.3, 1e5)
ax[0].set_xticks(range(5)); ax[0].set_xticklabels([h for _, h in HOR])
ax[0].set_xlabel("batches after the decision"); ax[0].set_ylabel("features above the shuffled level")
ax[0].legend(fontsize=7, frameon=False)
txt = (REPO / "figures/v4/storyline_checks.txt").read_text()
for a, out, yl in [(ax[1], "HV", "gain in final hypervolume"), (ax[2], "NLPD", "gain in NLPD (nats)")]:
    for k, (key, lab) in enumerate([("Magnets", "Fe-Co-Ni"), ("MP-D", "refractory\nalloy"), ("SYN-PEAKS", "synthetic")]):
        m = re.search(rf"{out}\s+{re.escape(key)}\s+states\s+\d+: best of 3 minus best constant ([\d.]+); same from random numbers alone ~([\d.]+)", txt)
        a.bar(k - 0.2, float(m.group(1)), 0.4, color="tab:red", label="best of the three allocations" if k == 0 else None)
        a.bar(k + 0.2, float(m.group(2)), 0.4, color="0.7", label="random numbers alone" if k == 0 else None)
    a.set_xticks(range(3)); a.set_xticklabels(["Fe-Co-Ni", "refractory\nalloy", "synthetic"]); a.set_ylabel(yl)
ax[1].legend(fontsize=6.5, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "fig_predict.pdf")
print("wrote fig_placement.pdf, fig_predict.pdf")
