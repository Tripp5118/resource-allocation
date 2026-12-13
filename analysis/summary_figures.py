"""Figures and table for the four-question results summary (rebuttal/results_summary.md, git-ignored).
Every strategy's refit final metrics (final_metrics.py) on every problem and stock level, with each run's measured IVR
share (mean selected_n_exp / q over its logged iterations). Fixed-share strategies make a curve of metric vs share;
adaptive ones and Agentic-RA sit at the share they actually used.
Output: rebuttal/summary_figs/{share_curves.png, agent_timing.png, table.csv}"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
STOCK = REPO.parent / "resource-allocation-stock/results"
OUT = REPO / "rebuttal/summary_figs"
OUT.mkdir(parents=True, exist_ok=True)
Q = 2
FIXED = {"qEHVI": 0, "Random-12pct-IVR": .125, "Random-25pct-IVR": .25, "Random-50pct-IVR": .5, "Random-75pct-IVR": .75, "IVR-only": 1}
ADAPT = {"Rule-Based": ("s", "tab:purple"), "GP-Hedge": ("^", "tab:brown"), "Fixed-Mixed": ("D", "tab:green"),
         "Seq-22": ("v", "tab:olive"), "Exploit-First": ("P", "tab:cyan"), "Agentic-RA": ("*", "tab:red")}


def load(files, level):
    d = pd.concat([pd.read_csv(f) for f in files if Path(f).exists()])
    d = d[~d.strategy.str.contains("failed")].copy()
    d["level"] = level
    return d


d = pd.concat([
    load([REPO / f"results/{r}/final_metrics.csv" for r in ["v4", "v4_controls", "burst22", "v4_agent_opus"]], "none"),
    *[load([STOCK / f"stock_{s}/final_metrics.csv", REPO / f"results/stock_{s}_opus/final_metrics.csv"], s) for s in ["1.25", "1.0"]],
])
d = d[~(d.file.str.startswith(str(REPO / "results/stock_")) & (d.strategy != "Agentic-RA"))]
d = d[d.strategy.isin(list(FIXED) + list(ADAPT))].drop_duplicates(["level", "problem", "strategy", "seed"]).copy()
conv = {f: pd.read_csv(f.replace("_evaluations", "_convergence")) for f in d.file}
d["share"] = [conv[f].selected_n_exp.dropna().mean() / Q for f in d.file]
d["speed"] = [conv[f].metric_hv_ratio.mean() for f in d.file]
d["MI"] = [conv[f].information_gain.sum() for f in d.file]
M = ["HV", "NLPD", "cov90", "MI"]
g = d.groupby(["level", "problem", "strategy"])
tab = g[M + ["share", "speed"]].mean().join(g[M].sem().add_suffix("_sem")).join(g.size().rename("n")).reset_index()
tab.round(4).to_csv(OUT / "table.csv", index=False)

PANELS = [("Magnets-MAIN", "Fe-Co-Ni"), ("Magnets-BUDGET", "Fe-Co-Ni budget cut"), ("Magnets-DUAL", "Fe-Co-Ni dual cut"),
          ("MP-D_MAIN", "MP-D"), ("MP-D_BUDGET", "MP-D budget cut"), ("MP-D_DUAL", "MP-D dual cut"), ("SYN-PEAKS_MAIN", "SYN-PEAKS")]
LEVELS = {"none": ("no stock", "-", 1.0), "1.25": ("stock 1.25x", "--", 0.6), "1.0": ("stock 1.0x", ":", 0.6)}
YL = {"HV": "final HV ratio", "NLPD": "final pool NLPD (lower better)", "cov90": "90% coverage", "MI": "summed info gain"}
fig, ax = plt.subplots(len(M), len(PANELS), figsize=(3.1 * len(PANELS), 2.6 * len(M)), squeeze=False)
for j, (p, title) in enumerate(PANELS):
    for i, m in enumerate(M):
        a = ax[i, j]
        ys = []
        for lv, (lname, ls, alpha) in LEVELS.items():
            t = tab[(tab.problem == p) & (tab.level == lv)]
            if t.empty:
                continue
            f = t[t.strategy.isin(FIXED)].sort_values("share")
            a.errorbar(f.share, f[m], yerr=f[f"{m}_sem"], ls=ls, color="0.3", alpha=alpha, marker="o", ms=3, capsize=0,
                       label=f"fixed share, {lname}" if (i, j) == (0, 0) else None)
            for s, (mk, col) in ADAPT.items():
                r = t[t.strategy == s]
                if len(r):
                    a.errorbar(r.share, r[m], yerr=r[f"{m}_sem"], marker=mk, color=col, ms=9 if s == "Agentic-RA" else 6,
                               alpha=1 if lv == "none" else 0.45, ls="none",
                               label=f"{s} (Sonnet 5.5)" if s == "Agentic-RA" and (i, j) == (0, 0) and lv == "none"
                               else (s if (i, j) == (0, 0) and lv == "none" else None))
            ys += list(t[m])
        if m == "NLPD" and ys:  # qEHVI's NLPD on SYN-PEAKS (about 21) would flatten the panel
            ys = sorted(ys)
            a.set_ylim(min(ys) - 0.1, min(ys[-1], 3 * np.median(ys)) + 0.2)
        if i == 0:
            a.set_title(title, fontsize=10)
        if j == 0:
            a.set_ylabel(YL[m], fontsize=9)
        if i == len(M) - 1:
            a.set_xlabel("share of batch points from IVR", fontsize=9)
        a.tick_params(labelsize=8)
fig.legend(loc="lower center", ncol=5, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "share_curves.png", dpi=130)

# when the agent explores: mean IVR points per batch by iteration
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
for a, fam in zip(ax, ["Magnets", "MP-D", "SYN-PEAKS"]):
    for p, title in PANELS:
        if not p.startswith(fam):
            continue
        for lv, (lname, ls, _) in LEVELS.items():
            fs = [f for f in d[(d.problem == p) & (d.level == lv) & (d.strategy == "Agentic-RA")].file]
            if not fs:
                continue
            c = pd.concat([conv[f][["iteration", "selected_n_exp"]] for f in fs]).groupby("iteration").selected_n_exp.mean()
            a.plot(c.index, c.values, ls=ls, label=f"{title}, {lname}" if lv != "none" else title)
    a.set(title=fam.replace("Magnets", "Fe-Co-Ni"), xlabel="iteration", ylim=(-0.05, 2.05))
    a.legend(fontsize=7)
ax[0].set_ylabel("Agentic-RA mean IVR points per batch (of 2)")
fig.tight_layout()
fig.savefig(OUT / "agent_timing.png", dpi=130)
print(tab[tab.strategy.isin(["Agentic-RA", "Rule-Based", "qEHVI", "Random-50pct-IVR"])].round(3).to_string())
