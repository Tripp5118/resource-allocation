"""Each strategy that chooses the balance during the campaign against the fixed balances, paired by seed.

    .venv/bin/python analysis/adaptive_table.py

Purpose in the storyline (question 4): the skeleton says the rule-based strategy, GP-Hedge and the LLM agent end where
a fixed balance near their own ends. claims.py and agent_compare.py give some of these pairs; this gives all of them,
for every problem setting and stock level, and is the source of the supplementary table. A row is strategy minus
fixed balance: final hypervolume, NLPD and mean hypervolume over the campaign, with t = mean / standard error.
Output: figures/v4/adaptive_table.txt and .csv"""
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
STOCK = REPO.parent / "resource-allocation-stock/results"
FIXED = ["qEHVI", "Random-12pct-IVR", "Random-25pct-IVR", "Random-50pct-IVR"]
ADAPT = ["Rule-Based", "GP-Hedge", "Agentic-RA"]
OTHER = ["Fixed-Mixed", "Rule-Based-replay"]   # compared in the table, never used as the nearest fixed balance


def load(files, level):
    d = pd.concat([pd.read_csv(f) for f in files if Path(f).exists()])
    return d[~d.strategy.str.contains("failed")].assign(level=level)


d = pd.concat([
    load([REPO / f"results/{r}/final_metrics.csv" for r in ["v4", "v4_controls", "v4_agent_opus"]], "none"),
    *[load([STOCK / f"stock_{s}/final_metrics.csv", REPO / f"results/stock_{s}_opus/final_metrics.csv"], s) for s in ["1.0", "1.25"]],
])
d = d[~(d.file.str.startswith(str(REPO / "results/stock_")) & (d.strategy != "Agentic-RA"))]   # local stock folders: agent only
d = d[d.strategy.isin(FIXED + ADAPT + OTHER)].drop_duplicates(["level", "problem", "strategy", "seed"]).copy()
conv = {f: pd.read_csv(f.replace("_evaluations", "_convergence")) for f in d.file}
d["speed"] = [conv[f].metric_hv_ratio.mean() for f in d.file]
d["share"] = [conv[f].selected_n_exp.dropna().mean() / 2 for f in d.file]

rows, lines = [], [__doc__.split("\n")[0], ""]
for level in ["none", "1.0", "1.25"]:
    for p in ["Magnets-MAIN", "Magnets-BUDGET", "Magnets-DUAL", "MP-D_MAIN", "MP-D_BUDGET", "MP-D_DUAL", "SYN-PEAKS_MAIN"]:
        g = d[(d.level == level) & (d.problem == p)]
        if g.empty:
            continue
        lines.append(f"=== {p}, stock {level}")
        means = g.groupby("strategy")[["share", "HV", "NLPD", "speed"]].mean().round(3)
        means.loc[means.index.isin(OTHER), "share"] = float("nan")
        lines.append(means.to_string())
        for a in ADAPT:
            for f in FIXED + OTHER:
                parts = {}
                for m in ["HV", "NLPD", "speed"]:
                    w = g.pivot_table(index="seed", columns="strategy", values=m)
                    if a in w and f in w:
                        x = (w[a] - w[f]).dropna()
                        parts[m] = (x.mean(), x.mean() / (x.std(ddof=1) / np.sqrt(len(x))), len(x))
                if parts:
                    lines.append(f"  {a} (share {means.share[a]:.2f}) minus {f}: " +
                                 ", ".join(f"{m} {v:+.3f} (t {t:+.1f})" for m, (v, t, n) in parts.items()) + f", n {parts['HV'][2]}")
                    rows.append(dict(level=level, problem=p, strategy=a, share=means.share[a], against=f,
                                     **{f"{m}_{k}": val for m, (v, t, n) in parts.items() for k, val in (("diff", v), ("t", t))}))
        lines.append("")
(REPO / "figures/v4/adaptive_table.txt").write_text("\n".join(lines) + "\n")
t = pd.DataFrame(rows)
t.round(4).to_csv(REPO / "figures/v4/adaptive_table.csv", index=False)
# the comparison the paper makes: each strategy against the fixed balance nearest its own
near = t[t.against.isin(FIXED)].assign(gap=lambda x: (x.share - x.against.map({"qEHVI": 0, "Random-12pct-IVR": .125, "Random-25pct-IVR": .25, "Random-50pct-IVR": .5})).abs())
near = near.loc[near.groupby(["level", "problem", "strategy"]).gap.idxmin()]
print(near[["level", "problem", "strategy", "share", "against", "HV_diff", "HV_t", "NLPD_diff", "NLPD_t", "speed_diff", "speed_t"]].round(3).to_string(index=False))
with open(REPO / "figures/v4/adaptive_table.txt", "a") as fh:
    fh.write("## Each strategy against the fixed balance nearest its own (HV, NLPD: strategy minus fixed)\n" +
             near[["level", "problem", "strategy", "share", "against", "HV_diff", "HV_t", "NLPD_diff", "NLPD_t", "speed_diff", "speed_t"]].round(3).to_string(index=False) + "\n")
