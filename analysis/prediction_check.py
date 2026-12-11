"""Do the numbers the agent is shown predict what happens? Per iteration of the Sonnet 5.5 agent runs, for the split it chose:
- predicted HV gain (EHVI) vs realized HV gain, both in % of current HV. The EHVI is on normalized objectives and the
  realized gain in outcome_history.json is raw HV, so each is divided by its own current HV (normalized HV read
  from the prompt's "% of current HV"). raw_over_norm = raw HV / normalized HV: the factor the prompt's history
  table is off by when it shows raw gains next to normalized EHVI.
- predicted pool variance reduction vs realized drop in mean pool GP variance (menu_pool_var, next row minus this row),
- predicted change in pool NLPD vs realized change in true pool NLPD (metric_nlpd_obj*, next row minus this row).
Convergence rows are logged before the iteration's batch is evaluated, so row t+1 minus row t is the effect of batch t
(including the GP refit). Run level: summed predicted NLPD change vs the run's final (refit) NLPD and its total change.
Output: figures/v4/prediction_check.txt, figures/v4/prediction_check.png"""
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
FIN = pd.concat([pd.read_csv(REPO / f"results/{r}/final_metrics.csv") for r in ["v4_agent", "stock_1.0", "stock_1.25"]])
FIN = FIN[FIN.strategy == "Agentic-RA"].set_index("file")
rows, runs = [], []
for d in ["v4_agent", "stock_1.0", "stock_1.25"]:
    for run in glob.glob(str(REPO / f"results/{d}/*/seed_*/Agentic-RA")):
        prob = f"{run.split('/')[-3]} ({'no stock' if d == 'v4_agent' else d})"
        c = pd.read_csv(f"{run}/Agentic-RA_convergence.csv").set_index("iteration")
        k = len([x for x in c.columns if x.startswith("metric_nlpd_obj")])
        nl = c[[f"metric_nlpd_obj{j}" for j in range(k)]].mean(axis=1)
        hist = {h["iteration"]: h for h in json.load(open(f"{run}/agent_logs/outcome_history.json"))}
        pred, hvn = {}, {}
        for l in open(f"{run}/agent_logs/agent_calls.jsonl"):
            t = json.loads(l)
            m = re.search(r"predicted HV gain ([\d.eE+-]+) \(([\d.eE+-]+)% of current HV\)", t["prompt"]) if t["trip"] == 1 else None
            if m and float(m.group(2)) > 0:
                hvn[t["iteration"]] = float(m.group(1)) / (float(m.group(2)) / 100)
        for l in open(f"{run}/agent_logs/agent_tools.jsonl"):
            t = json.loads(l)
            if t["tool"] == "commit" and isinstance(t.get("result"), dict) and t["result"].get("ok"):
                pred[t["iteration"]] = t["result"]
        for it, p in pred.items():
            if it + 1 not in c.index or it not in hist or it not in hvn or not hist[it]["hv_before"]:
                continue
            n = int(p["n_explore"])
            rows.append(dict(problem=prob, run=run, it=it, n_ivr=n,
                             ehvi_h=100 * hist[it]["expected_improvement"] / hvn[it],
                             hv_gain=100 * hist[it]["actual_improvement"] / hist[it]["hv_before"],
                             raw_over_norm=hist[it]["hv_before"] / hvn[it],
                             vr_pred=c.loc[it, f"menu_opt{n}_var_red"], vr_real=c.loc[it, "menu_pool_var"] - c.loc[it + 1, "menu_pool_var"],
                             nlpd_pred=p["predicted_pool_nlpd_change"], nlpd_real=nl[it + 1] - nl[it]))
        f = f"{run}/Agentic-RA_evaluations.csv"
        if f in FIN.index:
            runs.append(dict(problem=prob, pred_sum=sum(p["predicted_pool_nlpd_change"] for p in pred.values()),
                             final=FIN.loc[f, "NLPD"], change=FIN.loc[f, "NLPD"] - nl[min(pred)]))
D, R = pd.DataFrame(rows), pd.DataFrame(runs)


def rho(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return stats.spearmanr(a[m], b[m])[0]


out = [__doc__.split("\n")[0], "",
       "Spearman correlation between predicted and realized, per iteration (one point per agent decision).",
       "Ratio = mean realized / mean predicted. NLPD sign: negative = better.", ""]
cols = ["problem", "n", "HV rho", "HV ratio", "HV gain=0", "var rho", "var ratio", "var realized<0", "NLPD rho", "NLPD ratio", "NLPD realized>0"]
tab = []
for p, g in list(D.groupby("problem")) + [("ALL", D)]:
    tab.append([p, len(g), rho(g.ehvi_h, g.hv_gain), g.hv_gain.mean() / g.ehvi_h.mean(), (g.hv_gain <= 0).mean(),
                rho(g.vr_pred, g.vr_real), g.vr_real.mean() / g.vr_pred.mean(), (g.vr_real < 0).mean(),
                rho(g.nlpd_pred, g.nlpd_real), g.nlpd_real.mean() / g.nlpd_pred.mean(), (g.nlpd_real > 0).mean()])
out.append(pd.DataFrame(tab, columns=cols).round(2).to_string(index=False))
out += ["", "Raw HV / normalized HV (median): " + ", ".join(f"{p} {g.raw_over_norm.median():.2f}" for p, g in D.groupby("problem"))]
out += ["", "Is the predicted NLPD change anything beyond the variance number? Spearman(predicted NLPD change, -predicted var_red), per iteration:"]
out += [f"  {p}: {rho(g.nlpd_pred, -g.vr_pred):.2f}" for p, g in D.groupby("problem")]
out += ["", "Run level: Spearman(summed predicted NLPD change, final refit NLPD) and (.., realized NLPD change over the run):"]
out += [f"  {p}: final {rho(g.pred_sum, g.final):+.2f}, change {rho(g.pred_sum, g.change):+.2f} (n={len(g)})" for p, g in R.groupby("problem")]
(REPO / "figures/v4/prediction_check.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, (x, y, t) in zip(ax, [("ehvi_h", "hv_gain", "HV gain (% of current HV)"), ("vr_pred", "vr_real", "pool variance reduction"),
                             ("nlpd_pred", "nlpd_real", "pool NLPD change (nats)")]):
    for p, g in D.groupby(D.problem.str.split(" ").str[0]):
        a.scatter(g[x], g[y], s=3, alpha=0.3, label=p)
    lo, hi = np.nanpercentile(np.r_[D[x], D[y]], [1, 99])
    a.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    a.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=f"predicted {t}", ylabel=f"realized {t}")
ax[0].set(xscale="symlog", yscale="symlog")
ax[0].legend(markerscale=4, fontsize=8)
fig.tight_layout()
fig.savefig(REPO / "figures/v4/prediction_check.png", dpi=150)
