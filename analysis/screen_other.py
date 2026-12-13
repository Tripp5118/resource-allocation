"""Screens B (element prices), C (when to stop) and D (what cumulative MI tracks), on saved runs.

B, C: v3 magnets runs (IVR arm). D: v2 runs (JES arm, where MI was reported) on Magnets-MAIN and MP-D_MAIN.
Prices are placeholder lab-powder prices in USD/kg; only their ratios matter here.
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

pd.set_option("display.width", 200)
REPO = Path(__file__).resolve().parents[1]
AW = dict(Fe=55.845, Co=58.933, Ni=58.693, V=50.942, Mo=95.95, Cr=52.0, Cu=63.546, Mn=54.938, C=12.011,
          W=183.84, Ta=180.95, Nb=92.906, Al=26.98, Ti=47.867, Si=28.086)
PRICE = dict(Fe=150, Co=600, Ni=300, V=2500, Mo=500, Cr=0, Cu=0, Mn=0, C=100, W=0, Ta=0, Nb=1200, Al=0, Ti=400,
             Si=200)
P = np.load(REPO / "results/screens/pool_Magnets.npz")
EL = list(P["elements"])
aw = np.array([AW[e] for e in EL])
pr = np.array([PRICE[e] for e in EL]) / 1000.0  # USD per g


def cost(X, sample_g=10.0):
    w = X * aw
    return sample_g * (w / w.sum(axis=1, keepdims=True)) @ pr


print("== B. powder cost per 10 g sample (USD)")
c = cost(P["X"])
print(f"  pool mean {c.mean():.2f} (min {c.min():.2f}, max {c.max():.2f}); true-front mean {c[P['pareto']].mean():.2f}")
rows = []
for f in glob.glob(str(REPO / "results/v3/Magnets-MAIN/seed_*/*/*_evaluations.csv")):
    e = pd.read_csv(f)
    e = e[e.iteration >= 1]
    e["cost"] = cost(e[[x for x in e.columns if x.startswith("x_")]].values)
    e["strategy"] = f.split("/")[-2]
    e["seed"] = f.split("/")[-3]
    rows.append(e[["strategy", "seed", "source", "cost"]])
D = pd.concat(rows)
mix = D[D.strategy.str.startswith("Random") | (D.strategy == "Fixed-Mixed")]
print("  per point, within mixed runs:", mix.groupby("source").cost.mean().round(2).to_dict())
t = D.groupby(["strategy", "seed"]).cost.sum().groupby("strategy").agg(["mean", "std"])
print("  campaign powder cost (80 points):\n    " + t.round(1).to_string().replace("\n", "\n    "))

print("\n== C. when does HV stop moving? v3 magnets, metric_hv_ratio by iteration")
conv = []
for f in glob.glob(str(REPO / "results/v3/Magnets-*/seed_*/*/*_convergence.csv")):
    d = pd.read_csv(f, usecols=["iteration", "metric_hv_ratio"]).dropna()
    d["problem"], d["seed"], d["strategy"] = f.split("/")[-4], f.split("/")[-3], f.split("/")[-2]
    conv.append(d)
C = pd.concat(conv)
for prob in ["Magnets-MAIN", "Magnets-BUDGET", "Magnets-DUAL"]:
    piv = C[(C.problem == prob) & C.iteration.isin([5, 10, 15, 20, 25, 30, 40])].pivot_table(
        index="strategy", columns="iteration", values="metric_hv_ratio")
    print(f"  {prob} mean HV ratio by iteration:\n    " + piv.round(3).to_string().replace("\n", "\n    "))
M = C[C.problem == "Magnets-MAIN"]
fin = M.groupby(["strategy", "seed"]).metric_hv_ratio.transform("max")
M = M.assign(frac=M.metric_hv_ratio / fin)
it95 = M[M.frac >= 0.97].groupby(["strategy", "seed"]).iteration.min()
print("  MAIN: iteration at which a run reaches 97% of its own final HV: median [10th, 90th pct]")
print("    " + it95.groupby("strategy").describe(percentiles=[.1, .5, .9])[["10%", "50%", "90%"]]
      .to_string().replace("\n", "\n    "))
# does a 5-iteration plateau predict little remaining gain?
out = []
for (s, seed), g in M.groupby(["strategy", "seed"]):
    h = g.sort_values("iteration").metric_hv_ratio.values
    for t_ in range(10, len(h) - 1):
        out.append(dict(strategy=s, flat=h[t_] - h[t_ - 5] < 1e-4, later=h[-1] - h[t_]))
O = pd.DataFrame(out)
print("  MAIN: HV still to come after an iteration, split by 'no HV gain in the previous 5 iterations'")
print("    " + O.groupby("flat").later.describe(percentiles=[.5, .9])[["count", "mean", "50%", "90%"]]
      .round(4).to_string().replace("\n", "\n    "))

print("\n== D. what does MI track? v2 runs (JES arm)")
for prob, pool in [("Magnets-MAIN", "Magnets"), ("MP-D_MAIN", "MP-D")]:
    rows = []
    for f in glob.glob(str(REPO / f"results/v2/{prob}/seed_*/*/*_convergence.csv")):
        s = f.split("/")[-2]
        d = pd.read_csv(f)
        d = d[d.iteration >= 1]
        nl = d[[c for c in d.columns if c.startswith("metric_nlpd_obj")]].mean(axis=1)
        nlf = d[[c for c in d.columns if c.startswith("metric_nlpd_front_obj")]].mean(axis=1)
        rows.append(pd.DataFrame(dict(strategy=s, seed=f.split("/")[-3], it=d.iteration, mi=d.information_gain,
                                      gap_inf=1 - d.metric_inferred_hv_ratio, gap_hv=1 - d.metric_hv_ratio,
                                      nlpd=nl, nlpd_front=nlf, n_exp=d.selected_n_exp)))
    R = pd.concat(rows, ignore_index=True).dropna(subset=["mi"])


    tot = R.groupby(["strategy", "seed"]).mi.sum()
    early = R[R.it <= 10].groupby(["strategy", "seed"]).mi.sum()
    print(f"  {prob}: share of a run's total MI gathered by iteration 10 (median over runs): "
          f"{(early / tot).median():.2f}; per-iteration MI, it 1-5 vs 35-40: "
          f"{R[R.it <= 5].mi.mean():.2f} vs {R[R.it >= 35].mi.mean():.2f}")
    # across runs at a fixed iteration: is a batch's MI higher when the predicted front is further from the truth?
    for it in [10, 20, 30]:
        x = R[R.it == it]
        r1 = spearmanr(x.mi, x.gap_inf).statistic
        r2 = spearmanr(x.mi, x.gap_hv).statistic
        print(f"    iteration {it}: Spearman(batch MI, 1 - inferred HV ratio) {r1:+.2f}; "
              f"(batch MI, 1 - HV ratio) {r2:+.2f}  [n={len(x)}]")
    # within strategy, across seeds: does a run's total MI predict its final NLPD / front NLPD?
    fin = R.sort_values("it").groupby(["strategy", "seed"]).last()
    fin["tot"] = tot
    print("    within each strategy across seeds, Spearman(total MI, final NLPD) / (total MI, final front-NLPD):")
    for s, g in fin.groupby(level=0):
        if len(g) > 5:
            print(f"      {s:18s} {spearmanr(g.tot, g.nlpd).statistic:+.2f} / "
                  f"{spearmanr(g.tot, g.nlpd_front).statistic:+.2f}  n={len(g)}")
    sm = fin.groupby(level=0).agg(tot=("tot", "mean"), nlpd=("nlpd", "mean"), nlpd_front=("nlpd_front", "mean"))
    print(f"    across strategy means: Spearman(total MI, NLPD) {spearmanr(sm.tot, sm.nlpd).statistic:+.2f}, "
          f"(total MI, front-NLPD) {spearmanr(sm.tot, sm.nlpd_front).statistic:+.2f}")
