"""Screen: would a finite per-element powder inventory create a decision that depends on the run's state?

Reads the cached magnets pool (analysis/screen_pool.py) and the saved v3 magnets runs. Assumes 10 g samples.
Prints: what the true front is made of; how much HV is still reachable when an element runs low;
how fast each acquisition uses each element (per point, from mixed runs so the state is shared);
seed-to-seed spread in use; when runs would run out under a few inventory levels.
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume

from resource_allocation.pareto import pareto_mask

REPO = Path(__file__).resolve().parents[1]
SAMPLE_G = 10.0
AW = dict(Fe=55.845, Co=58.933, Ni=58.693, V=50.942, Mo=95.95, Cr=52.0, Cu=63.546, Mn=54.938, C=12.011,
          W=183.84, Ta=180.95, Nb=92.906, Al=26.98, Ti=47.867, Si=28.086)
P = np.load(REPO / "results/screens/pool_Magnets.npz")
EL = list(P["elements"])
USED = ["Fe", "Co", "Ni", "V", "Mo", "C", "Nb", "Ti", "Si"]
aw = np.array([AW[e] for e in EL])


def grams(X):
    w = X * aw
    return SAMPLE_G * w / w.sum(axis=1, keepdims=True)


X, Y, pm, ref, max_hv = P["X"], P["Y"], P["pareto"], torch.as_tensor(P["ref"]), float(P["max_hv"])
G = grams(X)
idx = {e: EL.index(e) for e in USED}


def hv(Yf):
    if len(Yf) == 0:
        return 0.0
    m = pareto_mask(torch.as_tensor(Yf, dtype=torch.double)).numpy()
    return float(Hypervolume(ref_point=ref).compute(torch.as_tensor(Yf[m])))


import os
if os.environ.get("ONLY_A5") != "1":
    print("== A1. grams per 10 g sample: pool mean / true-front mean / front max")
    for e in USED:
        g = G[:, idx[e]]
        print(f"  {e:2s}  pool {g.mean():5.2f}  front {g[pm].mean():5.2f}  front-max {g[pm].max():5.2f}  "
              f"front points using >0: {np.mean(g[pm] > 0):.2f}")

    print("\n== A2. share of max HV still reachable if a sample may use at most R grams of one element")
    caps = [0, 1, 2, 4, 6, 8]
    for e in ["Fe", "Co", "Ni"] + ["V", "Mo", "Nb", "Ti", "Si", "C"]:
        g = G[:, idx[e]]
        row = []
        for R in caps if e in ("Fe", "Co", "Ni") else [0, 0.1, 0.2, 0.3]:
            row.append(f"R={R}:{hv(Y[g <= R + 1e-9]) / max_hv:.3f}")
        print(f"  {e:2s}  " + "  ".join(row))

    rows = []
    for problem in ["Magnets-MAIN", "Magnets-BUDGET", "Magnets-DUAL"]:
        for f in sorted(glob.glob(str(REPO / f"results/v3/{problem}/seed_*/*/*_evaluations.csv"))):
            parts = f.split("/")
            e = pd.read_csv(f)
            Xe = e[[c for c in e.columns if c.startswith("x_")]].values
            Ge = grams(Xe)
            for i in range(len(e)):
                rows.append(dict(problem=problem, seed=parts[-3], strategy=parts[-2], iteration=e.iteration[i],
                                 source=e.source[i], **{el: Ge[i, idx[el]] for el in USED}))
    D = pd.DataFrame(rows)
    D.to_csv(REPO / "results/screens/inventory_points.csv", index=False)

    print("\n== A3a. grams per point by acquisition, Magnets-MAIN, iterations >= 1 (init excluded)")
    M = D[(D.problem == "Magnets-MAIN") & (D.iteration >= 1)]
    mix = M[M.strategy.isin(["Random-25pct-IVR", "Random-50pct-IVR", "Random-75pct-IVR", "Fixed-Mixed"])]
    print("  within mixed runs (same states):")
    print(mix.groupby("source")[USED].mean().round(2).to_string())
    print("  pure runs:")
    print(M[M.strategy.isin(["qEHVI", "IVR-only"])].groupby("strategy")[USED].mean().round(2).to_string())

    print("\n== A3b. per-run total grams over the campaign (init excluded): mean, sd across 25 seeds, cv")
    tot = M.groupby(["strategy", "seed"])[USED].sum()
    for e in ["Co", "Ni", "Fe", "V", "Nb"]:
        s = tot[e].groupby("strategy").agg(["mean", "std"])
        s["cv"] = s["std"] / s["mean"]
        print(f"  {e}:\n" + s.round(2).to_string().replace("\n", "\n    "))

    print("\n== A3c. Co use by iteration window (grams per point), qEHVI vs IVR-only, MAIN")
    M2 = M.assign(window=pd.cut(M.iteration, [0, 5, 10, 20, 30, 40]))
    print(M2[M2.strategy.isin(["qEHVI", "IVR-only", "Random-50pct-IVR"])]
          .groupby(["strategy", "window"], observed=True)[["Co", "Ni", "Fe"]].mean().round(2).to_string())

    print("\n== A4. iteration at which Co inventory runs out (init counted), MAIN; inventory as share of qEHVI mean use")
    Mi = D[D.problem == "Magnets-MAIN"].copy()
    Mi["cumCo"] = Mi.groupby(["strategy", "seed"]).Co.cumsum()
    qmean = Mi[Mi.strategy == "qEHVI"].groupby("seed").Co.sum().mean()
    for frac in [0.4, 0.6, 0.8, 1.0]:
        inv = frac * qmean
        out = Mi[Mi.cumCo > inv].groupby(["strategy", "seed"]).iteration.min()
        runs = Mi.groupby(["strategy", "seed"]).size()
        res = out.reindex(runs.index).groupby("strategy").agg(
            ran_out=lambda s: s.notna().mean(), median_it="median", q10=lambda s: s.quantile(0.1),
            q90=lambda s: s.quantile(0.9))
        print(f"  inventory {inv:.0f} g Co ({frac:.0%} of qEHVI's mean use {qmean:.0f} g):")
        print("    " + res.round(1).to_string().replace("\n", "\n    "))

print("\n== A5. equal stock of each major powder (Fe, Co, Ni); dopants unlimited. Run stops at the first point that"
      "\n   would overdraw a stock. HV ratio of what was evaluated before that, evaluations made, which element ran out. MAIN")
allY = {}
for f in sorted(glob.glob(str(REPO / "results/v3/Magnets-MAIN/seed_*/*/*_evaluations.csv"))):
    parts = f.split("/")
    e = pd.read_csv(f)
    allY[(parts[-2], parts[-3])] = (grams(e[[c for c in e.columns if c.startswith("x_")]].values),
                                    e[["Ms", "NegLogHc", "LogHv"]].values)
maj = [idx["Fe"], idx["Co"], idx["Ni"]]
for stock in [200, 250, 300, 350, 1000]:
    rec = []
    for (s, seed), (Ge, Ye) in allY.items():
        cum = np.cumsum(Ge[:, maj], axis=0)
        over = np.where((cum > stock).any(axis=1))[0]
        n = over[0] if len(over) else len(Ge)
        which = ["Fe", "Co", "Ni"][int(np.argmax(cum[n] > stock))] if len(over) else "-"
        rec.append(dict(strategy=s, n=n, hv=hv(Ye[:n]) / max_hv, out=which))
    R = pd.DataFrame(rec)
    g = R.groupby("strategy").agg(hv=("hv", "mean"), hv_se=("hv", lambda x: x.std() / np.sqrt(len(x))),
                                  n_evals=("n", "mean"),
                                  first_out=("out", lambda x: x.value_counts().idxmax()))
    print(f"  stock {stock} g each:\n    " + g.sort_values("hv", ascending=False).round(3).to_string().replace("\n", "\n    "))
