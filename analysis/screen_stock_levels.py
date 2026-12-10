"""Screen candidate stock levels by replaying the saved v4 runs (each seed has its own start).

Stock rule (same as the stock branch): stock_e = level * N * mean grams of e over the whole pool, N = evaluations
in a campaign, 10 g samples. A replayed run stops before the first batch that would push any element's cumulative
use past its stock. That is pessimistic (a real run would switch to affordable compositions), so this only screens
designs. Per problem x level x strategy: how often and when runs hit a limit, seed spread of that iteration, which
element, HV ratio of what was evaluated before it, and whether the strategy ranking moves from the no-limit one.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume
from scipy.stats import spearmanr

from resource_allocation.pareto import pareto_mask

pd.set_option("display.width", 220)
REPO = Path(__file__).resolve().parents[1]
AW = dict(Fe=55.845, Co=58.933, Ni=58.693, V=50.942, Mo=95.95, Cr=52.0, Cu=63.546, Mn=54.938, C=12.011,
          W=183.84, Ta=180.95, Nb=92.906, Al=26.98, Ti=47.867, Si=28.086, Hf=178.49)
LEVELS = [1.0, 1.25]
PROBLEMS = {"Magnets-MAIN": "Magnets", "SYN-PEAKS_MAIN": "SYN-PEAKS", "MP-D_MAIN": "MP-D"}


def grams(X, labels):
    w = np.atleast_2d(X) * np.array([AW.get(e, 1.0) for e in labels])
    return 10.0 * w / w.sum(axis=1, keepdims=True)


out_rows = []
for prob, pool in PROBLEMS.items():
    P = np.load(REPO / f"results/screens/pool_{pool}.npz")
    labels = [str(e) for e in P["elements"]]  # SYN-PEAKS: "component i", weighed equally
    ref, max_hv = torch.as_tensor(P["ref"]), float(P["max_hv"])
    mean_g = grams(P["X"], labels).mean(axis=0)
    used = mean_g > 0

    def hv(Y):
        m = pareto_mask(torch.as_tensor(Y, dtype=torch.double)).numpy()
        return float(Hypervolume(ref_point=ref).compute(torch.as_tensor(Y[m])))

    runs = []
    for f in sorted(glob.glob(str(REPO / f"results/v4/{prob}/seed_*/*/*_evaluations.csv"))):
        e = pd.read_csv(f)
        if len(e) != 85:  # metadata is written during a run, so count evaluations to keep finished runs only
            continue
        xc = [c for c in e.columns if c.startswith("x_")]
        ycols = list(e.columns[e.columns.get_loc("score") + 1: e.columns.get_loc(xc[0])])
        runs.append((f.split("/")[-2], f.split("/")[-3], e.iteration.values, grams(e[xc].values, labels)[:, used],
                     e[ycols].values, e.source.values))
    if not runs:
        continue
    N = len(runs[0][2])
    el = [l for l, u in zip(labels, used) if u]

    # how differently the two acquisitions spend each element (points after the start, mixed strategies)
    mix = [(G[it >= 1], src[it >= 1]) for s, _, it, G, _, src in runs if s.startswith("Random") or s == "Fixed-Mixed"]
    if mix:
        Gm = np.vstack([g for g, _ in mix]); Sm = np.concatenate([s for _, s in mix])
        a, b = Gm[Sm == "qEHVI"].mean(0), Gm[Sm == "explore"].mean(0)
        print(f"\n### {prob}: {len(runs)} runs, {N} evaluations each. Grams per point, qEHVI vs IVR (mixed runs):")
        print("    " + "  ".join(f"{x} {p:.2f}/{q:.2f}" for x, p, q in zip(el, a, b) if max(p, q) > 0.05))

    base = {}
    for s, seed, it, G, Y, _ in runs:
        base[(s, seed)] = hv(Y) / max_hv
    for L in LEVELS:
        stock = L * N * mean_g[used]
        for s, seed, it, G, Y, _ in runs:
            cum = np.cumsum(G, axis=0)
            over = np.where((cum > stock).any(axis=1))[0]
            if len(over):
                bad_it = it[over[0]]
                n = int(np.searchsorted(it, bad_it))  # keep only batches before the one that overdraws
                elem = el[int(np.argmax((cum[over[0]] - stock) / stock))]
            else:
                bad_it, n, elem = np.nan, len(it), "-"
            out_rows.append(dict(problem=prob, level=L, strategy=s, seed=seed, runout_it=bad_it, n_eval=n, elem=elem,
                                 hv=hv(Y[:n]) / max_hv if n > 0 else 0.0, hv_nolimit=base[(s, seed)]))

R = pd.DataFrame(out_rows)
R.to_csv(REPO / "results/screens/stock_levels.csv", index=False)
for prob, Rp in R.groupby("problem", sort=False):
    print(f"\n=== {prob}")
    nolim = Rp[Rp.level == LEVELS[0]].groupby("strategy").hv_nolimit.mean()
    for L, g in Rp.groupby("level"):
        t = g.groupby("strategy").agg(
            ran_out=("runout_it", lambda x: x.notna().mean()), it_median=("runout_it", "median"),
            it_q25=("runout_it", lambda x: x.quantile(.25)), it_q75=("runout_it", lambda x: x.quantile(.75)),
            it_sd=("runout_it", "std"), first_out=("elem", lambda x: x.value_counts().idxmax()),
            evals=("n_eval", "mean"), hv=("hv", "mean"), hv_se=("hv", lambda x: x.std() / np.sqrt(len(x))))
        t["hv_nolimit"] = nolim
        rho = spearmanr(t.hv, t.hv_nolimit).statistic
        print(f"  level {L}x  (rank correlation with no-limit HV ranking: {rho:+.2f})")
        print("    " + t.sort_values("hv", ascending=False).round(3).to_string().replace("\n", "\n    "))
