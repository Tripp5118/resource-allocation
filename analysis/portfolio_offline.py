"""Offline check: one lab, one robot, three campaigns (Fe-Co-Ni, MP-D, SYN-PEAKS) sharing a budget of B batches.
How much does deciding which campaign gets the next batch matter?

qEHVI's choices do not depend on the budget left, so a qEHVI campaign stopped after n batches is the first n rows of
a full v4 qEHVI run. Seeds are paired by rank across problems (25 portfolios). Score = mean HV ratio of the three.
Allocators: equal split; best fixed split chosen after the fact over all portfolios; per-portfolio best split after
the fact (ceiling); greedy adaptive: 5 batches each, then each batch goes to the campaign whose observed hypervolume
grew most (relatively) over its last 3 batches (observable: the ratio's denominator is a constant).
Writes figures/v4/portfolio_offline.txt"""
import glob, itertools
from pathlib import Path
import numpy as np, pandas as pd

PROBS = ["Magnets-MAIN", "MP-D_MAIN", "SYN-PEAKS_MAIN"]
curves = []
for p in PROBS:
    fs = sorted(glob.glob(f"results/v4/{p}/seed_*/qEHVI/qEHVI_convergence.csv"))
    curves.append([pd.read_csv(f).query("iteration >= 0").metric_hv_ratio.values[:40] for f in fs])
n = min(len(c) for c in curves)
C = np.array([[curves[j][i] for j in range(3)] for i in range(n)])  # portfolio x campaign x batches


def score(port, split):
    return np.mean([port[j][min(k, 39)] for j, k in enumerate(split)])


def greedy(port, B, start=5, w=3):
    k = [start] * 3
    while sum(k) < B:
        g = [port[j][k[j]] / port[j][max(k[j] - w, 0)] - 1 if k[j] < 39 else -1 for j in range(3)]
        k[int(np.argmax(g))] += 1
    return score(port, k), k


out = [__doc__.split("\n")[0], f"portfolios: {n}"]
for B in [30, 45, 60, 90]:
    splits = [s for s in itertools.product(range(3, 40), repeat=3) if sum(s) == B]
    eq = np.mean([score(P, [B // 3] * 3) for P in C])
    table = np.array([[score(P, s) for s in splits] for P in C])
    best_fixed = table.mean(0).max(); bf = splits[table.mean(0).argmax()]
    oracle = table.max(1).mean()
    gr = [greedy(P, B) for P in C]
    gmean = np.mean([g[0] for g in gr]); gsplit = np.mean([g[1] for g in gr], 0).round(1)
    out.append(f"B={B:2d}: equal {eq:.3f} | best fixed {best_fixed:.3f} {bf} | greedy adaptive {gmean:.3f} (avg split {gsplit}) | per-portfolio ceiling {oracle:.3f}")
print("\n".join(out))
Path("figures/v4/portfolio_offline.txt").write_text(__doc__ + "\n" + "\n".join(out) + "\n")
