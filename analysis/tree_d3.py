"""Depth-3 decision-tree screen: one seed per problem, all 27 sequences of IVR counts (0/1/2) for batches 1-3.
Row t of a convergence log is the state after t-1 batches, so row 4 = after the three decisions.
Reports, per problem: HV ratio, HV growth (row 4 - row 1) and NLPD after the three decisions; the spread over the
27 sequences; the determinism check (Seq-012 run twice); and how much of the spread the total number of IVR
points explains (R^2 of a fit on the count alone) versus their order.
Usage: python analysis/tree_d3.py <results dir with tree_d3 and tree_d3_dup>  -> figures/v4/tree_d3.txt"""
import glob, itertools, sys
from pathlib import Path
import numpy as np, pandas as pd

root = Path(sys.argv[1])
out = []
for p in ["SYN-PEAKS_MAIN", "MP-D_MAIN", "Magnets-MAIN"]:
    rows = []
    for seq in ("".join(s) for s in itertools.product("012", repeat=3)):
        f = glob.glob(f"{root}/tree_d3/{p}/seed_*/Seq-{seq}/Seq-{seq}_convergence.csv")
        if not f:
            continue
        c = pd.read_csv(f[0]).set_index("iteration")
        if 4 not in c.index:
            continue
        nl = c.filter(regex=r"^metric_nlpd_obj\d$").mean(axis=1)
        rows.append(dict(seq=seq, n_ivr=sum(map(int, seq)), hv=c.metric_hv_ratio[4], growth=c.metric_hv_ratio[4] - c.metric_hv_ratio[1],
                         speed=c.metric_hv_ratio[2:4].mean(), nlpd=nl[4]))
    if not rows:
        continue
    D = pd.DataFrame(rows)
    out.append(f"=== {p}: {len(D)} of 27 sequences done; start HV (row 1) shared by all")
    out.append(D.sort_values("hv", ascending=False).round(4).to_string(index=False))
    for k in ["hv", "growth", "nlpd"]:
        r2 = D.groupby("n_ivr")[k].transform("mean").pipe(lambda m: 1 - ((D[k] - m) ** 2).sum() / ((D[k] - D[k].mean()) ** 2).sum())
        out.append(f"  {k:6s} range {D[k].min():.4f} .. {D[k].max():.4f} (spread {D[k].max() - D[k].min():.4f}); "
                   f"share of variance explained by the IVR count alone: {r2:.2f}")
    d = glob.glob(f"{root}/tree_d3_dup/{p}/seed_*/Seq-012/Seq-012_convergence.csv")
    if d and "012" in set(D.seq):
        c = pd.read_csv(d[0]).set_index("iteration"); a = D.set_index("seq").loc["012"]
        out.append(f"  determinism: Seq-012 twice -> HV {a.hv:.6f} vs {c.metric_hv_ratio[4]:.6f}, "
                   f"NLPD {a.nlpd:.6f} vs {c.filter(regex=r'^metric_nlpd_obj\d$').mean(axis=1)[4]:.6f}")
print("\n".join(out))
Path("figures/v4/tree_d3.txt").write_text(__doc__ + "\n" + "\n".join(out) + "\n")
