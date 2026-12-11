"""How much could choosing the strategy per run gain, with and without stocks?

For each problem and condition: per seed, take the best final HV ratio among the strategies after the fact, average
over seeds, and subtract the best single strategy's average. This is an upper bound on what any allocator choosing
among these strategies per run could gain. Runs are deterministic, so it is real per seed but picked after the fact,
and it covers only these strategies, not all decision sequences. Logged last rows (they leave out the final batch).
Superseded by section C5 of analysis/claims.py, which uses the refit values.
Usage: python analysis/hindsight_stock.py  -> figures/v4/hindsight_stock.txt"""
import glob
import re
import subprocess
from pathlib import Path
import pandas as pd

STOCK = Path(__file__).resolve().parents[2] / "resource-allocation-stock/results"
ROOTS = {"no stock (v4)": Path("results/v4"), "stock 1.25x": STOCK / "stock_1.25", "stock 1.0x": STOCK / "stock_1.0"}
# runs still in progress on this machine: (stock level, experiment, seed, strategy)
_ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
RUNNING = {(m[3] or "none", m[0], m[1], m[2]) for m in re.findall(
    r"--experiment (\S+) --seeds (\d+) --strategies (\S+)(?:.*?--stock-level (\S+))?", _ps)}
PROBLEMS = ["Magnets-MAIN", "MP-D_MAIN", "SYN-PEAKS_MAIN"]


def finals(root, prob):
    rows = []
    for f in glob.glob(f"{root}/{prob}/seed_*/*/*_convergence.csv"):
        p = Path(f)
        level = re.search(r"stock_([\d.]+)", f)
        key = (level.group(1) if level else "none", prob, p.parent.parent.name[5:], p.parent.name)
        if "failed" in p.parent.name or key in RUNNING:
            continue
        c = pd.read_csv(f)
        if "metric_hv_ratio" not in c or len(c) < 2:
            continue
        rows.append({"seed": p.parent.parent.name, "strategy": p.parent.name, "hv": c.metric_hv_ratio.iloc[-1]})
    return pd.DataFrame(rows).pivot(index="seed", columns="strategy", values="hv")


out = []
for prob in PROBLEMS:
    T = {k: finals(r, prob) for k, r in ROOTS.items()}
    strats = sorted(set.intersection(*[set(t.columns) for t in T.values()]))
    out.append(f"=== {prob}  ({len(strats)} strategies in all conditions: {', '.join(strats)})")
    for k, t in T.items():
        t = t[strats].dropna()
        m = t.mean().sort_values(ascending=False)
        bound = t.max(axis=1).mean() - m.iloc[0]
        spread = m.iloc[0] - m.iloc[-1]
        out.append(f"  {k:14s} seeds {len(t):2d}  best {m.index[0]:18s} {m.iloc[0]:.3f}  2nd {m.index[1]:18s} {m.iloc[1]:.3f}"
                   f"  worst {m.index[-1]:18s} {m.iloc[-1]:.3f}  per-run-choice bound +{bound:.3f}")
print("\n".join(out))
Path("figures/v4/hindsight_stock.txt").write_text(__doc__ + "\n" + "\n".join(out) + "\n")
