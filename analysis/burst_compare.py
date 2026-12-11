"""Early-burst schedule (Seq-22: two all-IVR batches, then only qEHVI) vs the existing strategies, paired by seed.
Final HV and NLPD are refit values; speed is the mean logged HV ratio over iterations.
Run after: analysis/final_metrics.py results/burst22 <problems>. Output: figures/v4/burst_compare.txt"""
from pathlib import Path
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
REFS = ["qEHVI", "Fixed-Mixed", "Random-12pct-IVR", "Random-25pct-IVR", "Random-50pct-IVR", "Rule-Based"]

d = pd.concat([pd.read_csv(REPO / f"results/{r}/final_metrics.csv") for r in ["v4", "v4_controls", "burst22"]])
d = d[~d.strategy.str.contains("failed")]
d = d[d.strategy.isin(REFS + ["Seq-22"])].copy()
d["speed"] = [pd.read_csv(f.replace("_evaluations", "_convergence")).metric_hv_ratio.mean() for f in d.file]
lines = [__doc__.split("\n")[0], ""]
for p in ["Magnets-MAIN", "MP-D_MAIN", "SYN-PEAKS_MAIN"]:
    g = d[d.problem == p]
    if "Seq-22" not in set(g.strategy):
        continue
    lines += [f"=== {p}", g.groupby("strategy")[["HV", "speed", "NLPD"]].mean().round(3).to_string()]
    for r in REFS:
        parts = []
        for m in ["HV", "speed", "NLPD"]:
            w = g.pivot_table(index="seed", columns="strategy", values=m)
            if r not in w:
                continue
            x = (w["Seq-22"] - w[r]).dropna()
            parts.append(f"{m} {x.mean():+.3f} (t {stats.ttest_1samp(x, 0).statistic:+.1f}, wins {(x > 0).sum() if m != 'NLPD' else (x < 0).sum()}/{len(x)})")
        lines.append(f"  Seq-22 minus {r}: " + ", ".join(parts))
    lines.append("")
(REPO / "figures/v4/burst_compare.txt").write_text("\n".join(lines))
print("\n".join(lines))
