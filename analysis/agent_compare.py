"""Agentic-RA (Claude Sonnet 5.5, split format) vs the non-LLM strategies, paired by seed, on every problem and stock level.
Final HV, NLPD and cov90 are refit values (analysis/final_metrics.py); speed is the mean logged HV ratio over iterations;
MI is the summed in-loop information gain. Share is the fraction of batch points the agent gave to IVR.
Run after final_metrics.py on results/v4_agent, results/stock_1.0, results/stock_1.25. Output: figures/v4/agent_compare.txt
`agent_compare.py _opus` reads the Claude Opus 5.5 reruns (results/v4_agent_opus, results/stock_*_opus) instead and
writes agent_compare_opus.txt and agent_runs_opus.csv."""
import json
import sys
from pathlib import Path
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
SUF = sys.argv[1] if len(sys.argv) > 1 else ""
STOCK = REPO.parent / "resource-allocation-stock/results"
REFS = ["qEHVI", "Rule-Based", "Fixed-Mixed", "Random-12pct-IVR", "Random-25pct-IVR", "Random-50pct-IVR",
        "Random-75pct-IVR", "Seq-22", "qEHVI-depletion"]
METRICS = ["HV", "speed", "NLPD", "cov90", "MI"]


def load(files, level):
    d = pd.concat([pd.read_csv(f) for f in files])
    d = d[~d.strategy.str.contains("failed")].copy()
    d["level"] = level
    return d


d = pd.concat([
    load([REPO / f"results/{r}/final_metrics.csv" for r in ["v4", "v4_controls", "burst22", "v4_agent" + SUF]], "none"),
    *[load([STOCK / f"stock_{s}/final_metrics.csv", REPO / f"results/stock_{s}{SUF}/final_metrics.csv"], s) for s in ["1.0", "1.25"]],
])
# local stock folders hold copies of some baselines; keep only the agent from them
d = d[~(d.file.str.startswith(str(REPO / "results/stock_")) & (d.strategy != "Agentic-RA"))]
d = d[d.strategy.isin(REFS + ["Agentic-RA"])].drop_duplicates(["level", "problem", "strategy", "seed"])
conv = {f: pd.read_csv(f.replace("_evaluations", "_convergence")) for f in d.file}
d["speed"] = [conv[f].metric_hv_ratio.mean() for f in d.file]
d["MI"] = [conv[f].information_gain.sum() for f in d.file]

ag = d[d.strategy == "Agentic-RA"].copy()
tr = {f: pd.read_csv(Path(f).parent / "agent_logs/agent_trace.csv") for f in ag.file}
ag["share"] = [tr[f].n_explore.sum() / (tr[f].n_explore + tr[f].n_exploit).sum() for f in ag.file]
ag["fallbacks"] = [int(tr[f].fallback.fillna(0).astype(bool).sum()) for f in ag.file]

lines = [__doc__.split("\n")[0].replace("Claude Sonnet 5.5", "Claude Opus 5.5" if SUF else "Claude Sonnet 5.5"), ""]
for level in ["none", "1.0", "1.25"]:
    for p in ["Magnets-MAIN", "Magnets-BUDGET", "Magnets-DUAL", "MP-D_MAIN", "MP-D_BUDGET", "MP-D_DUAL", "SYN-PEAKS_MAIN"]:
        g = d[(d.level == level) & (d.problem == p)]
        a = ag[(ag.level == level) & (ag.problem == p)]
        if a.empty:
            continue
        lines += [f"=== {p}, stock {level}: agent n={len(a)}, IVR share {a.share.mean():.2f} "
                  f"(range {a.share.min():.2f}-{a.share.max():.2f}), fallbacks {a.fallbacks.sum()}",
                  g.groupby("strategy")[METRICS].mean().round(3).to_string()]
        for r in REFS:
            parts = []
            for m in METRICS:
                w = g.pivot_table(index="seed", columns="strategy", values=m)
                if r not in w or "Agentic-RA" not in w:
                    continue
                x = (w["Agentic-RA"] - w[r]).dropna()
                better = (x < 0).sum() if m == "NLPD" else (x > 0).sum()
                parts.append(f"{m} {x.mean():+.3f} (t {stats.ttest_1samp(x, 0).statistic:+.1f}, better {better}/{len(x)})")
            if parts:
                lines.append(f"  Agentic-RA minus {r}: " + ", ".join(parts))
        lines.append("")
(REPO / f"figures/v4/agent_compare{SUF}.txt").write_text("\n".join(lines))
ag[["level", "problem", "seed", "share", "fallbacks", "HV", "NLPD"]].to_csv(REPO / f"figures/v4/agent_runs{SUF}.csv", index=False)
print("\n".join(lines))
