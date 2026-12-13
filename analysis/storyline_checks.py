"""Extra numbers for paper/storyline.md. Output: figures/v4/storyline_checks.txt
Each check says which statement of the storyline it supports.
1. Paired change in final HV and NLPD between neighbouring exploration shares (0, 12, 25, 50, 75, 100%).
   Supports questions 1 and 2: each added share of exploration costs more hypervolume and buys less model accuracy,
   and the exchange differs between problems.
2. Test bed, per problem, end of campaign: best of the three batch divisions tried at a state minus the division
   that is best on average for that problem; and the spread between two repeats differing only in random numbers.
   Supports question 4: how much a decision-maker could gain at one decision if it had a signal, stated per problem,
   and how much of that is indistinguishable from random-number spread. Not an upper bound over decision sequences.
3. LLM agent (Opus runs): share of exploratory points by quarter of the campaign.
   Supports question 4: whether the agent's small differences from random placement at the same balance come from
   when it explores (question 3 says early exploration is the one placement that matters).
    .venv/bin/python analysis/storyline_checks.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.argv = sys.argv[:1]
sys.path.insert(0, str(REPO / "analysis"))
import testbed_search as ts  # noqa: E402  (only load() is used; the frozen script is not changed)

MAIN = ["Magnets-MAIN", "MP-D_MAIN", "SYN-PEAKS_MAIN"]
ORDER = ["qEHVI", "Random-12pct-IVR", "Random-25pct-IVR", "Random-50pct-IVR", "Random-75pct-IVR", "IVR-only"]
out = []
D = pd.concat([pd.read_csv(REPO / f"results/{r}/final_metrics.csv") for r in ("v4", "v4_controls")])
D = D[~D.strategy.str.contains("failed")]
out.append("## 1. Paired change between neighbouring shares (mean +- SEM over seeds; HV also in % of the qEHVI mean)")
for p in MAIN:
    out.append(f"### {p}")
    for k in ("HV", "NLPD"):
        w = D[D.problem == p].pivot_table(index="seed", columns="strategy", values=k)
        for a, b in zip(ORDER, ORDER[1:]):
            x = (w[b] - w[a]).dropna()
            pct = f" ({100 * x.mean() / w['qEHVI'].mean():+.1f}%)" if k == "HV" else ""
            out.append(f"  {k:4s} {a} -> {b}: {x.mean():+.3f} +- {x.sem():.3f}{pct}, t {stats.ttest_1samp(x, 0).statistic:+.1f}, n {len(x)}")

out.append("\n## 2. Test bed, end of campaign, per problem (larger = better; NLPD negated; coverage as -|cov-.9|)")
S, B = ts.load()
Bm = B.merge(S[["run", "t", "instance", "family"]], on=["run", "t"])
Bm["grp"] = np.where(Bm.family == "GEN", "GEN (generated)", Bm.instance)
for m in ts.METRICS:
    y = Bm[[f"bend_{m}_k{k}" for k in range(3)]].to_numpy(float)
    bc = pd.DataFrame(y).groupby(Bm.instance.values)[[0, 1, 2]].transform("mean").values.argmax(1)
    gain = np.nanmax(y, 1) - y[np.arange(len(y)), bc]
    noise = (Bm[f"bend_{m}_main"] - Bm[f"bend_{m}_null"]).to_numpy(float)
    for g in sorted(Bm.grp.unique()):
        mk = (Bm.grp == g).values
        sn = np.nanstd(noise[mk]) / np.sqrt(2)
        out.append(f"  {m:5s} {g:16s} states {mk.sum():4d}: best of 3 minus best constant {np.nanmean(gain[mk]):.4f}; "
                   f"same from random numbers alone ~{0.846 * sn:.4f} (repeat sd {sn:.4f}); mean by division k=0/1/2 "
                   + "/".join(f"{v:.3f}" for v in np.nanmean(y[mk], 0)))

out.append("\n## 3. LLM agent: share of exploratory points by quarter of the campaign (mean over seeds)")
for f in sorted((REPO / "results/v4_agent_opus").glob("*/")):
    tr = [pd.read_csv(t) for t in f.glob("seed_*/Agentic-RA/agent_logs/agent_trace.csv")]
    if not tr:
        continue
    q = []
    for t in tr:
        t = t.sort_values("iteration")
        q.append([c.n_explore.sum() / (c.n_explore.sum() + c.n_exploit.sum()) for c in (t.iloc[i] for i in np.array_split(np.arange(len(t)), 4))] + [t.n_explore.iloc[:2].sum() / 4])
    q = np.array(q)
    out.append(f"  {f.name:16s} n {len(tr)}: quarters " + " ".join(f"{v:.2f}" for v in q[:, :4].mean(0)) + f"; first two batches {q[:, 4].mean():.2f}")
(REPO / "figures/v4/storyline_checks.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
