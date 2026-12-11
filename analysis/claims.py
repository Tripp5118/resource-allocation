"""Numbers behind every claim of the revision, regenerated from the refit tables in one place.

Inputs (refit on all 85 evaluations by analysis/final_metrics.py; speed = mean logged HV ratio over iterations,
read from each run's convergence log):
  results/v4/final_metrics.csv                      main rerun, 7 problem settings x 25 seeds
  results/v4_controls/final_metrics.csv             Random-12pct-IVR, Rule-Based-replay, Exploit-First
  ../resource-allocation-stock/results/stock_{1.0,1.25}/final_metrics.csv   stock setting (MAIN problems)
Output: figures/v4/claims_numbers.md, one section per claim (C1-C7), each saying which runs and test it uses.
Paired tests are over seeds (each seed shares its initial design across strategies). Lower NLPD is better.
    python analysis/claims.py"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
STOCK = REPO.parent / "resource-allocation-stock/results"
MAIN = ["Magnets-MAIN", "MP-D_MAIN", "SYN-PEAKS_MAIN"]
ALL = MAIN[:2] + ["Magnets-BUDGET", "Magnets-DUAL", "MP-D_BUDGET", "MP-D_DUAL"] + MAIN[2:]
SHARES = {"qEHVI": 0.0, "Random-12pct-IVR": 0.12, "Random-25pct-IVR": 0.25, "Random-50pct-IVR": 0.5,
          "Random-75pct-IVR": 0.75, "IVR-only": 1.0}


def load(path):
    d = pd.read_csv(path)
    d = d[~d.strategy.str.contains("failed")]
    conv = d.file.str.replace("_evaluations.csv", "_convergence.csv", regex=False)
    d["speed"] = [pd.read_csv(f).metric_hv_ratio.mean() for f in conv]
    d["share"] = [(lambda c: c.selected_n_exp.sum() / (2 * len(c)))(pd.read_csv(f).query("iteration >= 1")) for f in conv]
    return d


def wide(d, prob, k):
    return d[d.problem == prob].pivot_table(index="seed", columns="strategy", values=k)


def paired(d, prob, a, b, k):
    w = wide(d, prob, k)[[a, b]].dropna()
    x = w[a] - w[b]
    return f"{x.mean():+.3f} (t {stats.ttest_1samp(x, 0).statistic:+.1f}, n {len(x)})"


def table(d, prob, strategies=None):
    t = d[d.problem == prob].groupby("strategy")[["HV", "speed", "NLPD", "cov90", "share"]].agg(["mean", "sem"])
    t.columns = [f"{a}" if b == "mean" else f"{a}_se" for a, b in t.columns]
    t = t[["HV", "HV_se", "speed", "NLPD", "NLPD_se", "cov90", "share"]].sort_values("HV", ascending=False)
    return (t.loc[[s for s in strategies if s in t.index]] if strategies else t).round(3).to_string()


V = load(REPO / "results/v4/final_metrics.csv")
C = load(REPO / "results/v4_controls/final_metrics.csv") if (REPO / "results/v4_controls/final_metrics.csv").exists() else V.iloc[:0]
D = pd.concat([V, C])
out = [__doc__.split("\n")[0], ""]

out += ["## C1. Mixing exploration matters: pure IVR loses HV everywhere; a small IVR share buys NLPD at little HV cost",
        "Runs: v4 refit, MAIN problems. Paired over seeds.", ""]
for p in MAIN:
    out += [f"### {p}", "```", table(D, p, list(SHARES)), "```",
            f"- Random-25 minus qEHVI: HV {paired(D, p, 'Random-25pct-IVR', 'qEHVI', 'HV')}, NLPD {paired(D, p, 'Random-25pct-IVR', 'qEHVI', 'NLPD')}",
            f"- IVR-only minus qEHVI: HV {paired(D, p, 'IVR-only', 'qEHVI', 'HV')}", ""]

out += ["## C2. The best share differs by problem, but one moderate share costs little",
        "Fixed shares only (qEHVI, Random-12/25/50/75, IVR-only). 'Cost of 25%' = best-HV share minus Random-25, paired.", ""]
for p in MAIN:
    m = D[(D.problem == p) & D.strategy.isin(SHARES)].groupby("strategy")[["HV", "NLPD"]].mean()
    bh, bn = m.HV.idxmax(), m.NLPD.idxmin()
    out.append(f"- {p}: best HV at {bh} ({m.HV.max():.3f}); best NLPD at {bn} ({m.NLPD.min():.3f}); "
               f"cost of using 25% instead of the best-HV share: HV {paired(D, p, bh, 'Random-25pct-IVR', 'HV') if bh != 'Random-25pct-IVR' else '0 (25% is best)'}")
out.append("")

out += ["## C3. When you explore changes speed, not where you end up",
        "Fixed-Mixed (explore first), Exploit-First (explore last), Random-50 (random timing). MAIN problems only: with",
        "budget or time cuts their shares differ (a cut lands before Exploit-First's explore phase), so cuts test share, not order.", ""]
for p in MAIN:
    rows = [f"- {p}: shares " + ", ".join(f"{s} {wide(D, p, 'share')[s].mean():.2f}" for s in ["Fixed-Mixed", "Exploit-First", "Random-50pct-IVR"] if s in wide(D, p, 'share'))]
    for b in ["Fixed-Mixed", "Random-50pct-IVR"]:
        if "Exploit-First" in wide(D, p, "HV"):
            rows.append(f"  - Exploit-First minus {b}: HV {paired(D, p, 'Exploit-First', b, 'HV')}, NLPD {paired(D, p, 'Exploit-First', b, 'NLPD')}, speed {paired(D, p, 'Exploit-First', b, 'speed')}")
    out += rows
out.append("")

out += ["## C4. Adapting to the campaign's state does not beat random at the same share",
        "Rule-Based vs its replay (another seed's sequence, ignores this run) and vs Random-12 (its approximate share);",
        "GP-Hedge vs qEHVI (GP-Hedge's share is 4-12%).", ""]
for p in ALL:
    w = wide(D, p, "HV")
    rows = [f"- {p}: Rule-Based share {wide(D, p, 'share')['Rule-Based'].mean():.2f}"]
    for b in ["Rule-Based-replay", "Random-12pct-IVR", "Random-25pct-IVR"]:
        if b in w:
            rows.append(f"  - Rule-Based minus {b}: HV {paired(D, p, 'Rule-Based', b, 'HV')}, NLPD {paired(D, p, 'Rule-Based', b, 'NLPD')}, speed {paired(D, p, 'Rule-Based', b, 'speed')}")
    rows.append(f"  - GP-Hedge minus qEHVI: HV {paired(D, p, 'GP-Hedge', 'qEHVI', 'HV')}, NLPD {paired(D, p, 'GP-Hedge', 'qEHVI', 'NLPD')}")
    out += rows
out.append("")


def hindsight(d, p, strats):
    w = wide(d, p, "HV")[strats].dropna()
    m = w.mean()
    return f"best single {m.idxmax()} {m.max():.3f}; best per run after the fact {w.max(axis=1).mean():.3f} (+{w.max(axis=1).mean() - m.max():.3f}); seeds {len(w)}"


S = {lvl: load(STOCK / f"stock_{lvl}/final_metrics.csv") for lvl in ["1.25", "1.0"]}
common = sorted(set(V.strategy) & set(S["1.0"].strategy) & set(S["1.25"].strategy))
out += ["## C5. Room for any allocator choosing among our strategies per run is small, with or without stocks",
        f"Per seed, the best final HV among the same {len(common)} strategies chosen after the fact, minus the best single strategy.",
        "Runs are deterministic (a repeated run is identical), so this is real for each seed but chosen after the fact;",
        "it is not a bound over all decision sequences (see figures/v4/tree_d3.txt: early choices alone spread HV widely).", ""]
for p in MAIN:
    out.append(f"- {p}: no stock: {hindsight(V, p, common)}")
    for lvl in ["1.25", "1.0"]:
        out.append(f"  - stock {lvl}x: {hindsight(S[lvl], p, common)}")
out.append("")

out += ["## C6. Stocks lower HV but do not change which strategies lead; depletion-priced qEHVI does not separate",
        "Stock runs end early when no affordable composition is left; their HV is over what they evaluated.", ""]
for p in MAIN:
    for lvl in ["1.25", "1.0"]:
        out += [f"### {p}, stock {lvl}x", "```", table(S[lvl], p), "```"]
        best = S[lvl][S[lvl].problem == p].groupby("strategy").HV.mean().idxmax()
        if best != "qEHVI-depletion":
            out.append(f"- qEHVI-depletion minus {best}: HV {paired(S[lvl], p, 'qEHVI-depletion', best, 'HV')}")
    out.append("")

out += ["## C7. MI does not track model accuracy within a strategy",
        "Total MI = sum of the logged information_gain over the campaign; Spearman with refit final NLPD (positive = more MI,",
        "worse model), within each strategy, and pooled across strategies.", ""]
V["MI"] = [pd.read_csv(f).information_gain.sum() for f in V.file.str.replace("_evaluations.csv", "_convergence.csv", regex=False)]
for p in MAIN:
    g = V[V.problem == p]
    within = {s: stats.spearmanr(x.MI, x.NLPD).statistic for s, x in g.groupby("strategy") if x.MI.std() > 0}
    out.append(f"- {p}: pooled rho {stats.spearmanr(g.MI, g.NLPD).statistic:+.2f}; within strategy: "
               + ", ".join(f"{s} {r:+.2f}" for s, r in sorted(within.items())))
out.append("")

Path(REPO / "figures/v4/claims_numbers.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
