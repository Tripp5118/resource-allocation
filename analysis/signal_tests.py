"""Four checks on whether an in-campaign allocation signal exists in results/v2.

T1 ceiling: per problem and strategy, how many seeds reach HV ratio 0.95 / 0.99 and when.
T2 indicator regression (Random runs) with outcome windows 8, 15 and end-of-campaign, on
   NLPD, front-NLPD and HV ratio: average effect per JES point and the strongest interactions.
T3 MI as a metric: does cumulative in-loop MI predict final front-NLPD (a) across strategy
   means, (b) across seeds within a strategy, (c) per decision in Random runs, holding the
   number of JES points fixed.
T4 per-strategy table of final front-NLPD and 90% coverage, which poster_summary lacks.
"""

import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

import explore_indicators as EI

REPO = Path(__file__).resolve().parents[1]
STRATS = ["qEHVI", "JES-only", "Fixed-Mixed", "Rule-Based", "Random", "Random-25pct-JES",
          "Random-75pct-JES", "GP-Hedge", "Agentic-RA"]
PROBLEMS = ["Magnets-MAIN", "Magnets-BUDGET", "Magnets-DUAL", "MP-D_MAIN", "MP-D_BUDGET", "MP-D_DUAL",
            "SYN-EASY_MAIN", "SYN-HARD_MAIN", "SYN-HARD_BUDGET"]


def load_all():
    out = []
    for s in STRATS:
        for d in EI.load_runs(s):
            fr = [c for c in d.columns if re.fullmatch(r"metric_nlpd_front_obj\d", c)]
            cv = [c for c in d.columns if re.fullmatch(r"metric_cov90_obj\d", c)]
            d["front_nlpd"] = d[fr].mean(axis=1)
            d["cov90"] = d[cv].mean(axis=1)
            d["strategy"] = s
            out.append(d)
    return out


def t1_ceiling(runs):
    print("\n=== T1 ceiling: fraction of seeds reaching HV ratio >= 0.95 / 0.99, median iteration of first reach ===")
    rows = []
    for d in runs:
        hv = d.metric_hv_ratio.values
        it = d.iteration.values
        r = {"problem": d.problem.iloc[0], "strategy": d.strategy.iloc[0], "final": hv[-1]}
        for thr in (0.95, 0.99):
            hit = np.where(hv >= thr)[0]
            r[f"it{thr}"] = it[hit[0]] if len(hit) else np.nan
        rows.append(r)
    R = pd.DataFrame(rows)
    for p in PROBLEMS:
        g = R[R.problem == p]
        print(f"\n{p}")
        for s in STRATS:
            gg = g[g.strategy == s]
            if gg.empty:
                continue
            print(f"  {s:18s} final {gg.final.mean():.3f}  "
                  f">=0.95: {gg['it0.95'].notna().mean():.2f} of seeds, median it {gg['it0.95'].median():5.1f}  "
                  f">=0.99: {gg['it0.99'].notna().mean():.2f} of seeds, median it {gg['it0.99'].median():5.1f}")


def t2_windows(random_runs):
    print("\n=== T2 Random-decision regression: effect of one more JES point, by outcome window ===")
    for d in random_runs:
        d["nlpd_total"] = d["nlpd"]
    outcomes = [("nlpd", "NLPD"), ("front_nlpd", "front-NLPD"), ("metric_hv_ratio", "HV ratio")]
    for W in (8, 15, "end"):
        rows = []
        for d in random_runs:
            T = int(d.iteration.max())
            nexp = d.selected_n_exp.fillna(0).values
            tmax = T - (W if W != "end" else 1) + 1
            for t in range(2, tmax + 1):
                p = t - 1
                q = T if W == "end" else p + W
                r = dict(problem=d.problem.iloc[0], family=d.family.iloc[0], seed=d.seed.iloc[0], t=t, treat=nexp[t],
                         frac=t / T)
                for y, _ in outcomes:
                    r["d_" + y] = d[y].iloc[q] - d[y].iloc[p]
                rows.append(r)
        D = pd.DataFrame(rows).dropna()
        print(f"\n-- window {W}: {len(D)} decisions")
        for y, lab in outcomes:
            parts = []
            for fam, g in [("all", D)] + list(D.groupby("family")):
                s = EI.slope(g, "d_" + y)
                lo, hi = EI.boot(g, lambda x: EI.slope(x, "d_" + y), n=200)
                sig = "*" if (lo > 0 or hi < 0) else " "
                parts.append(f"{fam}: {s:+.4f} [{lo:+.4f},{hi:+.4f}]{sig}")
            print(f"  {lab:11s} " + " | ".join(parts))
        # does the effect depend on when in the campaign the decision is taken?
        Z = D.copy()
        for y, lab in outcomes:
            Z["y"] = Z.groupby("problem")["d_" + y].transform(lambda s: (s - s.mean()) / (s.std() or 1))
            X = np.c_[np.ones(len(Z)), Z.treat, Z.frac, Z.treat * Z.frac]
            b = np.linalg.lstsq(X, Z.y.values, rcond=None)[0]
            print(f"  {lab:11s} treat x frac_elapsed interaction {b[3]:+.3f} (std units; + = exploring late helps the metric more)")


def t3_mi(runs, random_runs):
    print("\n=== T3 cumulative in-loop MI vs final front-NLPD ===")
    rows = []
    for d in runs:
        rows.append(dict(problem=d.problem.iloc[0], strategy=d.strategy.iloc[0], seed=d.seed.iloc[0],
                         cum_mi=d.information_gain.fillna(0).sum(), front=d.front_nlpd.iloc[-1],
                         nlpd=d.nlpd.iloc[-1], hv=d.metric_hv_ratio.iloc[-1],
                         jes=d.selected_n_exp.fillna(0).sum()))
    R = pd.DataFrame(rows)
    print("\n(a) across strategy means, Spearman per problem (cum_MI vs front-NLPD; negative = more MI, better front accuracy)")
    print("(b) within strategy across seeds, median Spearman over strategies")
    print("(c) partial: front-NLPD ~ cum_MI + total JES points, per problem; coefficient on cum_MI (std units)")
    for p in PROBLEMS:
        g = R[R.problem == p]
        m = g.groupby("strategy")[["cum_mi", "front", "nlpd"]].mean()
        a = m.cum_mi.corr(m.front, method="spearman")
        a2 = m.cum_mi.corr(m.nlpd, method="spearman")
        b = np.median([gg.cum_mi.corr(gg.front, method="spearman") for _, gg in g.groupby("strategy") if len(gg) > 5])
        z = (g[["cum_mi", "jes", "front"]] - g[["cum_mi", "jes", "front"]].mean()) / g[["cum_mi", "jes", "front"]].std()
        X = np.c_[np.ones(len(z)), z.cum_mi, z.jes]
        c = np.linalg.lstsq(X, z.front.values, rcond=None)[0]
        print(f"  {p:16s} (a) front {a:+.2f}  nlpd {a2:+.2f}   (b) {b:+.2f}   (c) MI {c[1]:+.2f}  JES {c[2]:+.2f}")

    print("\n(d) per decision in Random runs: within the same number of JES points, does the MI of the chosen batch at t "
          "predict the change in front-NLPD over the next 15 iterations? slope of d_front on MI (std within problem), per family")
    rows = []
    W = 15
    for d in random_runs:
        T = int(d.iteration.max())
        mi = d.information_gain.fillna(0).values
        nexp = d.selected_n_exp.fillna(0).values
        for t in range(1, T - W + 1):
            rows.append(dict(problem=d.problem.iloc[0], family=d.family.iloc[0], seed=d.seed.iloc[0], treat=nexp[t],
                             mi=mi[t], d_front=d.front_nlpd.iloc[t + W] - d.front_nlpd.iloc[t],
                             d_nlpd=d.nlpd.iloc[t + W] - d.nlpd.iloc[t], front_t=d.front_nlpd.iloc[t]))
    D = pd.DataFrame(rows).dropna()
    for col in ("mi", "d_front", "d_nlpd", "front_t"):
        D[col + "_z"] = D.groupby("problem")[col].transform(lambda s: (s - s.mean()) / (s.std() or 1))
    print("    (each cell: raw slope | slope controlling for front-NLPD level at t, which removes regression to the mean)")
    for fam, g in [("all", D)] + list(D.groupby("family")):
        out = []
        for k in (0, 1, 2):
            gg = g[g.treat == k]
            if len(gg) < 30:
                out.append(f"{k} JES: n/a")
                continue
            def sl(x):
                return np.polyfit(x.mi_z, x.d_front_z, 1)[0]

            def sl_ctl(x):
                X = np.c_[np.ones(len(x)), x.mi_z, x.front_t_z]
                return np.linalg.lstsq(X, x.d_front_z.values, rcond=None)[0][1]
            lo, hi = EI.boot(gg, sl, n=200)
            lo2, hi2 = EI.boot(gg, sl_ctl, n=200)
            sig = "*" if (lo > 0 or hi < 0) else " "
            sig2 = "*" if (lo2 > 0 or hi2 < 0) else " "
            out.append(f"{k} JES: {sl(gg):+.3f}{sig} | ctl {sl_ctl(gg):+.3f} [{lo2:+.3f},{hi2:+.3f}]{sig2}")
        print(f"  {fam:10s} " + " | ".join(out))


def t4_table(runs):
    print("\n=== T4 final front-NLPD and 90% coverage per strategy (mean over seeds) ===")
    rows = [dict(problem=d.problem.iloc[0], strategy=d.strategy.iloc[0], front=d.front_nlpd.iloc[-1],
                 nlpd=d.nlpd.iloc[-1], cov90=d.cov90.iloc[-1], hv=d.metric_hv_ratio.iloc[-1],
                 cum_mi=d.information_gain.fillna(0).sum()) for d in runs]
    R = pd.DataFrame(rows).groupby(["problem", "strategy"]).mean().reset_index()
    for p in PROBLEMS:
        print(f"\n{p:16s} {'strategy':18s} {'HV':>6s} {'NLPD':>7s} {'frontNLPD':>10s} {'cov90':>6s} {'cumMI':>7s}")
        for _, r in R[R.problem == p].sort_values("front").iterrows():
            print(f"{'':16s} {r.strategy:18s} {r.hv:6.3f} {r.nlpd:7.3f} {r.front:10.3f} {r.cov90:6.3f} {r.cum_mi:7.1f}")
    R.to_csv(REPO / "figures/v2/signal_tests_final.csv", index=False)


if __name__ == "__main__":
    runs = load_all()
    random_runs = [d for d in runs if d.strategy.iloc[0] == "Random"]
    print(f"{len(runs)} runs, {len(random_runs)} Random runs")
    t4_table(runs)
    t1_ceiling(runs)
    t3_mi(runs, random_runs)
    t2_windows(random_runs)
