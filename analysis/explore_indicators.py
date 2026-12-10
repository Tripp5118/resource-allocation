"""Which campaign-state features predict when exploring pays, from the Random runs.

Random picks 0, 1 or 2 JES points per batch independently of the state, so within any slice of
the state the effect of exploring on later outcomes is unconfounded. For each decision at
iteration t: features from the logged row t-1 (observable in-campaign only), treatment =
JES points chosen at t, outcomes = change from row t-1 to row t-1+W in NLPD and HV ratio
(oracle metrics, used only as outcomes), and Pareto points added in that window.

Reports (1) effect per JES point within terciles of each feature, per problem family and
pooled, with seed-bootstrap intervals; (2) a pooled interaction ranking: how much each
standardized feature changes the per-JES-point effect.
"""

import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
W = 8
COST, Q = 100.0, 2
FAMILY = {"SYN": "synthetic", "MP-D": "RHEA", "Magnets": "magnets"}
RNG = np.random.default_rng(0)


def load_runs(strategy="Random"):
    out = []
    for f in glob.glob(str(REPO / f"results/v2/*/seed_*/{strategy}/{strategy}_convergence.csv")):
        problem, seed = f.split("/")[-4], f.split("/")[-3]
        d = pd.read_csv(f).sort_values("iteration").reset_index(drop=True)
        nl_cols = [c for c in d.columns if re.fullmatch(r"metric_nlpd_obj\d", c)]
        d["nlpd"] = d[nl_cols].mean(axis=1)
        d["problem"], d["seed"] = problem, f"{problem}/{seed}"
        d["family"] = next(v for k, v in FAMILY.items() if problem.startswith(k))
        out.append(d)
    return out


def decisions(runs):
    rows = []
    for d in runs:
        T = int(d.iteration.max())
        n_obj = len([c for c in d.columns if re.fullmatch(r"metric_nlpd_obj\d", c)])
        mi = d.information_gain.fillna(0.0).values
        ehvi = d.hypervolume_improvement.fillna(0.0).values
        nexp = d.selected_n_exp.fillna(0).values
        hv = d.total_hypervolume.values
        psize = d.pareto_size.fillna(0).values
        for t in range(2, T - W + 2):
            p = t - 1  # last row observable before deciding at t
            evals_left = min(d.budget_remaining.iloc[p] / COST, d.time_remaining.iloc[p] * Q)
            cum_mi = mi[1:p + 1].sum()
            cum_jes = nexp[1:p + 1].sum()
            rows.append(dict(
                problem=d.problem.iloc[0], family=d.family.iloc[0], seed=d.seed.iloc[0], t=t,
                treat=nexp[t],
                # outcomes
                d_nlpd=d.nlpd.iloc[p + W] - d.nlpd.iloc[p],
                d_hv=d.metric_hv_ratio.iloc[p + W] - d.metric_hv_ratio.iloc[p],
                pareto_added=max(0.0, psize[p + W] - psize[p]),
                # horizon
                evals_left=evals_left,
                frac_elapsed=t / (t + evals_left / Q),
                # progress (observable HV, normalized by current HV)
                hv_gain_1=(hv[p] - hv[p - 1]) / max(hv[p], 1e-9),
                hv_gain_3=(hv[p] - hv[max(0, p - 3)]) / max(hv[p], 1e-9),
                pareto_size=psize[p],
                pareto_added_3=max(0.0, psize[p] - psize[max(0, p - 3)]),
                stalled_3=float(hv[p] - hv[max(0, p - 3)] <= 1e-12),
                # information and its rate
                cum_mi=cum_mi,
                cum_mi_per_eval=cum_mi / max(1, Q * p),
                cum_mi_per_jes=cum_mi / max(1, cum_jes),
                jes_share_so_far=cum_jes / max(1, Q * p),
                last_mi=mi[p],
                last_mi_per_obj=mi[p] / n_obj,
                mi_trend_3=mi[p] - mi[max(1, p - 3)],
                last_ehvi=ehvi[p],
                log_last_ehvi=np.log10(max(ehvi[p], 1e-6)),
                ehvi_trend_3=np.log10(max(ehvi[p], 1e-6)) - np.log10(max(ehvi[max(1, p - 3)], 1e-6)),
                mi_over_ehvi=mi[p] / max(ehvi[p], 1e-6),
                log_mi_over_ehvi=np.log10(mi[p] / max(ehvi[p], 1e-6) + 1e-9),
                ehvi_x_evals_left=ehvi[p] * evals_left,
                mi_x_evals_left=mi[p] * evals_left,
            ))
    return pd.DataFrame(rows)


FEATURES = ["evals_left", "frac_elapsed", "hv_gain_1", "hv_gain_3", "pareto_size", "pareto_added_3", "stalled_3",
            "cum_mi", "cum_mi_per_eval", "cum_mi_per_jes", "jes_share_so_far", "last_mi", "last_mi_per_obj",
            "mi_trend_3", "last_ehvi", "log_last_ehvi", "ehvi_trend_3", "mi_over_ehvi", "log_mi_over_ehvi",
            "ehvi_x_evals_left", "mi_x_evals_left"]
OUTCOMES = [("d_nlpd", "NLPD change (neg = better)"), ("d_hv", "HV-ratio change"), ("pareto_added", "Pareto pts added")]


def slope(df, y):
    x = df.treat.values
    if len(df) < 20 or x.std() == 0:
        return np.nan
    return np.polyfit(x, df[y].values, 1)[0]


def boot(df, fn, n=300):
    seeds = df.seed.unique()
    groups = {s: g for s, g in df.groupby("seed")}
    vals = []
    for _ in range(n):
        pick = RNG.choice(seeds, len(seeds))
        vals.append(fn(pd.concat([groups[s] for s in pick])))
    vals = np.array(vals)
    return np.nanpercentile(vals, 2.5), np.nanpercentile(vals, 97.5)


def standardize_within_problem(D):
    Z = D.copy()
    for f in FEATURES:
        Z[f] = D.groupby("problem")[f].transform(lambda s: (s - s.mean()) / (s.std() if s.std() > 0 else 1))
    for y, _ in OUTCOMES:
        Z[y] = D.groupby("problem")[y].transform(lambda s: (s - s.mean()) / (s.std() if s.std() > 0 else 1))
    return Z


def tercile_table(D, y):
    lines = []
    for f in FEATURES:
        cells = []
        for fam, g in [("all", D)] + list(D.groupby("family")):
            try:
                b = pd.qcut(g[f].rank(method="first"), 3, labels=["low", "mid", "high"])
            except ValueError:
                cells.append(f"{fam}: n/a")
                continue
            parts = []
            for lab in ["low", "mid", "high"]:
                gg = g[b == lab]
                s = slope(gg, y)
                lo, hi = boot(gg, lambda x: slope(x, y), n=150)
                sig = "*" if (lo > 0 or hi < 0) else " "
                parts.append(f"{s:+.3f}{sig}")
            cells.append(f"{fam}: " + " ".join(parts))
        lines.append(f"  {f:18s} " + " | ".join(cells))
    return lines


def interaction_rank(Z, y):
    """Per feature: y ~ a + b*treat + c*f + d*treat*f (+ problem means removed); rank |d|/boot sd."""
    out = []
    for f in FEATURES:
        def coef(df):
            X = np.c_[np.ones(len(df)), df.treat, df[f], df.treat * df[f]]
            return np.linalg.lstsq(X, df[y].values, rcond=None)[0][3]
        d = coef(Z)
        lo, hi = boot(Z, coef, n=200)
        out.append((f, d, lo, hi))
    out.sort(key=lambda r: -abs(r[1]) / max(1e-9, (r[3] - r[2]) / 3.92))
    return out


def main():
    D = decisions(load_runs())
    D = D.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + [y for y, _ in OUTCOMES])
    print(f"{len(D)} randomized decisions, window {W} iterations, problems: {D.problem.nunique()}, "
          f"seeds: {D.seed.nunique()}; treatment counts {D.treat.value_counts().sort_index().to_dict()}")
    print("\nAverage effect of one more JES point on each outcome (slope, seed-bootstrap 95% CI):")
    for y, lab in OUTCOMES:
        for fam, g in [("all", D)] + list(D.groupby("family")):
            lo, hi = boot(g, lambda x: slope(x, y))
            print(f"  {lab:28s} {fam:10s} {slope(g, y):+.4f} [{lo:+.4f}, {hi:+.4f}]")
    Z = standardize_within_problem(D)
    for y, lab in OUTCOMES:
        print(f"\n=== {lab}: how each feature changes the effect of exploring (pooled, standardized within problem) ===")
        print(f"  {'feature':18s} {'interaction':>11s} {'95% CI':>20s}   (+ means exploring helps the outcome MORE as the feature rises; for NLPD, more negative = helps more)")
        for f, d, lo, hi in interaction_rank(Z, y)[:12]:
            sig = "*" if (lo > 0 or hi < 0) else " "
            print(f"  {f:18s} {d:+11.4f} [{lo:+.4f}, {hi:+.4f}] {sig}")
    for y, lab in OUTCOMES[:2]:
        print(f"\n=== {lab}: effect per JES point within feature terciles (low | mid | high), raw units; * = CI excludes 0 ===")
        print("\n".join(tercile_table(D, y)))
    D.to_csv(REPO / "figures/v2/explore_indicators_decisions.csv", index=False)


if __name__ == "__main__":
    main()
