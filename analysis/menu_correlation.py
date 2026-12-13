"""Do the per-iteration menu quantities connect to the allocation decisions, on results/v3?

Three tests, every problem, magnets first:
  1. In Random runs (IVR count at t is a coin flip), the change of each state quantity from t to t+1
     regressed on the IVR count at t: which quantities a decision moves.
  2. Same runs: change of each oracle metric over the next H iterations ~ IVR count + quantity + interaction.
     A real interaction means the quantity says when IVR pays; it is a signal a controller could use.
  3. All runs: final metric ~ campaign-mean quantity, holding IVR share (partial correlation), across
     runs and within strategy.
Writes figures/v3/menu_{effects,interactions,predictors}.csv and prints a readout.
"""

import glob
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore")
REPO = Path(__file__).resolve().parents[1]
PROBLEMS = ["Magnets-MAIN", "Magnets-BUDGET", "Magnets-DUAL", "MP-D_MAIN", "MP-D_BUDGET", "MP-D_DUAL", "SYN-PEAKS_MAIN"]
RANDOM = ["Random-25pct-IVR", "Random-50pct-IVR", "Random-75pct-IVR"]
H = int(sys.argv[1]) if len(sys.argv) > 1 else 5
STATE = ["pool_var", "front_spread", "member_total", "ls", "noise", "loo_cov90", "hit_exploit", "hit_explore",
         "surprise", "var_red_gap", "opt0_p_improve", "opt0_member"]
CHOSEN = ["mi_sel", "ehvi_sel"]  # properties of the batch picked at t, not of the state
METRICS = ["hv", "infhv", "front", "nlpd", "cov90"]


def load():
    rows = []
    for f in glob.glob(str(REPO / "results/v3/*/seed_*/*/*_convergence.csv")):
        d = pd.read_csv(f)
        d = d[d.iteration > 0].copy()

        def m(p):
            return d[[c for c in d.columns if re.fullmatch(p, c)]].mean(axis=1)
        q = pd.DataFrame({"problem": f.split("/")[-4], "seed": f.split("/")[-3], "strategy": f.split("/")[-2],
                          "t": d.iteration, "n_exp": d.selected_n_exp.fillna(0),
                          "hv": d.metric_hv_ratio, "infhv": d.metric_inferred_hv_ratio, "front": m(r"metric_nlpd_front_obj\d"),
                          "nlpd": m(r"metric_nlpd_obj\d"), "cov90": m(r"metric_cov90_obj\d"),
                          "pool_var": d.menu_pool_var, "front_spread": d.menu_front_spread, "member_total": d.menu_member_total,
                          "ls": np.log(m(r"menu_ls_obj\d")), "noise": np.log(m(r"menu_noise_obj\d")), "loo_cov90": d.menu_loo_cov90,
                          "hit_exploit": d.menu_hit_exploit, "hit_explore": d.menu_hit_explore, "surprise": d.menu_surprise,
                          "var_red_gap": d.menu_opt2_var_red - d.menu_opt0_var_red, "opt0_p_improve": d.menu_opt0_p_improve,
                          "opt0_member": d.menu_opt0_member, "mi_sel": d.information_gain, "ehvi_sel": d.hypervolume_improvement})
        q["run"] = q.problem + "/" + q.seed + "/" + q.strategy
        rows.append(q)
    return pd.concat(rows, ignore_index=True)


def ols_cluster(y, X, groups):
    """OLS coefficients with cluster-robust (CR1) standard errors."""
    X = np.column_stack([np.ones(len(y)), X])
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X, groups = y[ok], X[ok], groups[ok]
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    meat = np.zeros_like(XtX_inv)
    for g in np.unique(groups):
        Xg, eg = X[groups == g], e[groups == g]
        s = Xg.T @ eg
        meat += np.outer(s, s)
    G = len(np.unique(groups))
    V = XtX_inv @ meat @ XtX_inv * G / (G - 1)
    return b, np.sqrt(np.diag(V)), int(ok.sum())


def shift(df, col, k):
    return df.groupby("run")[col].shift(-k)


def effects(D):
    out = []
    R = D[D.strategy.isin(RANDOM)].copy()
    strat = pd.get_dummies(R.strategy, drop_first=True).to_numpy(float)
    for p in PROBLEMS:
        m = (R.problem == p).to_numpy()
        if not m.any():
            continue
        for q in STATE:
            if q == "surprise":
                y = R[q].to_numpy()           # already a property of the batch chosen at t
                X = np.column_stack([R.n_exp, R.t, strat])
            else:
                y = (shift(R, q, 1) - R[q]).to_numpy()
                X = np.column_stack([R.n_exp, R[q], R.t, strat])
            b, se, n = ols_cluster(y[m], X[m], R.run.to_numpy()[m])
            sd = np.nanstd(R.loc[m, q])
            out.append(dict(problem=p, quantity=q, effect_per_ivr_point=b[1], se=se[1], t=b[1] / se[1], effect_in_sd=b[1] / sd, n=n))
    return pd.DataFrame(out)


def interactions(D):
    out = []
    R = D[D.strategy.isin(RANDOM)].copy()
    strat = pd.get_dummies(R.strategy, drop_first=True).to_numpy(float)
    for p in PROBLEMS:
        m = (R.problem == p).to_numpy()
        if not m.any():
            continue
        for met in METRICS:
            dy = (shift(R, met, H) - R[met]).to_numpy()
            for q in STATE:
                z = R[q].to_numpy()
                z = (z - np.nanmean(z[m])) / np.nanstd(z[m])
                X = np.column_stack([R.n_exp, z, R.n_exp * z, R[met], R.t, strat])
                b, se, n = ols_cluster(dy[m], X[m], R.run.to_numpy()[m])
                out.append(dict(problem=p, metric=met, quantity=q, ivr_main=b[1], ivr_main_t=b[1] / se[1],
                                interaction=b[3], interaction_t=b[3] / se[3], n=n))
    return pd.DataFrame(out)


def predictors(D):
    out = []
    g = D.groupby("run")
    per = g[STATE + CHOSEN].mean()
    per["early_pool_var"] = D[D.t <= 10].groupby("run")["pool_var"].mean()
    per["early_surprise"] = D[D.t <= 10].groupby("run")["surprise"].mean()
    per["ivr_share"] = g.n_exp.mean() / 2
    fin = g[METRICS].last()
    per["problem"], per["strategy"], per["seed"] = g.problem.first(), g.strategy.first(), g.seed.first()
    for p in PROBLEMS:
        P = per[per.problem == p]
        if P.empty:
            continue
        for met in METRICS:
            for q in STATE + CHOSEN + ["early_pool_var", "early_surprise"]:
                for scope in ("across_runs", "within_strategy"):
                    if scope == "across_runs":
                        x, y, s = P[q].to_numpy(float), fin.loc[P.index, met].to_numpy(float), P.ivr_share.to_numpy(float)
                    else:
                        x, y, s = _demean(P, q, fin.loc[P.index, met], met)
                    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(s)
                    if ok.sum() < 10:
                        continue
                    r = _partial(x[ok], y[ok], s[ok])
                    out.append(dict(problem=p, metric=met, quantity=q, scope=scope, partial_r=r, n=int(ok.sum())))
    return pd.DataFrame(out)


def _demean(P, q, yser, met):
    T = pd.DataFrame({"x": P[q].to_numpy(float), "y": yser.to_numpy(float), "s": P.ivr_share.to_numpy(float), "strategy": P.strategy.to_numpy()})
    T["seed"] = P.seed.to_numpy()
    for c in ("x", "y", "s"):
        T[c] = T[c] - T.groupby("strategy")[c].transform("mean")
        T[c] = T[c] - T.groupby("seed")[c].transform("mean")
    return T.x.to_numpy(), T.y.to_numpy(), T.s.to_numpy()


def _partial(x, y, s):
    S = np.column_stack([np.ones(len(s)), s])
    rx = x - S @ np.linalg.lstsq(S, x, rcond=None)[0]
    ry = y - S @ np.linalg.lstsq(S, y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1]) if rx.std() > 0 and ry.std() > 0 else np.nan


def main():
    D = load()
    out = REPO / "figures/v3"
    E, I, P = effects(D), interactions(D), predictors(D)
    E.to_csv(out / "menu_effects.csv", index=False)
    I.to_csv(out / f"menu_interactions_h{H}.csv", index=False)
    P.to_csv(out / "menu_predictors.csv", index=False)
    for p in PROBLEMS:
        if p not in E.problem.values:
            continue
        print(f"\n=== {p} ===")
        print(f"1. Effect of one IVR point at t on each quantity (Random runs; |t|>=2.6 marked *)")
        for _, r in E[E.problem == p].iterrows():
            print(f"   {r.quantity:15s} {r.effect_per_ivr_point:+9.4f} ({r.effect_in_sd:+.2f} sd)  t={r.t:+5.1f} {'*' if abs(r.t) >= 2.6 else ''}")
        print(f"2. Does the quantity at t change what IVR does to the metric over the next {H} iterations? (interaction t-stats; |t|>=2.6 marked *)")
        sub = I[I.problem == p].pivot(index="quantity", columns="metric", values="interaction_t").reindex(STATE)[METRICS]
        main_ = I[(I.problem == p)].groupby("metric").ivr_main_t.median().reindex(METRICS)
        print("   " + "quantity".ljust(15) + "".join(f"{m:>9s}" for m in METRICS))
        print("   " + "(IVR main t)".ljust(15) + "".join(f"{v:+9.1f}" for v in main_))
        for q, row in sub.iterrows():
            print("   " + q.ljust(15) + "".join(f"{v:+8.1f}{'*' if abs(v) >= 2.6 else ' '}" for v in row))
        print(f"3. Partial correlation of final metric with campaign-mean quantity, holding IVR share (|r|>=0.3 marked *)")
        for scope in ("across_runs", "within_strategy"):
            sub = P[(P.problem == p) & (P.scope == scope)].pivot(index="quantity", columns="metric", values="partial_r")[METRICS]
            print(f"   [{scope}, strategy and seed effects removed]".ljust(18) if scope == "within_strategy" else f"   [{scope}]".ljust(18) + "".join(f"{m:>9s}" for m in METRICS))
            for q, row in sub.iterrows():
                print("   " + q.ljust(15) + "".join(f"{v:+8.2f}{'*' if abs(v) >= 0.3 else ' '}" for v in row))


if __name__ == "__main__":
    main()
