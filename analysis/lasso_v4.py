"""Which campaign-observable features, if any, say when an IVR point pays? LASSO on the v4 random-share runs.

Data: every decision in Random-25/50/75 runs (the IVR count k_t is random, so its effect is unconfounded).
Features at decision t (all observable before deciding; standardized within problem):
  the signal_v4 signals at t, t-1 and t-2; the measured HV gain and front points added in each of the last 3
  batches; the IVR counts of the last 2 batches; Rule-Based's stall flag (last two all-qEHVI batches added no
  front points); the share of IVR points so far.
Outcomes: change in HV ratio and in pool NLPD over the next 3 and 8 iterations, and to the end of the run.
Model: outcome ~ k + k x features + features, everything demeaned within run (run fixed effects), fitted by
LASSO with the penalty chosen by 5-fold cross-validation grouped by run. A feature tells the agent something
only if its k x feature term survives. We also report the out-of-run R^2 gained by the k x feature terms over a
model with k alone, which is the honest measure of how much a policy could exploit them.
Writes figures/v4/lasso_v4.txt."""
import glob
import sys
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_predict

PROBLEMS = ["Magnets-MAIN", "Magnets-BUDGET", "Magnets-DUAL", "SYN-PEAKS_MAIN", "MP-D_MAIN", "MP-D_BUDGET", "MP-D_DUAL"]
RANDOM = ["Random-25pct-IVR", "Random-50pct-IVR", "Random-75pct-IVR"]
WINDOWS = [3, 8]


def decisions(f):
    c = pd.read_csv(f)
    c = c[c.iteration >= 1].reset_index(drop=True)
    unc = c.filter(like="total_uncertainty_obj").mean(axis=1)
    d = pd.DataFrame({
        "iteration": c.iteration, "k": c.selected_n_exp,
        "pool_unc": unc, "loo_cov90": c.menu_loo_cov90, "surprise_prev": c.menu_surprise.shift(1),
        "vr_gain": np.log(c.menu_opt2_var_red.clip(lower=1e-12) / c.menu_opt0_var_red.clip(lower=1e-12)),
        "p_improve": c.menu_opt0_p_improve, "pareto_size": c.pareto_size,
        "noise": c.filter(like="menu_noise_obj").mean(axis=1), "lengthscale": c.filter(like="menu_ls_obj").mean(axis=1),
        "hit_explore": c.menu_hit_explore, "hit_exploit": c.menu_hit_exploit,
    })
    hv = c.metric_hv_ratio.values
    nl = c.filter(regex=r"^metric_nlpd_obj\d$").mean(axis=1).values
    for W in WINDOWS:
        d[f"dHV_{W}"] = pd.Series(hv).shift(-W) - hv
        d[f"dNLPD_{W}"] = pd.Series(nl).shift(-W) - nl
    return d



BASE = ["iteration", "loo_cov90", "surprise_prev", "vr_gain", "p_improve", "pareto_size", "noise", "lengthscale",
        "hit_explore", "hit_exploit"]


def run_table(f):
    c = pd.read_csv(f); c = c[c.iteration >= 1].reset_index(drop=True)
    d = decisions(f)
    gain = c.hypervolume_improvement if "hypervolume_improvement" in c else c.total_hypervolume.diff()
    added = c.pareto_size.diff()
    for L in (1, 2):
        for s in BASE[1:]:
            d[f"{s}_lag{L}"] = d[s].shift(L)
        d[f"k_lag{L}"] = d.k.shift(L)
    for L in (1, 2, 3):
        d[f"hv_gain_lag{L}"] = gain.shift(L).values
        d[f"front_added_lag{L}"] = added.shift(L).values
    stall = ((d.k.shift(1) == 0) & (d.k.shift(2) == 0) & (added.shift(1) <= 0) & (added.shift(2) <= 0)).astype(float)
    d["rule_stall"] = stall.values
    d["share_so_far"] = d.k.shift(1).expanding().mean().values
    hv = c.metric_hv_ratio.values; nl = c.filter(regex=r"^metric_nlpd_obj\d$").mean(axis=1).values
    d["dHV_end"] = hv[-1] - hv; d["dNLPD_end"] = nl[-1] - nl
    d["run"] = f
    return d


out = []
for p in PROBLEMS:
    D = pd.concat([run_table(f) for s in RANDOM for f in glob.glob(f"results/v4/{p}/seed_*/{s}/{s}_convergence.csv")])
    feats = [c for c in D.columns if c not in ("k", "run", "pool_unc") and not c.startswith(("dHV", "dNLPD"))]
    for y in ["dHV_3", "dHV_8", "dHV_end", "dNLPD_3", "dNLPD_8", "dNLPD_end"]:
        S = D.dropna(subset=feats + [y]).copy()
        F = (S[feats] - S[feats].mean()) / S[feats].std().replace(0, 1)
        k = S.k - S.k.mean()
        X = pd.concat([k.rename("k"), F, F.mul(k, axis=0).add_prefix("k*")], axis=1)
        X = X - X.groupby(S.run.values).transform("mean")
        Y = S[y] - S.groupby("run")[y].transform("mean")
        g = S.run.values; cv = list(GroupKFold(5).split(X, Y, g))
        las = LassoCV(cv=cv, n_alphas=40, max_iter=20000).fit(X, Y)
        kept = {n: c for n, c in zip(X.columns, las.coef_) if n.startswith("k*") and abs(c) > 1e-9}
        r2 = lambda cols: 1 - np.mean((Y - cross_val_predict(LinearRegression(), X[cols], Y, cv=cv)) ** 2) / np.var(Y)
        base_cols = ["k"] + list(F.columns)
        gain = r2(base_cols + [c for c in kept]) - r2(base_cols) if kept else 0.0
        top = sorted(kept.items(), key=lambda t: -abs(t[1]))[:5]
        out.append(f"{p:15s} {y:9s} n={len(S):5d} kept k*feature terms: {len(kept):2d}  out-of-run R2 gain from them: {gain:+.4f}  "
                   + ", ".join(f"{n[2:]} {c:+.4f}" for n, c in top))
        print(out[-1], flush=True)
Path("figures/v4/lasso_v4.txt").write_text(__doc__ + "\n" + "\n".join(out) + "\n")
