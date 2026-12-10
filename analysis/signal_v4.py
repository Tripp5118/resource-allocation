"""Was there a signal an agent could have acted on? Test on the v4 Random-25/50/75 runs.

In those runs the number of IVR points in each batch (0, 1 or 2) is drawn at random, so the effect of exploring
at iteration t on what happens next is estimated without bias, and so is how that effect changes with anything
the agent could see before deciding. For each decision:
  outcome = change in HV ratio, or in pool NLPD (lower is better), from just before batch t to W iterations later
  model   = outcome ~ k_t + k_t x signal_t + signal_t + run fixed effects, standard errors clustered by run
(k_t = IVR points in batch t; later batches are random too, so they only add noise). A signal is useful if the
k x signal term is clearly non-zero: then the payoff of exploring depends on it, and a policy reading it could
do better than a fixed mix. Signals are standardized within problem, so coefficients compare across signals.

Signals, all observable before decision t (from the convergence log; nothing scored by the oracle):
  iteration, pool_unc (mean GP pool uncertainty), loo_cov90 (leave-one-out 90% coverage), surprise_prev
  (NLPD of the last batch under the GP that chose it), vr_gain (log of all-IVR over all-qEHVI variance
  reduction), p_improve (all-qEHVI option's probability of improving the front), pareto_size, noise (mean fitted
  GP noise), lengthscale (mean fitted lengthscale), hit_explore / hit_exploit (logged share of past IVR / qEHVI
  points on the measured front).
Writes figures/v4/signal_v4.csv and prints the strongest interactions per problem.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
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


def ols_cluster(y, X, groups):
    """OLS with run-clustered standard errors; X already includes the run dummies."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in np.unique(groups):
        s = X[groups == g].T @ r[groups == g]
        meat += np.outer(s, s)
    G, n, p = len(np.unique(groups)), len(y), X.shape[1]
    V = XtX_inv @ meat @ XtX_inv * G / (G - 1) * (n - 1) / (n - p)
    return beta, np.sqrt(np.diag(V))


SIGNALS = ["iteration", "pool_unc", "loo_cov90", "surprise_prev", "vr_gain", "p_improve", "pareto_size", "noise",
           "lengthscale", "hit_explore", "hit_exploit"]

rows = []
for prob in PROBLEMS:
    D = []
    for s in RANDOM:
        for f in sorted(glob.glob(str(REPO / f"results/v4/{prob}/seed_*/{s}/{s}_convergence.csv"))):
            d = decisions(f)
            d["run"] = f"{s}/{f.split('/')[-3]}"
            D.append(d)
    if not D:
        continue
    D = pd.concat(D, ignore_index=True)
    for out in [f"dHV_{W}" for W in WINDOWS] + [f"dNLPD_{W}" for W in WINDOWS]:
        for sig in SIGNALS:
            x = D[["k", sig, out, "run"]].replace([np.inf, -np.inf], np.nan).dropna()
            if x[sig].std() == 0 or len(x) < 200:
                continue
            z = (x[sig] - x[sig].mean()) / x[sig].std()
            k = x.k - x.k.mean()
            dummies = pd.get_dummies(x.run, drop_first=False).values.astype(float)
            X = np.column_stack([k, k * z, z, dummies])
            beta, se = ols_cluster(x[out].values, X, x.run.values)
            rows.append(dict(problem=prob, outcome=out, signal=sig, n=len(x), runs=x.run.nunique(),
                             effect_per_ivr=beta[0], se_effect=se[0], interaction=beta[1], se_inter=se[1],
                             t_inter=beta[1] / se[1]))
R = pd.DataFrame(rows)
out = REPO / "figures/v4"
out.mkdir(parents=True, exist_ok=True)
R.to_csv(out / "signal_v4.csv", index=False)
pd.set_option("display.width", 200)
n_tests = len(R)
print(f"{n_tests} tests; |t| > 3.5 survives a Bonferroni-style correction at about 5% over this many.")
for prob, g in R.groupby("problem", sort=False):
    print(f"\n=== {prob}  (runs {g.runs.max()}, decisions {g.n.max()})")
    base = g[g.signal == "iteration"].set_index("outcome")[["effect_per_ivr", "se_effect"]]
    print("  average effect of one more IVR point in a batch:",
          "; ".join(f"{o} {r.effect_per_ivr:+.4f} (se {r.se_effect:.4f})" for o, r in base.iterrows()))
    top = g.reindex(g.t_inter.abs().sort_values(ascending=False).index).head(6)
    print("  strongest signal x exploring interactions (per 1 sd of the signal, per IVR point):")
    print("    " + top[["outcome", "signal", "interaction", "se_inter", "t_inter"]].round(4).to_string(index=False).replace("\n", "\n    "))
