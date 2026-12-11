"""Search every observable statistic, and combinations of them, for anything that says when an IVR point pays.

Data: every decision in the random-split runs (Random-12/25/50/75 in results/v4 and results/v4_controls, Random-25/50/75
in the stock runs). In these runs the IVR count k of each batch is drawn at random, independent of the campaign's state,
so how the effect of k varies with a feature is an unconfounded, causal question.

Per decision, the transformed outcome z = (y - run mean of y) * (k - E[k]) / Var[k] (E and Var of k per strategy) is an
unbiased estimate of the effect of one more IVR point on outcome y (Athey and Imbens 2016, PNAS 113:7353). A feature f
says when IVR pays exactly when it correlates with z. Features are rank-transformed within each problem and stock level,
and z is standardized and clipped at its 1st and 99th percentiles there, so no problem's scale or outliers dominate.
Under ranks, log, square root and reciprocal of one feature are the same feature (or its sign flip), and log a + log b
ranks like a*b, so the combinations searched are: a*b, a/b, z_a + z_b, z_a - z_b (z_ = standardized), the product of
centered ranks (an interaction), and |rank - 0.5| of each feature (a U shape).

Outcomes: change in true HV ratio, pool NLPD and 90% coverage over the next 1, 3 and 8 iterations and to the end of
the run (end = refit final metrics from final_metrics.csv). Features: everything observable before deciding (columns
written after the batch is evaluated are taken from the previous row), plus per-split EHVI and entropy from
options.csv and distances of the candidate points to the evaluated ones.

Validation: seeds are split in two halves (discovery, confirmation; all strategies of a seed on the same side).
Features are ranked on discovery only; the top ones are tested once on confirmation, Bonferroni over the number
tested. Also: discovery on two problem families and test on the third; a second round that combines the top
round-one composites with every base feature; gradient-boosted trees on all base features as a free-form check; and
for each survivor the value of the rule "IVR-heavy when f is high (or low)" estimated from the random runs by inverse
propensity weighting (later batches still follow the random policy, so this is a one-step deviation).
Leak check: k is random, so no feature should correlate with k itself.

Run: .venv/bin/python analysis/feature_search.py -> figures/v4/feature_search.txt, feature_search.csv, feature_search.png"""
import glob
import os
import warnings
warnings.filterwarnings("ignore")
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
STOCK = REPO.parent / "resource-allocation-stock/results"
OUT = REPO / "figures/v4"
RANDOM = ["Random-12pct-IVR", "Random-25pct-IVR", "Random-50pct-IVR", "Random-75pct-IVR"]
WINDOWS = [1, 3, 8]
TOP = 50          # features per outcome carried from discovery to confirmation
TOP_R2 = 30       # round-one composites combined again with every base feature
rng = np.random.default_rng(0)


def run_dirs():
    for root, level in [(REPO / "results/v4", "none"), (REPO / "results/v4_controls", "none"),
                        (STOCK / "stock_1.0", "1.0"), (STOCK / "stock_1.25", "1.25")]:
        for s in RANDOM:
            for f in glob.glob(str(root / f"*/seed_*/{s}/{s}_convergence.csv")):
                yield f, level, s


FIN = {}
for root in [REPO / "results/v4", REPO / "results/v4_controls", STOCK / "stock_1.0", STOCK / "stock_1.25"]:
    m = pd.read_csv(root / "final_metrics.csv")
    FIN.update({os.path.normpath(r.file.replace("_evaluations", "_convergence")): (r.HV, r.NLPD, r.cov90) for r in m.itertuples()})


def nearest(A, B):
    """Distance from each row of A to the nearest row of B."""
    if len(B) == 0:
        return np.full(len(A), np.nan)
    return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min(1)


def table(f, level, strat):
    c = pd.read_csv(f)
    c = c[c.iteration >= 1].reset_index(drop=True)
    if len(c) < 10 or f not in FIN:
        return None
    o = pd.read_csv(f.replace("_convergence", "_options"))
    ev = pd.read_csv(f.replace("_convergence", "_evaluations"))
    xs = [x for x in ev.columns if x.startswith("x_")]
    n_obj = len([x for x in c.columns if x.startswith("total_uncertainty_obj")])
    prev = c.shift(1)  # logged after the batch was evaluated: use the previous row
    d = pd.DataFrame({"iteration": c.iteration, "k": c.selected_n_exp.astype(float)})
    d["frac_done"] = c.iteration / c.iteration.max()
    d["hv_measured"] = c.total_hypervolume
    for L in (1, 2, 3):
        d[f"hv_gain_lag{L}"] = c.total_hypervolume.diff().shift(L - 1)
        d[f"hv_gain_rel_lag{L}"] = (c.total_hypervolume.diff() / c.total_hypervolume.shift(1)).shift(L - 1)
    for col in ["pareto_size", "best_score", "mean_score", "std_score", "n_clusters_discovered", "budget_remaining", "time_remaining"]:
        if col in c:
            d[col] = prev[col]
    d["front_added_lag1"] = prev.pareto_size.diff()
    d["front_added_lag2"] = prev.pareto_size.diff().shift(1)
    U = c[[f"total_uncertainty_obj{j}" for j in range(n_obj)]]
    d["pool_unc_mean"], d["pool_unc_max"], d["pool_unc_min"] = U.mean(1), U.max(1), U.min(1)
    d["pool_unc_change"] = d.pool_unc_mean.diff()
    for kind in ["ls", "noise"]:
        V = c[[f"menu_{kind}_obj{j}" for j in range(n_obj) if f"menu_{kind}_obj{j}" in c]]
        d[f"{kind}_mean"], d[f"{kind}_max"], d[f"{kind}_min"] = V.mean(1), V.max(1), V.min(1)
        d[f"{kind}_change"] = d[f"{kind}_mean"].diff()
    for col in ["front_spread", "member_total", "pool_var", "loo_cov90", "hit_exploit", "hit_explore"]:
        d[col] = c[f"menu_{col}"]
    d["pool_var_change"] = d.pool_var.diff()
    d["surprise_lag1"] = c.menu_surprise.shift(1)
    d["surprise_lag2"] = c.menu_surprise.shift(2)
    for j in range(3):
        for col in ["p_improve", "member", "var_red", "var_red_front", "var_red_far"]:
            d[f"opt{j}_{col}"] = c[f"menu_opt{j}_{col}"]
    oo = o[~o.is_custom.astype(bool)].groupby(["iteration", "n_exp"])[["full_qehvi", "full_entropy"]].first().unstack()
    for j in range(3):
        d[f"opt{j}_ehvi"] = c.iteration.map(oo[("full_qehvi", j)]) if ("full_qehvi", j) in oo else np.nan
        d[f"opt{j}_entropy"] = c.iteration.map(oo[("full_entropy", j)]) if ("full_entropy", j) in oo else np.nan
    # geometry of the candidates: distance to evaluated points, and between the qEHVI and IVR candidates
    geo = []
    for it in c.iteration:
        H = ev.loc[ev.iteration < it, xs].values
        q = o[(o.iteration == it) & (o.n_exp == 0) & ~o.is_custom.astype(bool)][xs].values
        v = o[(o.iteration == it) & (o.n_exp == 2) & ~o.is_custom.astype(bool)][xs].values
        dq, dv = nearest(q, H), nearest(v, H)
        geo.append((np.nanmean(dq), np.nanmin(dq), np.nanmean(dv), np.nanmax(dv),
                    nearest(q, v).mean() if len(q) and len(v) else np.nan))
    G = np.array(geo, dtype=float)
    for i, n in enumerate(["qehvi_dist_mean", "qehvi_dist_min", "ivr_dist_mean", "ivr_dist_max", "qehvi_ivr_dist"]):
        d[n] = G[:, i]
    st = [x for x in c.columns if x.startswith("stock_") and x != "stock_removed"]
    d["stock_min_frac"] = (c[st] / c[st].iloc[0].replace(0, np.nan)).min(1) if st else 1.0
    d["stock_removed"] = c.stock_removed if "stock_removed" in c else 0.0
    d["k_lag1"], d["k_lag2"] = d.k.shift(1), d.k.shift(2)
    d["share_so_far"] = d.k.shift(1).expanding().mean() / 2
    # outcomes
    hv = c.metric_hv_ratio.values
    nl = c[[f"metric_nlpd_obj{j}" for j in range(n_obj)]].mean(1).values
    cv = c[[f"metric_cov90_obj{j}" for j in range(n_obj)]].mean(1).values
    fh, fn, fc = FIN[f]
    for name, v, fin in [("HV", hv, fh), ("NLPD", nl, fn), ("COV", cv, fc)]:
        for W in WINDOWS:
            d[f"d{name}_{W}"] = pd.Series(v).shift(-W).values - v
        d[f"d{name}_end"] = fin - v
    prob = f.split("/")[-4]
    d["problem"] = f"{prob}|{level}"
    d["family"] = prob.split("-")[0].split("_")[0]
    d["seed"] = int(f.split("seed_")[1].split("/")[0])
    d["run"] = f
    d["strategy"] = strat
    return d


print("loading runs ...", flush=True)
QUICK = "--quick" in sys.argv  # 60 runs, output to the scratch names, to test the code
D = pd.concat([t for t in (table(*a) for a in itertools.islice(run_dirs(), 0, None, 20 if QUICK else 1)) if t is not None], ignore_index=True)
if QUICK:
    OUT = Path("/tmp/claude-1002/s/403556383855/scratchpad")
OUTCOMES = [c for c in D.columns if c[:2] in ("dH", "dN", "dC") and c[1:].split("_")[0] in ("HV", "NLPD", "COV")]
META = ["k", "problem", "family", "seed", "run", "strategy"]
BASE = [c for c in D.columns if c not in META + OUTCOMES]
print(f"{D.run.nunique()} runs, {len(D)} decisions, {len(BASE)} base features, {len(OUTCOMES)} outcomes", flush=True)

# k moments per strategy, and the discovery/confirmation split by seed
mom = D.groupby("strategy").k.agg(["mean", "var"])
D["kc"] = (D.k - D.strategy.map(mom["mean"])) / D.strategy.map(mom["var"])
seeds = np.array(sorted(D.seed.unique()))
disc_seeds = set(rng.permutation(seeds)[: len(seeds) // 2])
D["disc"] = D.seed.isin(disc_seeds)
grp = D.problem.values
gidx = {g: np.where(grp == g)[0] for g in np.unique(grp)}


def by_group_rank(M):
    """Rank-transform each column within each problem/level to (0, 1); NaN stays NaN."""
    R = np.full(M.shape, np.nan, dtype=np.float32)
    for ix in gidx.values():
        sub = pd.DataFrame(M[ix]).rank(pct=True).values
        R[ix] = sub
    return R


def by_group_std(M):
    S = np.full(M.shape, np.nan, dtype=np.float32)
    for ix in gidx.values():
        sub = M[ix]
        mu, sd = np.nanmean(sub, 0), np.nanstd(sub, 0)
        S[ix] = (sub - mu) / np.where(sd > 0, sd, 1)
    return S


def transformed_outcome(y, kc=None):
    y = pd.Series(y)
    z = (y - y.groupby(D.run.values).transform("mean")) * (D.kc if kc is None else kc)
    z = z.values.astype(float)
    for ix in gidx.values():
        v = z[ix]
        lo, hi = np.nanpercentile(v, [1, 99])
        v = np.clip(v, lo, hi)
        z[ix] = (v - np.nanmean(v)) / (np.nanstd(v) or 1)
    return z


Z = {y: transformed_outcome(D[y].values) for y in OUTCOMES}
X = D[BASE].values.astype(float)
X[~np.isfinite(X)] = np.nan
XR, XS = by_group_rank(X), by_group_std(X)
POS = [np.nanmin(X[:, i]) > 0 for i in range(len(BASE))]


def corr_cols(F, z, mask):
    """Correlation of each column of F with z over rows in mask, pooled within problem/level (each group's own means
    removed, so differences between groups or between the two seed halves cannot create a correlation); NaNs skipped."""
    p = F.shape[1]
    cov, vf, vz, n = np.zeros(p), np.zeros(p), np.zeros(p), np.zeros(p)
    for ix in gidx.values():
        ix = ix[mask[ix]]
        if len(ix) < 5:
            continue
        Fg, zg = F[ix].astype(np.float64), z[ix]
        ok = np.isfinite(Fg) & np.isfinite(zg)[:, None]
        cnt = ok.sum(0)
        mf = np.where(ok, Fg, 0).sum(0) / np.maximum(cnt, 1)
        mz = np.where(ok, zg[:, None], 0).sum(0) / np.maximum(cnt, 1)
        df, dz = np.where(ok, Fg - mf, 0), np.where(ok, zg[:, None] - mz, 0)
        cov += (df * dz).sum(0); vf += (df ** 2).sum(0); vz += (dz ** 2).sum(0); n += cnt
    return cov / np.sqrt(np.maximum(vf * vz, 1e-30)), n


def composites(pairs):
    """Yield (names, rank-transformed block) for the pair operations, in blocks."""
    names, cols = [], []
    for i, j in pairs:
        a, b = X[:, i], X[:, j]
        na, nb = BASE[i], BASE[j]
        with np.errstate(all="ignore"):
            cand = [(f"{na} * {nb}", a * b), (f"z({na}) + z({nb})", XS[:, i] + XS[:, j]),
                    (f"z({na}) - z({nb})", XS[:, i] - XS[:, j]),
                    (f"(r({na})-.5)*(r({nb})-.5)", (XR[:, i] - .5) * (XR[:, j] - .5))]
            if POS[j]:
                cand.append((f"{na} / {nb}", a / b))
            if POS[i]:
                cand.append((f"{nb} / {na}", b / a))
        for n, v in cand:
            v = np.where(np.isfinite(v), v, np.nan)
            names.append(n)
            cols.append(v)
        if len(cols) >= 600:
            yield names, by_group_rank(np.column_stack(cols))
            names, cols = [], []
    if cols:
        yield names, by_group_rank(np.column_stack(cols))


def screen(block_iter, mask):
    """Correlation with z on rows in mask, for every outcome, over all blocks."""
    res = []
    for names, R in block_iter:
        for y in OUTCOMES:
            r, n = corr_cols(R - .5, Z[y], mask)
            res.append(pd.DataFrame({"feature": names, "outcome": y, "r": r, "n": n}))
    return pd.concat(res, ignore_index=True)


def singles():
    yield [f"{b}" for b in BASE], XR
    yield [f"|r({b})-.5|" for b in BASE], np.abs(XR - .5)


pk = D.groupby("strategy").k.value_counts(normalize=True)
PROP = np.array([pk.get((s, kk), np.nan) for s, kk in zip(D.strategy, D.k)])


def value_of(fv, y, mask, sign, thr):
    """IPW value of 'k = 2 if sign*f > thr else 0' minus the better constant k (0 or 2), on rows in mask, per run."""
    yy = (D[y] - D.groupby("run")[y].transform("mean")).values
    if y.startswith("dNLPD"):
        yy = -yy  # higher is better
    m = mask & np.isfinite(yy) & np.isfinite(fv) & np.isfinite(PROP)
    runs, k, w = D.run.values[m], D.k.values[m], 1 / PROP[m]
    ipw = lambda target: pd.Series(yy[m] * (k == target) * w).groupby(runs).mean()
    rule = np.where(sign * fv[m] > thr, 2.0, 0.0)
    c0, c2 = ipw(0.0), ipw(2.0)
    diff = ipw(rule) - (c0 if c0.mean() >= c2.mean() else c2)
    return diff.mean(), diff.std() / np.sqrt(diff.count())


lines = [__doc__.split("\n")[0], "",
         f"{D.run.nunique()} runs, {len(D)} decisions, {len(BASE)} base features; discovery seeds {len(disc_seeds)}, "
         f"confirmation seeds {len(seeds) - len(disc_seeds)}.", ""]
kz = (D.k - D.strategy.map(mom["mean"])).values
rk, _ = corr_cols(XR - .5, kz, np.ones(len(D), bool))
worst = np.argsort(-np.abs(np.nan_to_num(rk)))[:3]
lines += ["Leak check, |corr(feature, k)| (k is random, so this should be noise, about 0.005): largest "
          + ", ".join(f"{BASE[i]} {rk[i]:+.3f}" for i in worst), ""]

print("building round-one features ...", flush=True)
pairs = list(itertools.combinations(range(len(BASE)), 2))
BLOCKS = list(singles()) + list(composites(pairs))
WHERE = {n: (b, j) for b, (names, _) in enumerate(BLOCKS) for j, n in enumerate(names)}
fval = lambda name: BLOCKS[WHERE[name][0]][1][:, WHERE[name][1]]
disc, conf = D.disc.values, ~D.disc.values
print(f"  {len(WHERE)} features; screening ...", flush=True)
S1 = screen(BLOCKS, disc).merge(screen(BLOCKS, conf), on=["feature", "outcome"], suffixes=("_disc", "_conf"))
NT = TOP * len(OUTCOMES)

# null: the same screen with k shuffled within strategy, so any feature-effect link is broken
print("null screen ...", flush=True)
kc_perm = D.groupby("strategy").kc.transform(lambda v: v.sample(frac=1, random_state=1).values).values
Z_true = Z
Z = {y: transformed_outcome(D[y].values, kc_perm) for y in OUTCOMES}
S0 = screen(BLOCKS, disc)
Z = Z_true
NULL_MAX = S0.assign(a=S0.r.abs()).groupby("outcome").a.max()


def confirm(S, label):
    rows = []
    for y, g in S.groupby("outcome"):
        top = g.reindex(g.r_disc.abs().sort_values(ascending=False).index).head(TOP).copy()
        top["p_conf"] = 2 * stats.norm.sf(top.r_conf.abs() * np.sqrt((top.n_conf - 3).clip(lower=1)))
        top["survives"] = (np.sign(top.r_conf) == np.sign(top.r_disc)) & (top.p_conf < 0.05 / NT)
        top["round"] = label
        rows.append(top)
    return pd.concat(rows, ignore_index=True)


C1 = confirm(S1, "round 1")

print("round two ...", flush=True)
best_r1 = S1.assign(a=S1.r_disc.abs()).sort_values("a", ascending=False).drop_duplicates("feature").head(TOP_R2).feature.tolist()
names2, cols2 = [], []
for fname in best_r1:
    fv = fval(fname)
    fs = by_group_std(fv[:, None])[:, 0]
    for i, b in enumerate(BASE):
        if b == fname:
            continue
        for n, v in [(f"[{fname}] * {b}", (fv - .5) * (XR[:, i] - .5)), (f"z[{fname}] + z({b})", fs + XS[:, i]),
                     (f"z[{fname}] - z({b})", fs - XS[:, i])]:
            names2.append(n)
            cols2.append(v)
B2 = [(names2, by_group_rank(np.column_stack(cols2)))]
del cols2
S2 = screen(B2, disc).merge(screen(B2, conf), on=["feature", "outcome"], suffixes=("_disc", "_conf"))
C2 = confirm(S2, "round 2")
WHERE2 = {n: j for j, n in enumerate(names2)}

print("transfer ...", flush=True)
T = []
for held in sorted(D.family.unique()):
    m_tr, m_te = (D.family != held).values, (D.family == held).values
    St = screen(BLOCKS, m_tr).merge(screen(BLOCKS, m_te), on=["feature", "outcome"], suffixes=("_tr", "_te"))
    for y, g in St.groupby("outcome"):
        top = g.reindex(g.r_tr.abs().sort_values(ascending=False).index).head(10).copy()
        top["p_te"] = 2 * stats.norm.sf(top.r_te.abs() * np.sqrt((top.n_te - 3).clip(lower=1)))
        top["survives"] = (np.sign(top.r_te) == np.sign(top.r_tr)) & (top.p_te < 0.05 / (10 * len(OUTCOMES)))
        top["held_out"] = held
        T.append(top)
T = pd.concat(T, ignore_index=True)

print("trees ...", flush=True)
import xgboost as xgb
TR = []
for y in OUTCOMES:
    m_tr, m_te = disc & np.isfinite(Z[y]), conf & np.isfinite(Z[y])
    mdl = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.03, subsample=0.7, colsample_bytree=0.7,
                           min_child_weight=50, n_jobs=4, verbosity=0)
    mdl.fit(XR[m_tr], Z[y][m_tr])
    pred = mdl.predict(XR[m_te])
    rc = stats.pearsonr(pred, Z[y][m_te])
    imp = pd.Series(mdl.feature_importances_, index=BASE).sort_values(ascending=False).head(4)
    TR.append(f"  {y:10s} corr(prediction, z) on confirmation {rc[0]:+.3f} (p {rc[1]:.2g}); top features "
              + ", ".join(f"{k} {v:.2f}" for k, v in imp.items()))

C = pd.concat([C1, C2], ignore_index=True)
surv = C[C.survives].copy()
gains = []
for r in surv.itertuples():
    fv = fval(r.feature) if r.feature in WHERE else B2[0][1][:, WHERE2[r.feature]]
    sign = np.sign(r.r_disc) * (-1 if r.outcome.startswith("dNLPD") else 1)
    gains.append(value_of(fv, r.outcome, conf, sign, np.nanmedian(sign * fv[disc])))
surv["rule_gain"] = [g[0] for g in gains]
surv["rule_gain_se"] = [g[1] for g in gains]

# report
S1.to_csv(OUT / "feature_search.csv", index=False)
lines.append(f"Round one: {len(WHERE)} features (singles, U-shapes, pair combinations) x {len(OUTCOMES)} outcomes "
             f"screened on discovery; top {TOP} per outcome tested on confirmation (Bonferroni over {TOP * len(OUTCOMES)}).")
lines.append(f"Round two: {len(names2)} combinations of the top {TOP_R2} round-one features with every base feature.")
lines.append("")
lines.append("Largest |r| on discovery per outcome, and how it replicates (r is the correlation with the per-decision")
lines.append("effect of one more IVR point; |r| of about 0.01 is noise at these sizes):")
for y, g in C1.groupby("outcome"):
    a = S1[S1.outcome == y]
    rep = np.corrcoef(a.r_disc.fillna(0), a.r_conf.fillna(0))[0, 1]
    lines.append(f"  {y:10s} top disc |r| {g.r_disc.abs().max():.3f} (shuffled-k null {NULL_MAX[y]:.3f}), its conf r {g.r_conf.iloc[0]:+.3f}; "
                 f"{int(g.survives.sum())}/{len(g)} survive; corr(disc r, conf r) over all {len(a)} features {rep:+.2f}")
lines += ["", f"Survivors ({len(surv)}):"]
if len(surv):
    for r in surv.sort_values("p_conf").itertuples():
        lines.append(f"  {r.outcome:10s} {r.feature:70s} r disc {r.r_disc:+.3f} conf {r.r_conf:+.3f} (p {r.p_conf:.1g})  "
                     f"rule gain {r.rule_gain:+.4f} +- {r.rule_gain_se:.4f}")
else:
    lines.append("  none")
lines += ["", "Transfer (discover on two families, test on the third; top 10 per outcome, Bonferroni over 10 x outcomes):"]
for h, g in T.groupby("held_out"):
    s = g[g.survives]
    lines.append(f"  held out {h}: {len(s)} of {len(g)} survive" + ("" if s.empty else ": " + "; ".join(
        f"{r.outcome} {r.feature} ({r.r_tr:+.3f} -> {r.r_te:+.3f})" for r in s.itertuples())))
lines += ["", "Gradient-boosted trees on all base features (any nonlinear function of them):", *TR]
(OUT / "feature_search.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# discovery vs confirmation correlation of every round-one feature (a cloud along the diagonal means real signal)
fig, ax = plt.subplots(3, 4, figsize=(15, 10))
for a, y in zip(ax.flat, OUTCOMES):
    g = S1[S1.outcome == y]
    a.scatter(g.r_disc, g.r_conf, s=1, alpha=0.2)
    lim = np.nanmax(np.abs(np.r_[g.r_disc, g.r_conf]))
    a.plot([-lim, lim], [-lim, lim], "k--", lw=0.7)
    a.set(title=y, xlabel="r on discovery seeds", ylabel="r on confirmation seeds")
fig.tight_layout()
fig.savefig(OUT / "feature_search.png", dpi=110)
