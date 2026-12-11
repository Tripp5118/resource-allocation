"""Wider version of feature_search.py, plus planted signals to check that the search finds real ones.

Same data, outcomes and validation as feature_search.py (random-split runs; per-decision transformed outcome
z = (y - run mean) * (k - E[k]) / Var[k]; discovery and confirmation seed halves; leave-one-family-out transfer;
shuffled-k null). What is added:

History of every base feature, per run: value two iterations back, first and second difference, change over the last
4 iterations divided by 4, running mean, distance from the running mean, exponentially weighted mean (alpha 0.3), and
distance from the median of that feature at the same iteration over all runs of the same problem and stock level.

Combinations of every pair of (base + history) features: a*b, a/b (b > 0), z(a) +- z(b), z(log a) +- z(log b)
(a, b > 0), and the product of centered ranks. Round two combines the top round-one features again with every
feature (three-way combinations). Everything is screened on the GPU in blocks, so no feature table is kept.

Planted signals: copies of three real outcomes with a known crossover effect added, y' = y + beta * k * s, s = +1
where f is above its median and -1 below (for NLPD the sign is flipped): IVR helps where f is high and hurts where it is
low, so no fixed share gains from the plant and only a rule that reads f does. beta = c * (within-problem sd of y), c from 0.01 to 0.16.
f is one of five forms: a single feature, a ratio, a rank interaction, a history feature, and a three-way combination
that only round two can reach. Each planted outcome goes through the identical search; the report says whether the
search found f (or a feature that ranks rows like it), and what the rule built on the top survivor gains next to
the rule built on f itself.

Run: .venv/bin/python analysis/feature_search_wide.py [--quick]
  -> figures/v4/feature_search_wide.txt, feature_search_wide.png"""
import itertools
import sys
import time
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
QUICK = "--quick" in sys.argv
SCR = Path("/tmp/claude-1002/s/403556383855/scratchpad")
OUT = SCR if QUICK else REPO / "figures/v4"
CACHE = SCR / ("fs_D_quick.pkl" if QUICK else "fs_D.pkl")
TOP, TOP_SEED = 50, 10
BLOCK = 2048
dev = torch.device("cuda")
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)

# per-decision tables: the loader of feature_search.py (only the part before it starts running)
if CACHE.exists():
    D = pd.read_pickle(CACHE)
else:
    ns = {"__file__": str(REPO / "analysis/feature_search.py")}
    exec((REPO / "analysis/feature_search.py").read_text().split('print("loading runs')[0], ns)
    D = pd.concat([t for t in (ns["table"](*a) for a in itertools.islice(ns["run_dirs"](), 0, None, 10 if QUICK else 1))
                   if t is not None], ignore_index=True)
    D.to_pickle(CACHE)
OUTCOMES = [c for c in D.columns if c[:2] in ("dH", "dN", "dC") and c[1:].split("_")[0] in ("HV", "NLPD", "COV")]
META = ["k", "problem", "family", "seed", "run", "strategy"]
BASE0 = [c for c in D.columns if c not in META + OUTCOMES]
log(f"{D.run.nunique()} runs, {len(D)} decisions, {len(BASE0)} base features")

# ---- history features
SKIP = {"iteration", "frac_done", "k_lag1", "k_lag2", "share_so_far", "hv_gain_lag2", "hv_gain_lag3",
        "hv_gain_rel_lag2", "hv_gain_rel_lag3", "front_added_lag2", "surprise_lag2"}
new = {}
for b in BASE0:
    if b in SKIP:
        continue
    s = D[b].astype(float)
    gs = s.groupby(D.run, sort=False)
    d1 = gs.diff()
    rm = s.fillna(0).groupby(D.run, sort=False).cumsum() / s.notna().astype(float).groupby(D.run, sort=False).cumsum().replace(0, np.nan)
    new[f"{b}~lag2"] = gs.shift(2)
    new[f"{b}~d1"] = d1
    new[f"{b}~d2"] = d1.groupby(D.run, sort=False).diff()
    new[f"{b}~slope4"] = gs.diff(4) / 4
    new[f"{b}~runmean"] = rm
    new[f"{b}~vs_runmean"] = s - rm
    new[f"{b}~ewm"] = gs.transform(lambda v: v.ewm(alpha=0.3, ignore_na=True).mean())
    new[f"{b}~vs_typical"] = s - s.groupby([D.problem, D.iteration]).transform("median")
D = pd.concat([D, pd.DataFrame(new)], axis=1)
BASE = BASE0 + list(new)
p = len(BASE)
log(f"{p} base + history features")

# ---- split, k moments, propensities
rng = np.random.default_rng(0)
mom = D.groupby("strategy").k.agg(["mean", "var"])
D["kc"] = (D.k - D.strategy.map(mom["mean"])) / D.strategy.map(mom["var"])
seeds = np.array(sorted(D.seed.unique()))
D["disc"] = D.seed.isin(set(rng.permutation(seeds)[: len(seeds) // 2]))
disc, conf = D.disc.values, ~D.disc.values
pk = D.groupby("strategy").k.value_counts(normalize=True)
PROP = np.array([pk.get((s, kk), np.nan) for s, kk in zip(D.strategy, D.k)])
gid = pd.factorize(D.problem)[0]
GIDX = [torch.tensor(np.where(gid == g)[0], device=dev) for g in range(gid.max() + 1)]

# ---- GPU feature algebra
X = D[BASE].to_numpy(float)
X[~np.isfinite(X)] = np.nan
Xt = torch.tensor(X, dtype=torch.float32, device=dev)


def gstd(F):
    out = torch.full_like(F, float("nan"))
    for ix in GIDX:
        f = F[ix]
        m = torch.nanmean(f, 0)
        sd = torch.sqrt(torch.nanmean((f - m) ** 2, 0))
        out[ix] = (f - m) / torch.where(sd > 0, sd, torch.ones_like(sd))
    return out


def grank(F):
    """Average rank within problem/level, centered to (-.5, .5); NaN and inf -> 0 (contribute nothing)."""
    F = torch.where(torch.isfinite(F), F, torch.nan)
    R = torch.zeros_like(F)
    for ix in GIDX:
        f = F[ix].T.contiguous()
        nan = torch.isnan(f)
        f = torch.where(nan, torch.inf, f)
        srt = f.sort(dim=1).values
        lo = torch.searchsorted(srt, f, right=False).float()
        hi = torch.searchsorted(srt, f, right=True).float()
        c = (~nan).sum(1, keepdim=True).float().clamp(min=1)
        R[ix] = torch.where(nan, 0.0, (lo + hi + 1) / 2 / c - 0.5).T
    return R


POS = (torch.nan_to_num(Xt, nan=float("inf")).min(0).values > 0).cpu().numpy()
XSt, XRt = gstd(Xt), grank(Xt)
XLt = gstd(torch.where(torch.tensor(POS, device=dev)[None, :], torch.log(Xt.clamp(min=1e-30)), torch.nan))
OPS = ["rank", "u", "mul", "div", "zsum", "zdiff", "lzsum", "lzdiff", "rint", "rint2", "zsum2", "zdiff2"]
SEEDS_R, SEEDS_Z, SEED_NAMES = None, None, []


def build(op, I, J):
    """Raw feature block (n, len(I)) for one operation; the screen ranks it."""
    if op == "rank": return Xt[:, I]
    if op == "u": return XRt[:, I].abs()
    if op == "mul": return Xt[:, I] * Xt[:, J]
    if op == "div": return Xt[:, I] / Xt[:, J]
    if op == "zsum": return XSt[:, I] + XSt[:, J]
    if op == "zdiff": return XSt[:, I] - XSt[:, J]
    if op == "lzsum": return XLt[:, I] + XLt[:, J]
    if op == "lzdiff": return XLt[:, I] - XLt[:, J]
    if op == "rint": return XRt[:, I] * XRt[:, J]
    if op == "rint2": return SEEDS_R[:, I] * XRt[:, J]
    if op == "zsum2": return SEEDS_Z[:, I] + XSt[:, J]
    if op == "zdiff2": return SEEDS_Z[:, I] - XSt[:, J]


def fname(op, i, j):
    a, b = (SEED_NAMES[i] if op.endswith("2") else BASE[i]), BASE[j]
    return {"rank": a, "u": f"|r({a})-.5|", "mul": f"{a} * {b}", "div": f"{a} / {b}", "zsum": f"z({a}) + z({b})",
            "zdiff": f"z({a}) - z({b})", "lzsum": f"z(log {a}) + z(log {b})", "lzdiff": f"z(log {a}) - z(log {b})",
            "rint": f"(r({a})-.5)*(r({b})-.5)", "rint2": f"[{a}] * r({b})", "zsum2": f"z[{a}] + z({b})",
            "zdiff2": f"z[{a}] - z({b})"}[op]


def feature(op, i, j):
    I, J = torch.tensor([i], device=dev), torch.tensor([j], device=dev)
    return grank(build(op, I, J))[:, 0].cpu().numpy()


# ---- outcomes: real, shuffled-k null, planted
def transformed_outcome(y, kc):
    z = ((pd.Series(y) - pd.Series(y).groupby(D.run.values).transform("mean")) * kc).values.astype(float)
    for ix in (t.cpu().numpy() for t in GIDX):
        v = z[ix]
        lo, hi = np.nanpercentile(v, [1, 99])
        v = np.clip(v, lo, hi)
        z[ix] = (v - np.nanmean(v)) / (np.nanstd(v) or 1)
    return z


iB = {b: i for i, b in enumerate(BASE)}
PLANT_FORMS = {"single ls_min": ("rank", iB["ls_min"], iB["ls_min"]),
               "ratio pool_var / opt0_ehvi": ("div", iB["pool_var"], iB["opt0_ehvi"]),
               "interaction surprise_lag1 x frac_done": ("rint", iB["surprise_lag1"], iB["frac_done"]),
               "history pool_var~slope4": ("rank", iB["pool_var~slope4"], iB["pool_var~slope4"])}
PLANT_SEED = ("zdiff", iB["ls_min"], iB["opt0_ehvi"])  # the three-way form: z[seed] + z(loo_cov90)
PLANT_C = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32]
PLANT_Y = ["dHV_end", "dNLPD_end", "dCOV_8"]
fstar = {k: feature(*v) for k, v in PLANT_FORMS.items()}
seed_v = feature(*PLANT_SEED)
three = seed_v / np.nanstd(seed_v) + np.nan_to_num(XSt[:, iB["loo_cov90"]].cpu().numpy())
fstar["three-way z[z(ls_min) - z(opt0_ehvi)] + z(loo_cov90)"] = grank(torch.tensor(three[:, None], dtype=torch.float32, device=dev))[:, 0].cpu().numpy()
PLANTS = []
sd_g = {y: D.groupby("problem")[y].transform("std").values for y in PLANT_Y}
for form, f in fstar.items():
    for y in PLANT_Y:
        for c in PLANT_C:
            name = f"P|{form}|{y}|{c}"
            sgn = -1 if y.startswith("dNLPD") else 1
            D[name] = D[y] + sgn * c * sd_g[y] * D.k * np.sign(f)
            PLANTS.append(dict(name=name, form=form, y=y, c=c, beta=np.nanmedian(c * sd_g[y])))
PL = pd.DataFrame(PLANTS)
log(f"{len(PL)} planted outcomes")

ZS = {y: transformed_outcome(D[y].values, D.kc.values) for y in OUTCOMES + PL.name.tolist()}
kc_perm = D.groupby("strategy").kc.transform(lambda v: v.sample(frac=1, random_state=1).values).values
ZS.update({f"null|{y}": transformed_outcome(D[y].values, kc_perm) for y in OUTCOMES})
FAM = sorted(D.family.unique())
MASKS = {"disc": disc, "conf": conf, **{f"tr|{h}": (D.family != h).values for h in FAM},
         **{f"te|{h}": (D.family == h).values for h in FAM}}
COLS = ([(y, m) for y in OUTCOMES for m in MASKS] + [(f"null|{y}", "disc") for y in OUTCOMES]
        + [(y, m) for y in PL.name for m in ("disc", "conf")])
CI = {c: i for i, c in enumerate(COLS)}
W = np.zeros((len(D), len(COLS)), np.float32)
M = np.zeros_like(W)
for c, (y, m) in enumerate(COLS):
    z, ok = ZS[y], MASKS[m] & np.isfinite(ZS[y])
    zz = np.zeros(len(D))
    for ix in (t.cpu().numpy() for t in GIDX):
        sel = ix[ok[ix]]
        zz[sel] = z[sel] - z[sel].mean() if len(sel) else 0
    W[:, c], M[:, c] = zz, ok
Wt, Mt = torch.tensor(W, device=dev), torch.tensor(M, device=dev)
W2t = Wt ** 2


def screen(op, I, J):
    """r and n for one block of features against every (outcome, mask) column."""
    F = build(op, I, J)
    R, fin = grank(F), torch.isfinite(F).float()
    cov, vf, vz, n = R.T @ Wt, (R * R).T @ Mt, fin.T @ W2t, fin.T @ Mt
    return (cov / torch.sqrt((vf * vz).clamp(min=1e-30))).half().cpu(), n.half().cpu()


def run_round(recipes, label):
    """recipes: list of (op, I array, J array). Returns recipe table and r, n arrays (features x COLS)."""
    rec, rs, nn = [], [], []
    for op, I, J in recipes:
        for s in range(0, len(I), BLOCK):
            Ib, Jb = I[s:s + BLOCK], J[s:s + BLOCK]
            r, n = screen(op, torch.tensor(Ib, device=dev), torch.tensor(Jb, device=dev))
            rs.append(r); nn.append(n)
            rec.append(pd.DataFrame({"op": op, "i": Ib, "j": Jb}))
        log(f"  {label} {op}: {len(I)} features")
    return pd.concat(rec, ignore_index=True), torch.cat(rs).float().numpy(), torch.cat(nn).float().numpy()


# ---- round one
ar = np.arange(p)
iu, ju = np.triu_indices(p, 1)
both = POS[iu] & POS[ju]
oi, oj = np.where(~np.eye(p, dtype=bool) & POS[None, :] & (~POS[:, None] | (ar[:, None] < ar[None, :])))
R1 = [("rank", ar, ar), ("u", ar, ar), ("mul", iu, ju), ("zsum", iu, ju), ("zdiff", iu, ju), ("rint", iu, ju),
      ("div", oi, oj), ("lzsum", iu[both], ju[both]), ("lzdiff", iu[both], ju[both])]
log(f"round one: {sum(len(I) for _, I, _ in R1)} features x {len(COLS)} columns")
REC1, Rr1, Nn1 = run_round(R1, "round one")

# ---- round two: top round-one features per real outcome and per planted outcome, combined with every feature
def top_idx(R, y, m="disc", k=TOP):
    v = np.abs(np.nan_to_num(R[:, CI[(y, m)]]))
    return np.argpartition(-v, k)[:k]


seed_rows = sorted({int(i) for y in OUTCOMES for i in top_idx(Rr1, y, k=TOP_SEED)}
                   | {int(i) for y in PL.name for i in top_idx(Rr1, y, k=3)})
SEED_NAMES = [fname(*REC1.iloc[i][["op", "i", "j"]]) for i in seed_rows]
S = torch.stack([torch.tensor(feature(*REC1.iloc[i][["op", "i", "j"]]), device=dev) for i in seed_rows], 1).float()
SEEDS_R, SEEDS_Z = S, gstd(S)
si, sj = np.repeat(np.arange(len(seed_rows)), p), np.tile(ar, len(seed_rows))
R2 = [("rint2", si, sj), ("zsum2", si, sj), ("zdiff2", si, sj)]
log(f"round two: {len(seed_rows)} seeds -> {3 * len(si)} features")
REC2, Rr2, Nn2 = run_round(R2, "round two")


# ---- confirmation, null, transfer
def p_of(r, n):
    return 2 * stats.norm.sf(np.abs(r) * np.sqrt(np.clip(n - 3, 1, None)))


NT = TOP * len(OUTCOMES)


def confirm(y, REC, Rr, Nn, rnd):
    t = top_idx(Rr, y)
    t = t[np.argsort(-np.abs(Rr[t, CI[(y, "disc")]]))]
    rd, rc, nc = Rr[t, CI[(y, "disc")]], Rr[t, CI[(y, "conf")]], Nn[t, CI[(y, "conf")]]
    pc = p_of(rc, nc)
    return pd.DataFrame({"outcome": y, "round": rnd, "row": t, "op": REC.op.values[t], "i": REC.i.values[t],
                         "j": REC.j.values[t], "r_disc": rd, "r_conf": rc, "p_conf": pc,
                         "survives": (np.sign(rc) == np.sign(rd)) & (pc < 0.05 / NT)})


def fvec(row):
    return feature(row.op, row.i, row.j)


def value_of(fv, y, mask, sign, thr):
    yy = (D[y] - D.groupby("run")[y].transform("mean")).values
    if "NLPD" in y:
        yy = -yy
    m = mask & np.isfinite(yy) & np.isfinite(fv) & np.isfinite(PROP)
    runs, k, w = D.run.values[m], D.k.values[m], 1 / PROP[m]
    ipw = lambda target: pd.Series(yy[m] * (k == target) * w).groupby(runs).mean()
    c0, c2 = ipw(0.0), ipw(2.0)
    diff = ipw(np.where(sign * fv[m] > thr, 2.0, 0.0)) - (c0 if c0.mean() >= c2.mean() else c2)
    return diff.mean(), diff.std() / np.sqrt(diff.count())


def rule_gain(row, y):
    fv = fvec(row)
    sign = np.sign(row.r_disc) * (-1 if "NLPD" in y else 1)
    return value_of(fv, y, conf, sign, np.nanmedian(sign * fv[disc]))


lines = [__doc__.split("\n")[0], "",
         f"{D.run.nunique()} runs, {len(D)} decisions, {len(BASE0)} base features + {len(new)} history features = {p}.",
         f"Round one: {len(REC1)} features; round two: {len(REC2)} three-way features from {len(seed_rows)} round-one seeds.",
         f"Top {TOP} per outcome and round tested on confirmation seeds, Bonferroni over {NT}.", ""]
lines.append("Real outcomes (r = correlation with the per-decision effect of one more IVR point):")
CONF = []
for y in OUTCOMES:
    nullmax = np.nanmax(np.abs(Rr1[:, CI[(f"null|{y}", "disc")]]))
    for REC, Rr, Nn, rnd in [(REC1, Rr1, Nn1, 1), (REC2, Rr2, Nn2, 2)]:
        c = confirm(y, REC, Rr, Nn, rnd)
        CONF.append(c)
        a, b = np.nan_to_num(Rr[:, CI[(y, "disc")]]), np.nan_to_num(Rr[:, CI[(y, "conf")]])
        lines.append(f"  {y:10s} round {rnd}: top disc |r| {abs(c.r_disc.iloc[0]):.3f} (shuffled-k null, round one: {nullmax:.3f}), "
                     f"its conf r {c.r_conf.iloc[0]:+.3f}; {int(c.survives.sum())}/{TOP} survive; "
                     f"corr(disc r, conf r) over all features {np.corrcoef(a, b)[0, 1]:+.2f}")
CONF = pd.concat(CONF, ignore_index=True)
log("rule values for survivors ...")
lines += ["", "Best survivors per outcome (top 5 by confirmation p) and the value of the rule 'k = 2 when the feature",
          "is on its good side of the discovery median, else 0', minus the better constant, on confirmation seeds:"]
for y, g in CONF[CONF.survives].groupby("outcome"):
    for row in g.sort_values("p_conf").head(5).itertuples():
        gm, gs = rule_gain(row, y)
        lines.append(f"  {y:10s} {fname(row.op, row.i, row.j)[:90]:90s} r disc {row.r_disc:+.3f} conf {row.r_conf:+.3f} "
                     f"(p {row.p_conf:.1g})  rule {gm:+.4f} +- {gs:.4f}")

lines += ["", "Transfer, round one (discover on two families, test on the third; top 10, Bonferroni over 10 x outcomes):"]
for h in FAM:
    hits = []
    for y in OUTCOMES:
        rt, re_, ne = Rr1[:, CI[(y, f"tr|{h}")]], Rr1[:, CI[(y, f"te|{h}")]], Nn1[:, CI[(y, f"te|{h}")]]
        t = np.argpartition(-np.abs(np.nan_to_num(rt)), 10)[:10]
        ok = (np.sign(re_[t]) == np.sign(rt[t])) & (p_of(re_[t], ne[t]) < 0.05 / (10 * len(OUTCOMES)))
        hits += [f"{y} {fname(*REC1.iloc[i][['op', 'i', 'j']])} ({rt[i]:+.3f} -> {re_[i]:+.3f})" for i in t[ok]]
    lines.append(f"  held out {h}: {len(hits)} of {10 * len(OUTCOMES)} survive" + (": " + "; ".join(hits[:6]) if hits else ""))

# ---- planted signals
log("planted signals ...")
lines += ["", "Planted signals. beta is the added effect of one IVR point on the outcome, + where f is above its median and -",
          "below (median over problems, outcome units). 'found' = the top discovery feature survives on confirmation and ranks",
          "rows like f (|rank corr| > 0.7). rule = value of the rule built on the top survivor; truth = the rule built on f.", ""]
PR = []
for pl in PL.itertuples():
    y, f = pl.name, fstar[pl.form]
    best = None
    for REC, Rr, Nn, rnd in [(REC1, Rr1, Nn1, 1), (REC2, Rr2, Nn2, 2)]:
        c = confirm(y, REC, Rr, Nn, rnd)
        s = c[c.survives]
        if len(s) and (best is None or abs(s.r_disc.iloc[0]) > abs(best.r_disc)):
            best = s.iloc[0]
    if best is not None:
        fv = fvec(best)
        ok = np.isfinite(fv) & np.isfinite(f)
        rho = abs(stats.spearmanr(fv[ok], f[ok])[0])
        gm, gs = rule_gain(best, y)
    else:
        rho, gm, gs = np.nan, np.nan, np.nan
    tm, ts = value_of(f, y, conf, 1.0, 0.0)
    PR.append(dict(form=pl.form, y=pl.y, c=pl.c, beta=pl.beta, survivor=best is not None, rho=rho,
                   found=bool(best is not None and rho > 0.7), rule=gm, rule_se=gs, truth=tm, truth_se=ts,
                   top=fname(best.op, best.i, best.j) if best is not None else ""))
PR = pd.DataFrame(PR)
for (form, y), g in PR.groupby(["form", "y"], sort=False):
    lines.append(f"  {form} -> {y}")
    for r in g.itertuples():
        lines.append(f"    c {r.c:.2f} beta {r.beta:.2g}: {'FOUND' if r.found else ('survivor, other feature' if r.survivor else 'nothing survives'):24s} "
                     f"rank corr {r.rho:.2f}  rule {r.rule:+.4f} +- {r.rule_se:.4f}  truth {r.truth:+.4f} +- {r.truth_se:.4f}"
                     + (f"  [{r.top[:60]}]" if r.survivor and not r.found else ""))
lines.append("")
lines.append("Smallest c found, per form and outcome:")
for (form, y), g in PR.groupby(["form", "y"], sort=False):
    f = g[g.found]
    lines.append(f"  {form:55s} {y:10s} " + (f"c {f.c.min():.2f} (beta {f.beta.min():.2g})" if len(f) else "not found at any c"))

# ---- trees on all base + history features
log("trees ...")
import xgboost as xgb
XR = XRt.cpu().numpy()
lines += ["", "Gradient-boosted trees on all base + history features, correlation of prediction with z on confirmation:"]
for y in OUTCOMES:
    z = ZS[y]
    mtr, mte = disc & np.isfinite(z), conf & np.isfinite(z)
    mdl = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.03, subsample=0.7, colsample_bytree=0.5,
                           min_child_weight=50, n_jobs=8, verbosity=0).fit(XR[mtr], z[mtr])
    rc = stats.pearsonr(mdl.predict(XR[mte]), z[mte])
    imp = pd.Series(mdl.feature_importances_, index=BASE).sort_values(ascending=False).head(4)
    lines.append(f"  {y:10s} {rc[0]:+.3f} (p {rc[1]:.2g}); top " + ", ".join(f"{k} {v:.2f}" for k, v in imp.items()))

(OUT / "feature_search_wide.txt").write_text("\n".join(lines) + "\n")
PR.to_csv(OUT / "feature_search_wide_plants.csv", index=False)
print("\n".join(lines))

fig, ax = plt.subplots(3, 5, figsize=(19, 10))
pick = np.random.default_rng(1).choice(len(REC1), min(len(REC1), 200_000), replace=False)
for a, y in zip(ax.flat, OUTCOMES):
    a.scatter(Rr1[pick, CI[(y, "disc")]], Rr1[pick, CI[(y, "conf")]], s=1, alpha=0.1)
    a.axline((0, 0), slope=1, color="k", lw=0.7, ls="--")
    a.set(title=y, xlabel="r, discovery seeds", ylabel="r, confirmation seeds")
for a, (form, g) in zip(ax.flat[len(OUTCOMES):], PR.groupby("form", sort=False)):
    for y, gg in g.groupby("y"):
        a.plot(gg.c, gg.found.astype(int) + 0.03 * PLANT_Y.index(y), "o-", label=y)
    a.set(xscale="log", title=form[:40], xlabel="planted c (x sd of outcome)", ylabel="found (1) or not (0)")
    a.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "feature_search_wide.png", dpi=100)
log("done")
