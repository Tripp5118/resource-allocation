"""Search the branching test bed (analysis/testbed.py) for features that predict outcomes, with a noise floor and
held-out problem instances. Tests T5-T9 in docs/testbed_log.md.

Data: one pickle per campaign in RES (default results/testbed/main). A state is one iteration t of one campaign.
Outcomes are oriented so that larger is better: HV as is, NLPD negated, COV as -|COV - 0.9|.

Targets
  prognostic   the campaign's final HV / NLPD / COV, for every state of that campaign (early: t < 15; late: t >= 15).
  one-step     effect of the split from the same state on the outcome right after the batch:
               d10 = y(k=1) - y(k=0), d21 = y(k=2) - y(k=1), d20 = y(k=2) - y(k=0)   (k = IVR points in the batch).
  branch       the same contrasts at the branch states, 2, 4 and 9 batches later and at the end of the campaign.

Features: everything testbed.features() recorded (per-objective values averaged, and also max and min, over
objectives; per-point values averaged over the two points), their histories within the campaign (lag 1 and 2,
first difference, change over 4 iterations / 4, running mean, distance from the running mean, exponentially weighted
mean with alpha .3), and combinations of every pair of the base features (a*b, a/b, z(a)+z(b), z(a)-z(b),
z(log a)-z(log b), product of centered ranks). Round two combines the 20 best round-one features of each target with
every single feature (centered-rank product, z-sum, z-difference). Every feature is turned into its centered rank
within the problem instance before scoring (state-level tests), so problem scale cannot help.

Score: Pearson r between the centered-rank feature and the target, the target demeaned within instance, pooled over
states, separately in three sets of instances: A = generated instances with even number, B = odd, C = the three real
problems. Across-instance prognostic test: global ranks, no demeaning.

Noise floor (T6): the target is shuffled 25 times within each instance (state rows; for prognostic targets whole
campaigns), and again 25 times by a random circular shift within each campaign (keeps the time correlation). For each
shuffle the maximum |r| over all features is recorded; the floor is the 95th percentile of those maxima (the larger of
the two schemes). A feature passes when |r| beats the floor in the discovery set and, with the same sign, in the other
generated set (A -> B and B -> A); its result in C (real problems) is reported next to it.

Plants (T5): copies of real targets with a known effect added: +c * sd for states where a chosen feature is above its
instance median and -c * sd below (sd = the target's within-instance sd), c from .025 to .8, five forms of feature.
A plant is recovered when the pipeline passes the planted feature or a feature whose rank correlation with it is
above .8.

Nonlinear check: gradient-boosted trees on all single features, trained on generated instances and evaluated on held-out
instances (5 group folds) and on the real problems; scored by held-out r and by the value of choosing the split with the
largest predicted outcome, against the best constant split and against the same model fit to shuffled targets.

Oracle gain: per state, the outcome of the best split minus that of the best constant split (per instance), from the
one-step outcomes and from the branch outcomes; the noise part is estimated from the replicate branch (same split,
different random numbers).

Run: .venv/bin/python analysis/testbed_search.py [RES] [--quick]   ->  figures/testbed/search.txt (+ csv)"""
import re
import sys
import time
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[1]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
RES = Path(args[0]) if args else REPO / "results/testbed/main"
QUICK = "--quick" in sys.argv
PLANTS_ONLY = "--plants-only" in sys.argv  # T5/T6 only: no result on a real target is printed
# Secondary analyses, added after the partial T5 run showed low power and before any real-target result was printed:
RANK_T = "--rank-targets" in sys.argv  # each target replaced by its centered rank within instance (robust to tails)
NO_GBM = "--no-gbm" in sys.argv  # skip the nonlinear check (for the secondary runs)
SINGLES_BRANCH = "--singles-branch" in sys.argv  # branch targets screened on single features only (lower floor)
OUT = Path(args[1]) if len(args) > 1 else REPO / "figures/testbed"
OUT.mkdir(parents=True, exist_ok=True)
NPERM = 5 if QUICK else 25
PLANT_C = [0.025, 0.05, 0.1, 0.2, 0.4, 0.8]
BLOCK = 2048
METRICS = ("HV", "NLPD", "COV")
t0 = time.time()
LOG = []


LOG_ON = True


def log(m=""):
    if not LOG_ON:
        return
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    LOG.append(m)


def better(m, v):
    v = np.asarray(v, float)
    return v if m == "HV" else (-v if m == "NLPD" else -np.abs(v - 0.9))


# ------------------------------------------------------------------ load
def load():
    S, B = [], []
    for f in sorted(RES.glob("*.pkl")):
        d = pickle.load(open(f, "rb"))
        if "rows" not in d:
            continue
        r = pd.DataFrame(d["rows"])
        r["run"] = f.stem
        for m in METRICS:
            r[f"final_{m}"] = d["final"][m]
        S.append(r)
        rows = d["rows"]
        for t in sorted({b["t"] for b in d["branches"]}):
            kmain = rows[t]["k"]
            rec = dict(run=f.stem, t=t)
            for h in ("2", "4", "9", "end"):
                for m in METRICS:
                    main = d["final"][m] if h == "end" else (rows[t + int(h)][f"now_{m}"] if t + int(h) < len(rows) else d["final"][m])
                    vals = {kmain: main}
                    for b in d["branches"]:
                        if b["t"] == t and b.get("null", 0) == 0:
                            vals[b["k"]] = b.get(f"{h}_{m}", b[f"end_{m}"])
                        if b["t"] == t and b.get("null", 0) == 1:
                            rec[f"b{h}_{m}_null"] = better(m, b.get(f"{h}_{m}", b[f"end_{m}"]))
                    for k in range(3):
                        rec[f"b{h}_{m}_k{k}"] = better(m, vals[k])
                    rec[f"b{h}_{m}_main"] = better(m, main)
            B.append(rec)
    S = pd.concat(S, ignore_index=True)
    S["instance"] = np.where(S.problem == "GEN", "GEN_" + S.inst.astype(str), S.problem)
    S["family"] = np.where(S.problem == "GEN", "GEN", "real")
    S["set"] = np.where(S.problem != "GEN", "C", np.where(S.inst % 2 == 0, "A", "B"))
    return S, pd.DataFrame(B)


# ------------------------------------------------------------------ features
def harmonize(S):
    groups = {}
    for c in [c for c in S if c.startswith("f_")]:
        n = c[2:]
        g = re.sub(r"_obj\d+$", "", n)
        g = re.sub(r"^(ehvi|ivr)(\d)_(mu|sd)\d+$", r"\1\2_\3", g)
        groups.setdefault(g, []).append(c)
    out = {}
    for g, cs in groups.items():
        v = S[cs].astype(float)
        out[g] = v.mean(1)
        if len(cs) > 1:
            out[g + "_maxobj"], out[g + "_minobj"] = v.max(1), v.min(1)
    F = pd.DataFrame(out)
    for name in ("ehvi", "ivr"):  # per-point values averaged over the two points
        for q in ("mu", "sd", "dist", "mu_maxobj", "sd_maxobj", "mu_minobj", "sd_minobj"):
            a, b = f"{name}0_{q}", f"{name}1_{q}"
            if a in F and b in F:
                F[f"{name}_{q}_mean"] = (F[a] + F[b]) / 2
    F["t"] = S.t.astype(float)
    return F.replace([np.inf, -np.inf], np.nan)


def history(F, run):
    SKIP = {"t", "n_data", "k_lag1", "share_so_far"}
    new = {}
    for b in F:
        if b in SKIP:
            continue
        s = F[b]
        g = s.groupby(run, sort=False)
        d1 = g.diff()
        rm = g.transform(lambda v: v.expanding().mean())
        new[f"{b}~lag1"], new[f"{b}~lag2"], new[f"{b}~d1"] = g.shift(1), g.shift(2), d1
        new[f"{b}~slope4"] = g.diff(4) / 4
        new[f"{b}~runmean"], new[f"{b}~vs_runmean"] = rm, s - rm
        new[f"{b}~ewm"] = g.transform(lambda v: v.ewm(alpha=0.3, ignore_na=True).mean())
    return pd.DataFrame(new)


def grank(X, groups):
    """Centered rank (-.5, .5) within each group, column-wise; NaN -> 0."""
    R = np.zeros(X.shape, np.float32)
    for ix in groups:
        x = X[ix]
        r = rankdata(x, axis=0, nan_policy="omit")
        c = np.sum(np.isfinite(x), 0, keepdims=True).clip(1)
        R[ix] = np.nan_to_num((r - 0.5) / c - 0.5)
    return R


def zs(X, groups):
    Z = np.zeros(X.shape, np.float32)
    for ix in groups:
        x = X[ix]
        Z[ix] = np.nan_to_num((x - np.nanmean(x, 0)) / np.where(np.nanstd(x, 0) > 0, np.nanstd(x, 0), 1))
    return Z


class Screen:
    """Builds combination features block by block and scores them against many target columns."""

    def __init__(self, X, names, groups):
        self.X, self.names, self.groups = X.astype(np.float64), names, groups
        self.Z = zs(self.X, groups)
        pos = np.nanmin(np.where(np.isfinite(self.X), self.X, np.inf), 0) > 0
        self.pos = pos
        self.L = zs(np.where(pos, np.log(np.clip(self.X, 1e-300, None)), np.nan), groups)
        self.R = grank(self.X, groups)

    def build(self, op, I, J):
        X, Z, L, R = self.X, self.Z, self.L, self.R
        with np.errstate(all="ignore"):
            if op == "single": return X[:, I]
            if op == "mul": return X[:, I] * X[:, J]
            if op == "div": return X[:, I] / X[:, J]
            if op == "zsum": return Z[:, I] + Z[:, J]
            if op == "zdiff": return Z[:, I] - Z[:, J]
            if op == "lzdiff": return L[:, I] - L[:, J]
            if op == "rint": return R[:, I] * R[:, J]

    def fname(self, op, i, j):
        a, b = self.names[i], self.names[j]
        return {"single": a, "mul": f"{a} * {b}", "div": f"{a} / {b}", "zsum": f"z({a}) + z({b})",
                "zdiff": f"z({a}) - z({b})", "lzdiff": f"z(log {a}) - z(log {b})",
                "rint": f"r({a}) x r({b})"}[op]

    def feature(self, op, i, j):
        return grank(self.build(op, np.array([i]), np.array([j])), self.groups)[:, 0]

    def score(self, recipes, W, M):
        """W: (n, c) targets, demeaned within instance inside each column's mask, 0 outside; M: (n, c) masks.
        Returns recipe table and |r|-able r array (features x c)."""
        Wf, Mf = W.astype(np.float32), M.astype(np.float32)
        vz = (Wf * Wf).sum(0)
        rec, rs = [], []
        for op, I, J in recipes:
            for s in range(0, len(I), BLOCK):
                Ib, Jb = I[s:s + BLOCK], J[s:s + BLOCK]
                Rb = grank(self.build(op, Ib, Jb), self.groups)
                cov, vf = Rb.T @ Wf, (Rb * Rb).T @ Mf
                rs.append((cov / np.sqrt(np.clip(vf * vz, 1e-30, None))).astype(np.float32))
                rec.append(pd.DataFrame({"op": op, "i": Ib, "j": Jb}))
        return pd.concat(rec, ignore_index=True), np.concatenate(rs)


def demean_cols(Y, masks, groups):
    """Y (n, c) targets, masks (n, c) bool. Demean within instance inside the mask, 0 elsewhere (and at NaN)."""
    W = np.zeros(Y.shape, np.float64)
    M = masks & np.isfinite(Y)
    for ix in groups:
        y, m = Y[ix], M[ix]
        mu = np.nansum(np.where(m, y, 0), 0) / np.clip(m.sum(0), 1, None)
        W[ix] = np.where(m, y - mu, 0)
    return W, M


# ------------------------------------------------------------------ nulls
def shuffles(y, inst, run, t, kind, rng):
    """One shuffled copy of y. 'state': permute rows within instance. 'shift': circular shift within campaign by a
    random offset. 'campaign': permute whole campaigns within instance (for per-campaign targets)."""
    y2 = y.copy()
    if kind == "state":
        for ix in inst:
            y2[ix] = y[rng.permutation(ix)]
    elif kind == "shift":
        for ix in run:
            y2[ix] = np.roll(y[ix], rng.integers(1, max(len(ix), 2)))
    else:  # campaign: y is constant within campaign
        for ix in inst:
            runs = pd.unique(RUN_OF[ix])
            perm = dict(zip(runs, rng.permutation(runs)))
            first = {}
            for r in runs:  # the campaign's value: its first finite entry (late targets are NaN for early t)
                v = y[RUN_OF == r]
                first[r] = v[np.isfinite(v)][0] if np.isfinite(v).any() else np.nan
            mask = np.isfinite(y[ix])
            y2[ix] = np.where(mask, [first[perm[r]] for r in RUN_OF[ix]], np.nan)
    return y2


def run_target_family(label, S, FX, names, Y, ynames, kinds, plants=None, sets=("A", "B", "C"), round2=True, singles=False):
    """Score every feature against every target in Y (n x c), in each set, with permutation floors and plants."""
    n = len(S)
    inst_codes = pd.factorize(S.instance)[0]
    groups = [np.where(inst_codes == g)[0] for g in range(inst_codes.max() + 1)]
    run_codes = pd.factorize(S.run)[0]
    runs = [np.where(run_codes == g)[0] for g in range(run_codes.max() + 1)]
    global RUN_OF
    RUN_OF = S.run.values
    rng = np.random.default_rng(0)
    cols, Ycols, Mcols = [], [], []
    setmask = {s: (S.set == s).values for s in sets}
    allY = dict(zip(ynames, Y.T))
    if plants is not None:
        allY.update({p["name"]: p["y"] for p in plants})
    for yn, y in allY.items():
        for s in sets:
            cols.append((yn, s, "real")); Ycols.append(y); Mcols.append(setmask[s])
    for yn, y in zip(ynames, Y.T):
        for kind in kinds:
            for p in range(NPERM):
                y2 = shuffles(y, groups, runs, S.t.values, kind, rng)
                for s in sets:
                    cols.append((yn, s, f"{kind}{p}")); Ycols.append(y2); Mcols.append(setmask[s])
    Yc = np.column_stack(Ycols)
    if RANK_T:
        Yc = np.where(np.isfinite(Yc), grank(Yc, groups), np.nan)
    W, M = demean_cols(Yc, np.column_stack(Mcols), groups)
    sc = Screen(FX, names, groups)
    p = len(names)
    ar = np.arange(p)
    base = np.array([i for i, nm in enumerate(names) if "~" not in nm])
    iu, ju = np.triu_indices(len(base), 1)
    iu, ju = base[iu], base[ju]
    both = sc.pos[iu] & sc.pos[ju]
    divI = np.concatenate([iu, ju]); divJ = np.concatenate([ju, iu])
    recipes = [("single", ar, ar), ("mul", iu, ju), ("div", divI, divJ), ("zsum", iu, ju), ("zdiff", iu, ju),
               ("lzdiff", iu[both], ju[both]), ("rint", iu, ju)]
    if singles:
        recipes = recipes[:1]
    log(f"{label}: {n} states, {len(ynames)} targets, {sum(len(I) for _, I, _ in recipes)} round-one features, {len(cols)} columns")
    REC, R = sc.score(recipes, W, M)
    CI = {c: i for i, c in enumerate(cols)}
    # floors: max |r| over features per shuffle
    floors = {}
    for yn in ynames:
        for s in sets:
            per_kind = {}
            for kind in kinds:
                mx = [np.nanmax(np.abs(R[:, CI[(yn, s, f"{kind}{q}")]])) for q in range(NPERM)]
                per_kind[kind] = (np.percentile(mx, 95), np.max(mx))
            floors[(yn, s)] = (max(v[0] for v in per_kind.values()), max(v[1] for v in per_kind.values()), per_kind)
    # round two, per real target: its 20 best round-one features in A, each combined with every single feature, scored
    # against that target's columns only. Seeds come from A, so B stays held out for them.
    REC2s, R2s, sc2 = [], [], sc
    REALC = {c: q for q, c in enumerate(c for c in cols if c[2] == "real")}
    if round2:
        allseeds = sorted({int(i) for yn in ynames for i in np.argpartition(-np.abs(np.nan_to_num(R[:, CI[(yn, "A", "real")]])), 20)[:20]})
        SEEDF = np.column_stack([sc.feature(*REC.iloc[i][["op", "i", "j"]]) for i in allseeds])
        sc2 = Screen(np.column_stack([FX, SEEDF]), names + [f"[{sc.fname(*REC.iloc[i][['op', 'i', 'j']])}]" for i in allseeds], groups)
        pos_of = {s_: p + q for q, s_ in enumerate(allseeds)}
        for yn in ynames:
            top = np.argpartition(-np.abs(np.nan_to_num(R[:, CI[(yn, "A", "real")]])), 20)[:20]
            si = np.array([pos_of[int(i)] for i in top])
            I2, J2 = np.repeat(si, p), np.tile(ar, len(si))
            cj = [CI[c] for c in cols if c[0] == yn]
            rec2, r2 = sc2.score([("rint", I2, J2), ("zsum", I2, J2), ("zdiff", I2, J2)], W[:, cj], M[:, cj])
            ci2 = {c: q for q, c in enumerate(c for c in cols if c[0] == yn)}
            for s_ in sets:
                f95, fmax, pk = floors[(yn, s_)]
                mx2 = [np.nanmax(np.abs(r2[:, ci2[(yn, s_, f"{kind}{q}")]])) for kind in kinds for q in range(NPERM)]
                floors[(yn, s_)] = (max(f95, np.percentile(mx2, 95)), max(fmax, np.max(mx2)), pk)
            full = np.full((len(rec2), len(REALC)), np.nan, np.float32)
            for c, q in ci2.items():
                if c[2] == "real":
                    full[:, REALC[c]] = r2[:, q]
            rec2["target"] = yn
            REC2s.append(rec2); R2s.append(full)
        log(f"  round two: {sum(len(x) for x in REC2s)} features from {len(allseeds)} seeds")
    REC2 = pd.concat(REC2s, ignore_index=True) if REC2s else REC.iloc[:0].copy()
    R2 = np.concatenate(R2s) if R2s else np.zeros((0, len(REALC)), np.float32)
    R = R[:, [CI[c] for c in REALC]]  # keep only the real (unshuffled) columns; floors are done
    CI = REALC
    REC["round"], REC2["round"] = 1, 2
    allrec = pd.concat([REC, REC2], ignore_index=True)
    allR = np.concatenate([R, R2])
    allrec["name"] = [sc.fname(o, i, j) if rd == 1 else sc2.fname(o, i, j) for o, i, j, rd in allrec[["op", "i", "j", "round"]].values]
    return dict(cols=cols, CI=CI, rec=allrec, R=allR, floors=floors, sc=sc, sc2=sc2, groups=groups, W=W, M=M)


def passes(res, yn, floor_of=None):
    """Features that beat the floor in A and, same sign, in B (or B then A). floor_of: target whose floor applies
    (plants use the floor of the real target they were built from)."""
    fy = floor_of or yn
    CI, R, fl = res["CI"], res["R"], res["floors"]
    rA, rB = R[:, CI[(yn, "A", "real")]], R[:, CI[(yn, "B", "real")]]
    rC = R[:, CI[(yn, "C", "real")]] if (yn, "C", "real") in CI else np.full_like(rA, np.nan)
    fA, fB = fl[(fy, "A")][0], fl[(fy, "B")][0]
    ok = ((np.abs(rA) > fA) & (np.abs(rB) > fB) & (np.sign(rA) == np.sign(rB)))
    out = res["rec"].loc[ok, ["name", "op", "round"]].copy()
    out["rA"], out["rB"], out["rC"] = rA[ok], rB[ok], rC[ok]
    return out.sort_values("rA", key=np.abs, ascending=False), dict(fA=fA, fB=fB, fC=fl.get((fy, "C"), (np.nan,))[0],
                                                                     maxA=np.nanmax(np.abs(rA)), maxB=np.nanmax(np.abs(rB)),
                                                                     maxC=np.nanmax(np.abs(rC)) if np.isfinite(rC).any() else np.nan)


def report_family(res, ynames, title, plants=None):
    log(f"\n=== {title}")
    log(f"{'target':28s} {'floorA':>7s} {'maxA':>6s} {'floorB':>7s} {'maxB':>6s} {'floorC':>7s} {'maxC':>6s}  passing  best (rA, rB, rC)")
    rows = []
    for yn in ynames:
        P, f = passes(res, yn)
        bestA = np.nanargmax(np.abs(res["R"][:, res["CI"][(yn, "A", "real")]]))
        b = res["rec"].iloc[bestA]
        rb = [res["R"][bestA, res["CI"][(yn, s, "real")]] for s in "ABC"]
        log(f"{yn:28s} {f['fA']:7.3f} {f['maxA']:6.3f} {f['fB']:7.3f} {f['maxB']:6.3f} {f['fC']:7.3f} {f['maxC']:6.3f}  {len(P):7d}  "
            f"{b['name'][:70]} ({rb[0]:+.3f}, {rb[1]:+.3f}, {rb[2]:+.3f})")
        for _, p in P.head(8).iterrows():
            log(f"{'':28s}   pass: {p['name'][:90]}  rA {p.rA:+.3f} rB {p.rB:+.3f} rC {p.rC:+.3f}")
        rows.append(dict(target=yn, n_pass=len(P), **f, best=b["name"], best_rA=rb[0], best_rB=rb[1], best_rC=rb[2],
                         passing="; ".join(P.name.head(20))))
    return pd.DataFrame(rows)


def plant_recovery(res, plants):
    """For each plant: passed? (the planted feature or one whose ranks correlate > .8 with it)."""
    out = []
    sc = res["sc"]
    for p in plants:
        P, f = passes(res, p["name"], floor_of=p["from"])
        hit = False
        for _, row in P.head(50).iterrows():
            r = res["rec"].loc[(res["rec"].name == row["name"])].iloc[0]
            v = (sc if r["round"] == 1 else res["sc2"]).feature(r["op"], r["i"], r["j"])
            if abs(np.corrcoef(v, p["f"])[0, 1]) > 0.8:
                hit = True
                break
        out.append(dict(form=p["form"], target=p["from"], c=p["c"], size=p["size"], recovered=hit, n_pass=len(P)))
    return pd.DataFrame(out)


def make_plants(res_like_sc, S, Y, ynames, targets, forms):
    """targets: names in ynames to plant into. forms: {label: (op, name_a, name_b)}."""
    sc = res_like_sc
    ix = {n: i for i, n in enumerate(sc.names)}
    inst = S.instance.values
    plants = []
    for form, (op, a, b) in forms.items():
        f = sc.feature(op, ix[a], ix[b])
        sgn = np.sign(f)
        for yn in targets:
            y = Y[:, ynames.index(yn)]
            sd = pd.Series(y).groupby(inst).transform("std").values
            for c in PLANT_C:
                plants.append(dict(name=f"P|{form}|{yn}|{c}", form=form, f=f, c=c, size=float(np.nanmedian(c * sd)),
                                   y=y + c * sd * sgn, **{"from": yn}))
    return plants


# ------------------------------------------------------------------ nonlinear
def gbm_check(S, FX, Y, ynames, label, perms=3):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold
    gen = (S.family == "GEN").values
    inst = S.instance.values
    out = []
    rng = np.random.default_rng(1)
    for j, yn in enumerate(ynames):
        y = Y[:, j]
        ok = np.isfinite(y)
        res = {}
        for rep in range(perms + 1):
            yy = y.copy()
            if rep:
                for g in np.unique(inst):
                    ix = np.where(inst == g)[0]
                    yy[ix] = y[rng.permutation(ix)]
            pred = np.full(len(y), np.nan)
            gi = np.where(gen & ok)[0]
            for tr, te in GroupKFold(min(5, len(np.unique(inst[gi])))).split(gi, groups=inst[gi]):
                m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40)
                m.fit(FX[gi[tr]], yy[gi[tr]])
                pred[gi[te]] = m.predict(FX[gi[te]])
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40)
            m.fit(FX[gi], yy[gi])
            rc = np.where(~gen & ok)[0]
            if len(rc):
                pred[rc] = m.predict(FX[rc])
            def wr(mask):
                a = pd.Series(pred[mask]).groupby(inst[mask]).transform(lambda v: v - v.mean()).values
                b = pd.Series(y[mask]).groupby(inst[mask]).transform(lambda v: v - v.mean()).values
                return np.corrcoef(a, b)[0, 1] if mask.sum() > 3 else np.nan
            res[rep] = (wr(gen & ok), wr(~gen & ok), pred)
        out.append(dict(target=yn, r_gen_heldout=res[0][0], r_real=res[0][1],
                        null_gen_max=max(abs(res[q][0]) for q in range(1, perms + 1)),
                        null_real_max=max(abs(res[q][1]) for q in range(1, perms + 1))))
        out[-1]["pred"] = res[0][2]
    return out


def choice_value(S, preds, ylev, inst):
    """ylev: (n, 3) oriented outcomes of k = 0, 1, 2. preds: dict d10, d21 predictions. Value of picking
    argmax predicted vs best constant split per instance and vs oracle."""
    pv = np.column_stack([np.zeros(len(S)), preds["d10"], preds["d10"] + preds["d21"]])
    ch = np.nanargmax(np.where(np.isfinite(pv), pv, -np.inf), 1)
    got = ylev[np.arange(len(S)), ch]
    df = pd.DataFrame(ylev, columns=["k0", "k1", "k2"]); df["inst"] = inst
    best_const = df.groupby("inst")[["k0", "k1", "k2"]].transform("mean").values.argmax(1)
    const = ylev[np.arange(len(S)), best_const]
    oracle = np.nanmax(ylev, 1)
    return np.nanmean(got - const), np.nanmean(oracle - const)


# ------------------------------------------------------------------ instance level (exploratory, added after the first run)
def instance_level(S, F0, fixed_dir, ts=(2, 5, 10), nperm=200):
    """Does anything seen early in a campaign predict which share suits the instance? Target per generated instance:
    the OLS slope of the final outcome on the share over the fixed-share runs (T3: 5 shares x 2 seeds). Features: the
    harmonized single features at iteration t, averaged over the instance's branching campaigns. Floor: 95th
    percentile of max |r| over features when instances are shuffled; reported in each half (A, B)."""
    import glob
    rows = []
    for f in glob.glob(str(Path(fixed_dir) / "fixed_GEN_*.pkl")):
        d = pickle.load(open(f, "rb"))
        _, _, inst, seed, share = Path(f).stem.split("_")
        rows.append(dict(inst=int(inst), share=float(share), **{m: float(better(m, d["final"][m])) for m in METRICS}))
    T = pd.DataFrame(rows)
    if T.empty:
        return
    slope = T.groupby("inst").apply(lambda g: pd.Series({m: np.polyfit(g.share, g[m], 1)[0] for m in METRICS}))
    log("\n=== Instance level (exploratory): early features vs the slope of the final outcome on the share (T3 runs)")
    log(f"  slope sd across instances: " + ", ".join(f"{m} {slope[m].std():.3g} (mean {slope[m].mean():+.3g})" for m in METRICS))
    gen = (S.family == "GEN").values
    rng = np.random.default_rng(3)
    for t in ts:
        mk = gen & (S.t == t).values
        X = F0[mk].groupby(S.inst.values[mk]).mean()
        X = X.loc[X.index.intersection(slope.index)]
        R = X.rank().to_numpy(float)
        R = (R - np.nanmean(R, 0)) / np.where(np.nanstd(R, 0) > 0, np.nanstd(R, 0), 1)
        R = np.nan_to_num(R)
        for m in METRICS:
            y = slope.loc[X.index, m].rank().to_numpy(float)
            out = []
            for half in (0, 1):
                h = (X.index % 2 == half)
                Rh, yh = R[h], (y[h] - y[h].mean()) / y[h].std()
                Rh = (Rh - Rh.mean(0)) / np.where(Rh.std(0) > 0, Rh.std(0), 1)
                r = Rh.T @ yh / len(yh)
                fl = np.percentile([np.abs(Rh.T @ rng.permutation(yh) / len(yh)).max() for _ in range(nperm)], 95)
                out.append((r, fl))
            (rA, fA), (rB, fB) = out
            ok = (np.abs(rA) > fA) & (np.abs(rB) > fB) & (np.sign(rA) == np.sign(rB))
            j = np.argmax(np.abs(rA))
            log(f"  t={t:2d} {m:5s}: floor A {fA:.2f} B {fB:.2f}; best in A {X.columns[j]} (rA {rA[j]:+.2f}, rB {rB[j]:+.2f}); "
                f"passing {int(ok.sum())}" + (": " + ", ".join(X.columns[ok][:5]) if ok.any() else ""))


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    S, B = load()
    log(f"{S.run.nunique()} campaigns, {len(S)} states, {len(B)} branch states; instances: {S.instance.nunique()} "
        f"({(S.set == 'A').sum()} / {(S.set == 'B').sum()} / {(S.set == 'C').sum()} states in A / B / C)")
    F0 = harmonize(S)
    H = history(F0, S.run.values)
    FA = pd.concat([F0, H], axis=1)
    names = list(FA.columns)
    FX = FA.to_numpy(float)
    log(f"{F0.shape[1]} base features + {H.shape[1]} history features")

    # targets
    T = {}
    for m in METRICS:
        y = {k: better(m, S[f"y1_{m}_k{k}"]) for k in range(3)}
        T[f"1step_{m}_d10"], T[f"1step_{m}_d21"], T[f"1step_{m}_d20"] = y[1] - y[0], y[2] - y[1], y[2] - y[0]
    one_names = list(T)
    Y1 = np.column_stack([T[k] for k in one_names])
    early = (S.t < 15).values
    P = {}
    for m in METRICS:
        f = better(m, S[f"final_{m}"])
        P[f"final_{m}_early"] = np.where(early, f, np.nan)
        P[f"final_{m}_late"] = np.where(~early, f, np.nan)
    prog_names = list(P)
    YP = np.column_stack([P[k] for k in prog_names])

    # ---- oracle gains (C2) from one-step outcomes
    if PLANTS_ONLY:
        LOG_ON = False
    log("\n=== Oracle gain: per-state best split vs best constant split per instance (outcome units, larger = better)")
    inst = S.instance.values
    for m in METRICS:
        ylev = np.column_stack([better(m, S[f"y1_{m}_k{k}"]) for k in range(3)])
        df = pd.DataFrame(ylev); df["inst"] = inst; df["fam"] = S.family.values
        bc = df.groupby("inst")[[0, 1, 2]].transform("mean").values.argmax(1)
        gain = np.nanmax(ylev, 1) - ylev[np.arange(len(S)), bc]
        gl = ylev.mean(0).argmax()
        for fam in ("GEN", "real"):
            mk = (S.family == fam).values
            if not mk.any():
                continue
            log(f"  one-step {m:5s} {fam:4s}: oracle gain {gain[mk].mean():.4g} (vs global best k={gl}: "
                f"{(np.nanmax(ylev, 1) - ylev[:, gl])[mk].mean():.4g}); sd of d10 {np.nanstd(ylev[mk, 1] - ylev[mk, 0]):.4g}")
    if len(B):
        Bm = B.merge(S[["run", "t", "instance", "family", "set", "k"]], on=["run", "t"])
        for h in ("2", "4", "9", "end"):
            for m in METRICS:
                ylev = Bm[[f"b{h}_{m}_k{k}" for k in range(3)]].to_numpy(float)
                df = pd.DataFrame(ylev); df["inst"] = Bm.instance.values
                bc = df.groupby("inst")[[0, 1, 2]].transform("mean").values.argmax(1)
                gain = np.nanmax(ylev, 1) - ylev[np.arange(len(Bm)), bc]
                noise = (Bm[f"b{h}_{m}_main"] - Bm[f"b{h}_{m}_null"]).to_numpy(float) if f"b{h}_{m}_null" in Bm else np.full(len(Bm), np.nan)
                sig = np.nanstd(noise) / np.sqrt(2)
                d10 = ylev[:, 1] - ylev[:, 0]
                for fam in ("GEN", "real"):
                    mk = (Bm.family == fam).values
                    if not mk.any():
                        continue
                    sn = np.nanstd(noise[mk]) / np.sqrt(2)
                    log(f"  branch h={h:3s} {m:5s} {fam:4s}: oracle gain {np.nanmean(gain[mk]):.4g}; random-number sd "
                        f"{sn:.4g} (pure-noise gain of the best of 3 ~ {0.846 * sn:.4g}); sd of d10 {np.nanstd(d10[mk]):.4g}, "
                        f"of which noise var share {min(1, 2 * sn ** 2 / max(np.nanvar(d10[mk]), 1e-30)):.2f}")

    # ---- T5 plants + T6 floors + T8 one-step search
    LOG_ON = True
    sc_tmp = Screen(FX, names, [np.where(pd.factorize(S.instance)[0] == g)[0] for g in range(S.instance.nunique())])
    FORMS = {"single ls_min": ("single", "ls_min", "ls_min"),
             "ratio pool_var/opt0_ehvi": ("div", "pool_var", "opt0_ehvi"),
             "interaction surprise_lag1 x t": ("rint", "surprise_lag1", "t"),
             "history pool_var~slope4": ("single", "pool_var~slope4", "pool_var~slope4"),
             "per-point ivr_sd_mean": ("single", "ivr_sd_mean", "ivr_sd_mean")}
    plants = make_plants(sc_tmp, S, Y1, one_names, ["1step_HV_d10", "1step_NLPD_d10"], FORMS)
    del sc_tmp
    res1 = run_target_family("one-step", S, FX, names, Y1, one_names, ("state", "shift"), plants=plants)
    LOG_ON = not PLANTS_ONLY
    rep1 = report_family(res1, one_names, "T8 prescriptive, one-step effects (state level, within instance)")
    LOG_ON = True
    pr = plant_recovery(res1, plants)
    log("\n=== T5 plant recovery (one-step targets): smallest c recovered per form (size in outcome units)")
    for (form, tg), g in pr.groupby(["form", "target"]):
        rec = g[g.recovered]
        log(f"  {form:34s} {tg:16s} smallest c recovered: "
            + (f"{rec.c.min()} (size {rec.loc[rec.c.idxmin(), 'size']:.3g})" if len(rec) else "none up to 0.8")
            + "  [" + " ".join(f"{c}:{'y' if r else 'n'}" for c, r in zip(g.c, g.recovered)) + "]")
    for yn in one_names:
        fl = res1["floors"][(yn, "A")]
        log(f"  T6 floor {yn:18s} A: 95th pct {fl[0]:.3f}, max {fl[1]:.3f}; by scheme "
            + ", ".join(f"{k} {v[0]:.3f}/{v[1]:.3f}" for k, v in fl[2].items()))

    if PLANTS_ONLY:
        from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: F401
        sel = [p_ for p_ in plants if p_["from"] == "1step_HV_d10" and p_["form"] in ("single ls_min", "per-point ivr_sd_mean")]
        gp = gbm_check(S, FX, np.column_stack([p_["y"] for p_ in sel]), [p_["name"] for p_ in sel], "plants", perms=1)
        log("\n=== T5 plants through the nonlinear check (held-out r; shuffled max)")
        for g in gp:
            log(f"  {g['target']:50s} GEN {g['r_gen_heldout']:+.3f} ({g['null_gen_max']:.3f})  real {g['r_real']:+.3f} ({g['null_real_max']:.3f})")
    # ---- T7 prognostic
    if PLANTS_ONLY:
        resP = None
    else:
        resP = run_target_family("prognostic", S, FX, names, YP, prog_names, ("campaign",), round2=not QUICK)
    if not PLANTS_ONLY:
        repP = report_family(resP, prog_names, "T7 prognostic: features at t vs final stats of the run (within instance)")

    # ---- T8 branch effects
    if len(B) and PLANTS_ONLY:
        Bm = B.merge(S.reset_index()[["run", "t", "index"]], on=["run", "t"])
        SB = S.loc[Bm["index"].values].reset_index(drop=True)
        FXB = FX[Bm["index"].values]
        TB = {}
        for h in ("end",):
            for m in METRICS:
                y = [Bm[f"b{h}_{m}_k{k}"].to_numpy(float) for k in range(3)]
                TB[f"br{h}_{m}_d10"] = y[1] - y[0]
        br_names = list(TB)
        YB = np.column_stack([TB[k] for k in br_names])
        sc_tmp = Screen(FXB, names, [np.where(pd.factorize(SB.instance)[0] == g)[0] for g in range(SB.instance.nunique())])
        plantsB = make_plants(sc_tmp, SB, YB, br_names, ["brend_HV_d10", "brend_NLPD_d10"],
                              {k: FORMS[k] for k in ("single ls_min", "per-point ivr_sd_mean")})
        resB = run_target_family("branch", SB, FXB, names, YB, br_names, ("state",), plants=plantsB, round2=False, singles=SINGLES_BRANCH)
        prB = plant_recovery(resB, plantsB)
        log("\n=== T5 plant recovery (branch end targets, round one only)")
        for (form, tg), g in prB.groupby(["form", "target"]):
            rec = g[g.recovered]
            log(f"  {form:34s} {tg:16s} smallest c recovered: "
                + (f"{rec.c.min()} (size {rec.loc[rec.c.idxmin(), 'size']:.3g})" if len(rec) else "none up to 0.8")
                + "  [" + " ".join(f"{c}:{'y' if r else 'n'}" for c, r in zip(g.c, g.recovered)) + "]")
        for yn in br_names:
            fl = resB["floors"][(yn, "A")]
            log(f"  T6 floor {yn:18s} A: 95th pct {fl[0]:.3f}, max {fl[1]:.3f}")
        (OUT / "plants.txt").write_text("\n".join(LOG) + "\n")
        sys.exit()
    if PLANTS_ONLY:
        (OUT / "plants.txt").write_text("\n".join(LOG) + "\n")
        sys.exit()
    if len(B):
        Bm = B.merge(S.reset_index()[["run", "t", "index"]], on=["run", "t"])
        SB = S.loc[Bm["index"].values].reset_index(drop=True)
        FXB = FX[Bm["index"].values]
        TB = {}
        for h in ("2", "4", "9", "end"):
            for m in METRICS:
                y = [Bm[f"b{h}_{m}_k{k}"].to_numpy(float) for k in range(3)]
                TB[f"br{h}_{m}_d10"], TB[f"br{h}_{m}_d21"], TB[f"br{h}_{m}_d20"] = y[1] - y[0], y[2] - y[1], y[2] - y[0]
        br_names = list(TB)
        YB = np.column_stack([TB[k] for k in br_names])
        sc_tmp = Screen(FXB, names, [np.where(pd.factorize(SB.instance)[0] == g)[0] for g in range(SB.instance.nunique())])
        plantsB = make_plants(sc_tmp, SB, YB, br_names, ["brend_HV_d10", "brend_NLPD_d10"],
                              {k: FORMS[k] for k in ("single ls_min", "per-point ivr_sd_mean")})
        del sc_tmp
        resB = run_target_family("branch", SB, FXB, names, YB, br_names, ("state",), plants=plantsB,
                                 round2=not (QUICK or SINGLES_BRANCH), singles=SINGLES_BRANCH)
        repB = report_family(resB, br_names, "T8 prescriptive, branch effects (2, 4, 9 batches later, end)")
        prB = plant_recovery(resB, plantsB)
        log("\n=== T5 plant recovery (branch end targets)")
        for (form, tg), g in prB.groupby(["form", "target"]):
            rec = g[g.recovered]
            log(f"  {form:34s} {tg:16s} smallest c recovered: "
                + (f"{rec.c.min()} (size {rec.loc[rec.c.idxmin(), 'size']:.3g})" if len(rec) else "none up to 0.8"))

        # ---- T9 link
        log("\n=== T9 link: one-step effect vs later effect from the same branch state (within-instance r)")
        for m in METRICS:
            a = T[f"1step_{m}_d10"][Bm["index"].values]
            for h in ("2", "4", "9", "end"):
                for fam in ("GEN", "real"):
                    mk = (SB.family == fam).values
                    da = pd.Series(a[mk]).groupby(SB.instance.values[mk]).transform(lambda v: v - v.mean())
                    db = pd.Series(TB[f"br{h}_{m}_d10"][mk]).groupby(SB.instance.values[mk]).transform(lambda v: v - v.mean())
                    log(f"  {m:5s} d10 one-step vs h={h:3s} {fam:4s}: r = {np.corrcoef(da, db)[0, 1]:+.3f} (n {mk.sum()})")
        log("  best one-step feature per metric (by |rA|) -> its r with the end effect and with the final stat (set A, B)")
        for m in METRICS:
            yn = f"1step_{m}_d10"
            j = np.nanargmax(np.abs(res1["R"][:, res1["CI"][(yn, "A", "real")]]))
            r = res1["rec"].iloc[j]
            v = (res1["sc"] if r["round"] == 1 else res1["sc2"]).feature(r["op"], r["i"], r["j"])
            vb = v[Bm["index"].values]
            out = []
            for tgt, idx_rows, vals in ((f"brend_{m}_d10", np.arange(len(SB)), TB[f"brend_{m}_d10"]),):
                for s in "AB":
                    mk = (SB.set == s).values
                    ya = pd.Series(vals[mk]).groupby(SB.instance.values[mk]).transform(lambda q: q - q.mean())
                    out.append(f"end d10 r{s} {np.corrcoef(vb[mk], ya)[0, 1]:+.3f}")
            for s in "AB":
                mk = ((S.set == s) & early).values
                ya = pd.Series(P[f"final_{m}_early"][mk]).groupby(S.instance.values[mk]).transform(lambda q: q - q.mean())
                out.append(f"final(early t) r{s} {np.corrcoef(v[mk], ya)[0, 1]:+.3f}")
            log(f"  {m:5s} {r['name'][:60]} (one-step rA {res1['R'][j, res1['CI'][(yn, 'A', 'real')]]:+.3f}): " + ", ".join(out))

    if not NO_GBM:
        # ---- nonlinear held-out check and choice value
        log("\n=== Nonlinear check: gradient-boosted trees on all single features, held-out instances")
        g1 = gbm_check(S, FX, Y1, one_names, "one-step", perms=1 if QUICK else 3)
        for g in g1:
            log(f"  {g['target']:18s} held-out r GEN {g['r_gen_heldout']:+.3f} (shuffled max |r| {g['null_gen_max']:.3f}); "
                f"real {g['r_real']:+.3f} (shuffled max {g['null_real_max']:.3f})")
        for m in METRICS:
            pd_ = {x: next(g["pred"] for g in g1 if g["target"] == f"1step_{m}_{x}") for x in ("d10", "d21")}
            ylev = np.column_stack([better(m, S[f"y1_{m}_k{k}"]) for k in range(3)])
            for fam in ("GEN", "real"):
                mk = (S.family == fam).values
                if not mk.any():
                    continue
                v, o = choice_value(S[mk], {k: v_[mk] for k, v_ in pd_.items()}, ylev[mk], S.instance.values[mk])
                log(f"  one-step {m:5s} {fam:4s}: choosing by the model gains {v:+.4g} over the best constant split; oracle {o:.4g}")
        if len(B):
            keep = [j for j, n_ in enumerate(br_names) if n_.startswith(("brend", "br9"))]
            gB = gbm_check(SB, FXB, YB[:, keep], [br_names[j] for j in keep], "branch", perms=1 if QUICK else 3)
            for g in gB:
                if g["target"].startswith(("brend", "br9")):
                    log(f"  {g['target']:18s} held-out r GEN {g['r_gen_heldout']:+.3f} (shuffled max |r| {g['null_gen_max']:.3f}); "
                        f"real {g['r_real']:+.3f} (shuffled max {g['null_real_max']:.3f})")
            for m in METRICS:
                pd_ = {x: next(g["pred"] for g in gB if g["target"] == f"brend_{m}_{x}") for x in ("d10", "d21")}
                ylev = Bm[[f"bend_{m}_k{k}" for k in range(3)]].to_numpy(float)
                for fam in ("GEN", "real"):
                    mk = (SB.family == fam).values
                    if not mk.any():
                        continue
                    v, o = choice_value(SB[mk], {k: v_[mk] for k, v_ in pd_.items()}, ylev[mk], SB.instance.values[mk])
                    log(f"  branch end {m:5s} {fam:4s}: choosing by the model gains {v:+.4g} over the best constant split; oracle {o:.4g}")

    instance_level(S, F0, REPO / "results/testbed/fixed")
    pd.concat([rep1.assign(family="one-step"), repP.assign(family="prognostic")]
              + ([repB.assign(family="branch")] if len(B) else [])).to_csv(OUT / "search_targets.csv", index=False)
    pd.concat([pr] + ([prB] if len(B) else [])).to_csv(OUT / "search_plants.csv", index=False)
    (OUT / "search.txt").write_text("\n".join(LOG) + "\n")
    log(f"wrote {OUT}/search.txt")
