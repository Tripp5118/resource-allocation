"""Checks for analysis/testbed.py (tests T1, T2, T4 in docs/testbed_log.md). Run: python analysis/testbed_tests.py
Each check prints PASS/FAIL with the largest difference found."""
import copy
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import testbed as tb  # noqa: E402
from botorch.utils.multi_objective.hypervolume import Hypervolume  # noqa: E402
from resource_allocation.acq_ucb import AcquisitionFunctionManager  # noqa: E402
from resource_allocation.gp_models import GPModelManager  # noqa: E402
from resource_allocation.oracle_metrics import OracleMetrics  # noqa: E402
from resource_allocation.pareto import pareto_mask  # noqa: E402


def report(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
    return ok


def advance(c, idx, n, k=1):
    """n iterations of the testbed loop with a fixed split, reusing the campaign's own managers (their state carries)."""
    model = c.fit(idx)
    for _ in range(n):
        b, *_ = c.options(model, idx)
        idx = np.concatenate([idx, b[k]])
        model = c.fit(idx)
    return idx, model


def t1(problem, inst):
    """Testbed batches and outcomes equal fresh paper-code objects called on the same data with the same seed."""
    c, _, idx = tb.load(problem, inst, 1)
    idx, model = advance(c, idx, 3)
    batches, opts, *_ = c.options(model, idx)
    # fresh managers, set up the way batched_runs.py does
    gpm = GPModelManager(bounds=c.bounds)
    torch.manual_seed(0)
    Yn = torch.tensor((c.Yobs[idx] - c.mean) / c.std)
    m2 = gpm.fit_model(torch.tensor(c.X[idx]), Yn)
    acq = AcquisitionFunctionManager(bounds=c.bounds, n_objectives=c.M, explore_acq=tb.EXPLORE, ucb_beta=2.0)
    torch.manual_seed(len(idx))
    avail = np.setdiff1d(np.arange(len(c.X)), idx)
    Ynd = Yn.to(tb.DEV)
    front, ref = acq.compute_pareto_front(Ynd)
    res = acq.compute_all_allocations(m2, front, ref, tb.MC, tb.Q, torch.tensor(c.X[avail]))
    dpts = max(float(np.abs(np.asarray(a.all_points) - np.asarray(b.all_points)).max()) for a, b in zip(opts, res.options))
    ok1 = report(f"T1 batches {problem} {inst}", dpts < 1e-9, f"max |point difference| over k=0,1,2 = {dpts:.2e}")
    # outcome: fresh OracleMetrics on the same data and model
    orc = OracleMetrics(c.X, c.Y, (c.Y - c.mean) / c.std, c.ref_raw)
    Yi = torch.as_tensor(c.Y[idx])
    hv = float(Hypervolume(ref_point=torch.as_tensor(c.ref_raw)).compute(Yi[pareto_mask(Yi)]))
    m = orc.compute(m2, gpm, c.X[idx], hv)
    mine = c.outcomes(model, idx)
    ref_vals = dict(HV=m["metric_hv_ratio"], NLPD=np.mean([m[f"metric_nlpd_obj{j}"] for j in range(c.M)]),
                    COV=np.mean([m[f"metric_cov90_obj{j}"] for j in range(c.M)]))
    d = max(abs(mine[k] - v) for k, v in ref_vals.items())
    ok2 = report(f"T1 outcomes {problem} {inst}", d < 1e-9, f"max |HV, NLPD, COV difference| = {d:.2e}")
    return ok1 and ok2


def t2(problem, inst, iters=10):
    """The main run's own split continued from the first branch point equals the main run; reruns are identical."""
    tb.ITERS, tb.BRANCH_AT = iters, (2,)
    with tempfile.TemporaryDirectory() as d:
        a = tb.run(problem, inst, 1, d, check=True)
        b = tb.run(problem, inst, 1, d, check=True)
    br = [x for x in a["branches"] if x["null"] == -1][0]
    t = br["t"]
    diffs = []
    for h in (2, 4):
        diffs += [abs(br[f"{h}_{m}"] - a["rows"][t + h][f"now_{m}"]) for m in ("HV", "NLPD", "COV")]
    diffs += [abs(br[f"end_{m}"] - a["final"][m]) for m in ("HV", "NLPD", "COV")]
    ok1 = report(f"T2 branch = main run {problem} {inst}", max(diffs) < 1e-9, f"max difference {max(diffs):.2e}")
    num = lambda r: np.array([v for k, v in sorted(r.items()) if isinstance(v, (int, float, np.floating, np.integer))], float)
    dr = max(np.nanmax(np.abs(num(x) - num(y))) for x, y in zip(a["rows"], b["rows"]))
    dbr = max(np.nanmax(np.abs(num(x) - num(y))) for x, y in zip(a["branches"], b["branches"]))
    ok2 = report(f"T2 rerun identical {problem} {inst}", max(dr, dbr) == 0, f"max difference rows {dr:.2e} branches {dbr:.2e}")
    tb.ITERS, tb.BRANCH_AT = 40, (2, 8, 16, 26)
    return ok1 and ok2


def t4(problem, inst):
    """features() reads only the data collected so far: replace the truth everywhere, and the observations at every
    unevaluated pool point, with garbage; every feature must be unchanged."""
    c, _, idx = tb.load(problem, inst, 1)
    idx, model = advance(c, idx, 3)
    hist = dict(src=["init"] * tb.INIT + ["qEHVI", "explore"] * 3, cum_var_red=0.3, hv_gain=[0.1], surprise=[1.0], sur_ivr=0.5, sur_q=0.5)
    def feats(cc):
        b, opts, front, ref, Yn = cc.options(model, idx)
        return tb.features(cc, model, idx, opts, front, ref, Yn, hist, [1, 1, 1])
    f0 = feats(c)
    g = copy.copy(c)
    rng = np.random.default_rng(5)
    g.Y = rng.normal(0, 1e3, c.Y.shape)
    out = np.setdiff1d(np.arange(len(c.X)), idx)
    g.Yobs = c.Yobs.copy(); g.Yobs[out] = rng.normal(0, 1e3, (len(out), c.M))
    g.oracle = None
    f1 = feats(g)
    diff = {k: abs(f0[k] - f1[k]) for k in f0 if not (np.isnan(f0[k]) and np.isnan(f1[k]))}
    worst = max(diff, key=diff.get)
    return report(f"T4 no truth in features {problem} {inst}", diff[worst] == 0 and f0.keys() == f1.keys(),
                  f"{len(f0)} features, largest change {worst} = {diff[worst]:.2e}")


def t3(res_dir):
    """Generator spread and what each fixed share gets. Passes when the best share differs between instances beyond
    seed noise: instance x share interaction in a two-way ANOVA on the final outcome, p < .01, for HV or NLPD, and no
    single share is best on more than 80% of instances."""
    import glob, pickle
    import pandas as pd
    from scipy import stats
    rows = []
    for f in glob.glob(os.path.join(res_dir, f"fixed_GEN_*_{seed}_*.pkl")):
        d = pickle.load(open(f, "rb"))
        _, _, inst, _, share = os.path.basename(f)[:-4].split("_")
        rows.append(dict(inst=int(inst), seed=int(seed), share=float(share), **d["desc"],
                         HV=d["final"]["HV"], NLPD=d["final"]["NLPD"], COV=d["final"]["COV"], sec=d["seconds"]))
    D = pd.DataFrame(rows)
    print(f"{len(D)} fixed-share runs, {D.inst.nunique()} instances, median {D.sec.median():.0f}s per run")
    desc = D.drop_duplicates("inst")
    print(f"dimension {desc.d.value_counts().sort_index().to_dict()}; trade-off strength rho {desc.rho.min():.2f}-{desc.rho.max():.2f} "
          f"(median {desc.rho.median():.2f}); hidden peaks present in {(desc.peaks > 0).sum()}/{len(desc)}; "
          f"noise {desc.noise.value_counts().sort_index().to_dict()}; bumps {desc.bumps.min()}-{desc.bumps.max()}")
    ok = False
    for m, sgn in (("HV", 1), ("NLPD", -1), ("COV", None)):
        D["y"] = D[m] * sgn if sgn else -np.abs(D[m] - 0.9)
        cell = D.groupby(["inst", "share"]).y.agg(["mean", "count"]).reset_index()
        # two-way ANOVA, equal cell sizes assumed (checked)
        n = cell["count"].min()
        g = D.y.mean()
        ai = D.groupby("inst").y.mean(); bs = D.groupby("share").y.mean()
        cm = D.groupby(["inst", "share"]).y.mean()
        I, J = len(ai), len(bs)
        ss_int = n * sum((cm[(i, s)] - ai[i] - bs[s] + g) ** 2 for i in ai.index for s in bs.index)
        ss_err = ((D.y - D.set_index(["inst", "share"]).index.map(cm).values) ** 2).sum()
        df_int, df_err = (I - 1) * (J - 1), len(D) - I * J
        F = (ss_int / df_int) / (ss_err / df_err)
        p = stats.f.sf(F, df_int, df_err)
        best = cm.unstack().idxmax(1)
        top = best.value_counts(normalize=True)
        gap = (cm.unstack().max(1) - cm.unstack().mean(1)).mean()
        print(f"  {m:4s}: best share per instance {best.value_counts().sort_index().to_dict()}; interaction F = {F:.2f}, "
              f"p = {p:.2g} (cells with {n} seeds); best minus average share, mean over instances {gap:.4f}; "
              f"mean by share {bs.round(4).to_dict()}")
        if m in ("HV", "NLPD") and p < 0.01 and top.max() <= 0.8:
            ok = True
    return report("T3 generator gives instance-dependent best shares", ok, "see lines above")


def t10_rule(problem, inst):
    """The policy's rule value equals the feature the search scored (mean over objectives of ehvi1_mu times that of
    ehvi1_sd), computed by features() on the same state."""
    c, _, idx = tb.load(problem, inst, 1)
    idx, model = advance(c, idx, 3)
    hist = dict(src=["init"] * tb.INIT + ["qEHVI", "explore"] * 3, cum_var_red=0.3, hv_gain=[0.1], surprise=[1.0], sur_ivr=0.5, sur_q=0.5)
    b, opts, front, ref, Yn = c.options(model, idx)
    f = tb.features(c, model, idx, opts, front, ref, Yn, hist, [1, 1, 1])
    want = np.mean([f[f"ehvi1_mu{m}"] for m in range(c.M)]) * np.mean([f[f"ehvi1_sd{m}"] for m in range(c.M)])
    got = tb.cheap_explore_value(c, model, opts)
    return report(f"T10 rule value = scored feature {problem} {inst}", abs(want - got) < 1e-9, f"{got:.6g} vs {want:.6g}")


def t10(policy_dir, fixed_dir):
    """Rule vs every fixed share, per outcome. Unit = generated instance (mean over its seeds) or real problem (mean
    over seeds). Paired t-test across units; the best fixed share per outcome was fixed from the T3 runs."""
    import glob, pickle
    import pandas as pd
    from scipy import stats
    rows = []
    for f in glob.glob(os.path.join(policy_dir, "*.pkl")) + glob.glob(os.path.join(fixed_dir, "fixed_[MS]*.pkl")):
        d = pickle.load(open(f, "rb"))
        parts = os.path.basename(f)[:-4].split("_")
        kind, prob, inst, seed = parts[0], parts[1], int(parts[2]), int(parts[3])
        arm = "rule" if kind == "policy" else f"share {float(parts[4]):g}"
        unit = f"{prob}_{inst}" if prob == "GEN" else prob
        y = d["final"]
        rows.append(dict(unit=unit, seed=seed, arm=arm, HV=y["HV"], NLPD=-y["NLPD"], COV=-abs(y["COV"] - 0.9), NLPDraw=y["NLPD"], COVraw=y["COV"],
                         share=np.mean(d["ks"]) / 2))
    D = pd.DataFrame(rows)
    print(f"{len(D)} runs, {D.unit.nunique()} units; rule's realized IVR share {D[D.arm == 'rule'].share.mean():.2f}")
    best = {"HV": "share 0", "NLPD": "share 1", "COV": "share 1"}  # from T3 means
    for m in ("HV", "NLPD", "COV"):
        U = D.groupby(["unit", "arm"])[m].mean().unstack()
        for arm in [a for a in U.columns if a != "rule"]:
            d = (U["rule"] - U[arm]).dropna()
            t, p = stats.ttest_1samp(d, 0)
            tag = "  <- best fixed share (T3)" if arm == best[m] else ""
            print(f"  {m:4s} rule - {arm:10s}: {d.mean():+.4f} +- {d.std(ddof=1) / np.sqrt(len(d)):.4f} (n {len(d)}, p {p:.2g}){tag}")
    # Per problem, against the best fixed share: real problems paired by seed, generated instances paired by instance.
    # Raw values (NLPD as lower-is-better, COV as the coverage itself) so the numbers read directly.
    print("\nPer problem, rule vs best fixed share (mean +- SEM of the paired difference; paired t-test)")
    D["prob"] = D.unit.str.split("_").str[0]
    for prob in ["Magnets", "MP-D", "SYN-PEAKS", "GEN"]:
        P = D[D.prob == prob]
        key = "seed" if prob != "GEN" else "unit"
        for m, raw in (("HV", "HV"), ("NLPD", "NLPDraw"), ("COV", "COVraw")):
            U = P.groupby([key, "arm"])[m].mean().unstack()
            R = P.groupby([key, "arm"])[raw].mean().unstack()
            if "rule" not in U or best[m] not in U: continue
            d = (U["rule"] - U[best[m]]).dropna()
            t, p = stats.ttest_1samp(d, 0)
            print(f"  {prob:9s} {m:4s} rule {R['rule'].mean():.4f} vs {best[m]} {R[best[m]].mean():.4f}: "
                  f"oriented diff {d.mean():+.4f} +- {d.std(ddof=1) / np.sqrt(len(d)):.4f} (n {len(d)}, p {p:.2g})")
    return D


def fixed_summary(res_dir, seed="*"):
    """Fixed-share runs with one seed (UCB test bed): mean outcome by share, the best share per instance, and the gap
    between each instance's best share and the share that is best on average (an upper bound on what choosing the
    share per instance could add, inflated by seed noise because the same run picks and scores)."""
    import glob, pickle
    import pandas as pd
    rows = []
    for f in glob.glob(os.path.join(res_dir, f"fixed_GEN_*_{seed}_*.pkl")):
        d = pickle.load(open(f, "rb"))
        _, _, inst, _, share = os.path.basename(f)[:-4].split("_")
        y = d["final"]
        rows.append(dict(inst=int(inst), share=float(share), HV=y["HV"], NLPD=-y["NLPD"], COV=-abs(y["COV"] - 0.9)))
    D = pd.DataFrame(rows)
    print(f"{len(D)} fixed-share runs, {D.inst.nunique()} instances")
    for m in ("HV", "NLPD", "COV"):
        U = D.pivot_table(index="inst", columns="share", values=m)
        best_avg = U.mean().idxmax()
        gap = U.max(1) - U[best_avg]
        print(f"  {m:4s} (larger is better) mean by share {U.mean().round(4).to_dict()}; best on average {best_avg:g}; "
              f"best per instance {U.idxmax(1).value_counts().sort_index().to_dict()}; "
              f"per-instance best minus share {best_avg:g}: {gap.mean():.4f} +- {gap.std(ddof=1) / np.sqrt(len(gap)):.4f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["FIXED"]:
        fixed_summary(*sys.argv[2:4]); sys.exit()
    if sys.argv[1:2] == ["T10results"]:
        t10(sys.argv[2], sys.argv[3]); sys.exit()
    if sys.argv[1:2] == ["T10"]:
        t10_rule("GEN", 3); t10_rule("GEN", 7); sys.exit()
    if sys.argv[1:2] == ["T3"]:
        t3(sys.argv[2]); sys.exit()
    which = sys.argv[1:] or ["T1", "T2", "T4"]
    ok = True
    probs = [("GEN", 3)] if "--gen-only" in sys.argv else [("GEN", 3), ("MP-D", 0)] if "--mpd" in sys.argv else [("GEN", 3), ("Magnets", 0)]
    for p, i in probs:
        if "T1" in which: ok &= t1(p, i)
        if "T4" in which: ok &= t4(p, i)
        if "T2" in which: ok &= t2(p, i, 10 if p == "GEN" else 8)
    print("ALL PASS" if ok else "SOME FAILED")
