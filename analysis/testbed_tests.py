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
    acq = AcquisitionFunctionManager(bounds=c.bounds, n_objectives=c.M, explore_acq="varred")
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
    for f in glob.glob(os.path.join(res_dir, "fixed_GEN_*.pkl")):
        d = pickle.load(open(f, "rb"))
        _, _, inst, seed, share = os.path.basename(f)[:-4].split("_")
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


if __name__ == "__main__":
    if sys.argv[1:2] == ["T3"]:
        t3(sys.argv[2]); sys.exit()
    which = sys.argv[1:] or ["T1", "T2", "T4"]
    ok = True
    for p, i in (("GEN", 3), ("Magnets", 0)):
        if "T1" in which: ok &= t1(p, i)
        if "T4" in which: ok &= t4(p, i)
        if "T2" in which: ok &= t2(p, i, 10 if p == "GEN" else 8)
    print("ALL PASS" if ok else "SOME FAILED")
