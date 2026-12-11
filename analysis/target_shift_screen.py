"""Offline screen for a target change: does exploring earlier give a better start on a goal the campaign never aimed at?

For each finished v4 run (MAIN problems, all strategies, 25 seeds) and cut point T (iterations 20 and 40):
  1. take the points evaluated up to iteration T and refit the campaign GP on them (as analysis/final_metrics.py does);
  2. define a shifted goal by flipping the direction of one objective (each objective in turn, results averaged);
  3. score the start the campaign gives on that goal, against the oracle on the held-out set:
     found_HV   = HV of the evaluated points on the shifted goal / the shifted goal's maximum HV (what is already in hand)
     model_HV   = HV of the true values at the front the GP predicts for the shifted goal / maximum (how well the model
                  could point to the new front with no further experiments)
If runs that explored more give clearly higher model_HV or found_HV, exploring now pays off later when the goal
changes, so the two acquisitions are complements under a target change. Output: figures/v4/target_shift_screen.txt
    PYTHONPATH=../resource-allocation-stock/src .venv/bin/python analysis/target_shift_screen.py"""
import glob, sys
import multiprocessing as mp
from pathlib import Path
import numpy as np, pandas as pd, torch
from botorch.utils.multi_objective.hypervolume import Hypervolume

sys.path.insert(0, str(Path(__file__).parent))
import final_metrics as FM  # noqa: E402
from resource_allocation.gp_models import DTYPE, GPModelManager  # noqa: E402
from resource_allocation.pareto import pareto_mask  # noqa: E402

PROBS = ["Magnets-MAIN", "MP-D_MAIN", "SYN-PEAKS_MAIN"]
CUTS = [20, 40]


def hv(Y, ref):
    Y = torch.as_tensor(Y, dtype=DTYPE)
    keep = (Y > torch.as_tensor(ref, dtype=DTYPE)).all(1)
    Y = Y[keep]
    return float(Hypervolume(ref_point=torch.as_tensor(ref, dtype=DTYPE)).compute(Y[pareto_mask(Y)])) if len(Y) else 0.0


def score(f):
    S = FM._S["s"]; o = S["oracle"]
    e = pd.read_csv(f)
    xc = [c for c in e.columns if c.startswith("x_")]; yc = S["cfg"]["objective_names"]
    Xt = np.asarray(o.X_test, dtype=float); Yt = np.asarray(o.Y_test_raw, dtype=float)
    conv = pd.read_csv(f.replace("_evaluations", "_convergence")).query("iteration >= 1")
    out = []
    for T in CUTS:
        s = e[e.iteration <= T]
        X, Y = s[xc].values.astype(float), s[yc].values.astype(float)
        torch.manual_seed(0)
        gpm = GPModelManager(bounds=S["bounds"])
        model = gpm.fit_model(torch.tensor(X), torch.tensor((Y - S["norm"]["mean"]) / S["norm"]["std"]))
        dev = next(model.parameters()).device
        with torch.no_grad():
            mu = np.concatenate([model.posterior(torch.as_tensor(Xt[i:i + 4096], dtype=DTYPE, device=dev)).mean.cpu().numpy()
                                 for i in range(0, len(Xt), 4096)]) * S["norm"]["std"] + S["norm"]["mean"]
        fh, mh = [], []
        for j in range(len(yc)):
            flip = np.ones(len(yc)); flip[j] = -1
            Yt2, Y2, mu2 = Yt * flip, Y * flip, mu * flip
            ref = Yt2.min(0) - 0.1 * (Yt2.max(0) - Yt2.min(0))
            top = hv(Yt2, ref)
            fh.append(hv(Y2, ref) / top)
            mh.append(hv(Yt2[pareto_mask(torch.as_tensor(mu2)).numpy()], ref) / top)
        out.append(dict(strategy=f.split("/")[-2], seed=f.split("/")[-3], T=T, share=conv[conv.iteration <= T].selected_n_exp.sum() / (2 * min(T, len(conv))),
                        found_HV=np.mean(fh), model_HV=np.mean(mh)))
    return out


if __name__ == "__main__":
    rows = []
    for p in PROBS:
        files = [f for f in sorted(glob.glob(f"{FM.REPO}/results/v4/{p}/seed_*/*/*_evaluations.csv")) if FM.finished(f, p)]
        with mp.get_context("spawn").Pool(6, initializer=FM._init, initargs=(p,)) as pool:
            for r in pool.map(score, files):
                rows += [dict(problem=p, **x) for x in r]
        print(p, len(files), "runs", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(FM.REPO / "figures/v4/target_shift_screen.csv", index=False)
    lines = [__doc__.split("\n")[0], ""]
    for (p, T), g in D.groupby(["problem", "T"]):
        t = g.groupby("strategy")[["share", "found_HV", "model_HV"]].mean().sort_values("share")
        lines += [f"=== {p}, start at iteration {T}", t.round(3).to_string(),
                  f"  Spearman with IVR share over runs: found_HV {g[['share','found_HV']].corr('spearman').iloc[0,1]:+.2f}, "
                  f"model_HV {g[['share','model_HV']].corr('spearman').iloc[0,1]:+.2f}", ""]
    Path(FM.REPO / "figures/v4/target_shift_screen.txt").write_text("\n".join(lines))
    print("\n".join(lines))
