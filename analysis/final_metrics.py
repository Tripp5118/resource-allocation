"""Final metrics including the last batch.

The logged convergence rows are computed before each iteration's batch is evaluated, so the last logged row
leaves out the final batch. This refits the campaign GP on every evaluated point of a finished run and scores it
with the same oracle the run used (same design space, normalization, reference point and test set; set up in the
same order as run_campaign so the Sobol draws match).

Run with the stock worktree's src on PYTHONPATH (it has the five-component SYN-PEAKS; non-stock behaviour is
unchanged):
  PYTHONPATH=../resource-allocation-stock/src .venv/bin/python analysis/final_metrics.py results/v4 [problems...]
Writes <results dir>/final_metrics.csv. `--check` instead refits on all but the last batch for a few runs and
compares with the logged final row, which should match.
"""
import glob
import sys
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume

from resource_allocation.batched_runs import compute_normalization_params
from resource_allocation.design_space import DesignSpace
from resource_allocation.experiments.config import EXPERIMENTS
from resource_allocation.gp_models import DTYPE, GPModelManager
from resource_allocation.oracle_metrics import OracleMetrics
from resource_allocation.pareto import pareto_mask
from resource_allocation.truth_interface import TruthModelEvaluator

REPO = Path(__file__).resolve().parents[1]
_S = {}


def setup(exp):
    cfg = EXPERIMENTS[exp]
    P = lambda v: str(REPO / v) if isinstance(v, str) else v
    np.random.seed(cfg["setup_seed"]); torch.manual_seed(cfg["setup_seed"])
    ds = DesignSpace(components=cfg["components"], step=cfg["step"], seed=cfg["setup_seed"], groups=cfg.get("groups"))
    norm = compute_normalization_params(ds, P(cfg["model_path"]), P(cfg["x_scaler_path"]), P(cfg["y_scaler_path"]),
                                        cfg["postprocess_fn"], n_samples=100, objective_names=cfg["objective_names"])
    ev = TruthModelEvaluator(model_path=P(cfg["model_path"]), x_scaler_path=P(cfg["x_scaler_path"]),
                             y_scaler_path=P(cfg["y_scaler_path"]), postprocess_outputs=cfg["postprocess_fn"],
                             normalize_outputs=False)
    Y_full = ev.evaluate(ds.space).y
    ref = np.min(Y_full, axis=0) - cfg["ref_point_margin"]
    X_test = ds.space if len(ds.space) <= 20000 else ds.sample(5000, method="sobol", seed=cfg["setup_seed"])
    Y_test = Y_full if X_test is ds.space else ev.evaluate(X_test).y
    oracle = OracleMetrics(X_test, Y_test, (Y_test - norm["mean"]) / norm["std"], ref, X_pool=ds.space, Y_pool=Y_full)
    return dict(cfg=cfg, norm=norm, ref=ref, oracle=oracle, bounds=torch.tensor(ds.get_bounds(), dtype=DTYPE))


def score(f, drop_last=False):
    S = _S["s"]
    e = pd.read_csv(f)
    if drop_last:
        e = e[e.iteration < e.iteration.max()]
    xc = [c for c in e.columns if c.startswith("x_")]
    yc = S["cfg"]["objective_names"]
    X, Y = e[xc].values.astype(float), e[yc].values.astype(float)
    torch.manual_seed(0)
    gpm = GPModelManager(bounds=S["bounds"])
    model = gpm.fit_model(torch.tensor(X), torch.tensor((Y - S["norm"]["mean"]) / S["norm"]["std"]))
    Yt = torch.as_tensor(Y, dtype=DTYPE)
    hv = float(Hypervolume(ref_point=torch.as_tensor(S["ref"], dtype=DTYPE)).compute(Yt[pareto_mask(Yt)]))
    m = S["oracle"].compute(model, gpm, X, hv)
    k = len(yc)
    return dict(strategy=f.split("/")[-2], seed=int(f.split("/")[-3].split("_")[1]), n_eval=len(e),
                HV=m["metric_hv_ratio"], NLPD=np.mean([m[f"metric_nlpd_obj{j}"] for j in range(k)]),
                cov90=np.mean([m[f"metric_cov90_obj{j}"] for j in range(k)]),
                front_NLPD=np.mean([m[f"metric_nlpd_front_obj{j}"] for j in range(k)]),
                inferred_HV=m["metric_inferred_hv_ratio"], file=f)


def _init(exp):
    _S["s"] = setup(exp)


def finished(f, exp):
    """A run is finished when the campaign printed its metadata and has all its evaluations, or for event
    problems when its last convergence row has been written; use the evaluation count of the full budget."""
    n = len(pd.read_csv(f))
    full = EXPERIMENTS[exp]["init_n"] + EXPERIMENTS[exp]["iters"] * EXPERIMENTS[exp]["total_batch_size"]
    # stock runs end early when the feasible pool runs out; call only on stock folders whose queues are done
    return n == full or "BUDGET" in exp or "DUAL" in exp or "/stock_" in f


if __name__ == "__main__":
    root, args = sys.argv[1], sys.argv[2:]
    check = "--check" in args
    probs = [a for a in args if a != "--check"] or sorted({Path(p).name for p in glob.glob(f"{root}/*") if Path(p).is_dir()})
    rows = []
    for exp in probs:
        files = sorted(glob.glob(f"{REPO / root}/{exp}/seed_*/*/*_evaluations.csv"))
        files = [f for f in files if finished(f, exp)]
        if check:
            files = files[:: max(1, len(files) // 6)][:6]
        with mp.get_context("spawn").Pool(4, initializer=_init, initargs=(exp,)) as pool:
            out = pool.starmap(score, [(f, check) for f in files])
        for r in out:
            r["problem"] = exp
            if check:
                c = pd.read_csv(r["file"].replace("_evaluations", "_convergence")).dropna(subset=["metric_hv_ratio"]).iloc[-1]
                k = len(EXPERIMENTS[exp]["objective_names"])
                r["HV_logged"] = c.metric_hv_ratio
                r["NLPD_logged"] = np.mean([c[f"metric_nlpd_obj{j}"] for j in range(k)])
        rows += out
        print(exp, len(out), "runs", flush=True)
    D = pd.DataFrame(rows)
    if check:
        print(D[["problem", "strategy", "seed", "n_eval", "HV", "HV_logged", "NLPD", "NLPD_logged"]].round(4).to_string())
    else:
        D.to_csv(REPO / root / "final_metrics.csv", index=False)
        print(D.groupby(["problem", "strategy"])[["HV", "NLPD", "cov90"]].mean().round(3).to_string())
