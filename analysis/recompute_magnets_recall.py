"""Recompute Pareto recall and HV ratio for every magnets run against the full 331,227-point pool.

The campaign oracle scored these against a 5,000-point Sobol sample of the pool, so recall was ~0 and the
HV denominator was the sample's front. Writes figures/v2/magnets_recall_full.csv (per run, final iteration)
and prints strategy means per problem.
"""

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume

from resource_allocation.design_space import DesignSpace
from resource_allocation.experiments.config import EXPERIMENTS
from resource_allocation.oracle_metrics import _keys
from resource_allocation.pareto import pareto_mask
from resource_allocation.truth_interface import TruthModelEvaluator

REPO = Path(__file__).resolve().parents[1]
cfg = EXPERIMENTS["Magnets-MAIN"]
ds = DesignSpace(components=cfg["components"], step=cfg["step"], seed=cfg["setup_seed"], groups=cfg.get("groups"))
ev = TruthModelEvaluator(model_path=str(REPO / cfg["model_path"]), x_scaler_path=str(REPO / cfg["x_scaler_path"]),
                         y_scaler_path=str(REPO / cfg["y_scaler_path"]), postprocess_outputs=cfg["postprocess_fn"],
                         normalize_outputs=False)
Y_full = ev.evaluate(ds.space).y
ref = Y_full.min(axis=0) - cfg["ref_point_margin"]
pm = pareto_mask(torch.as_tensor(Y_full, dtype=torch.double)).numpy()
max_hv = float(Hypervolume(ref_point=torch.as_tensor(ref)).compute(torch.as_tensor(Y_full[pm])))
keys = _keys(ds.space[pm])
print(f"pool {len(ds.space)}, true Pareto points {pm.sum()}, max HV {max_hv:.4f}")

rows = []
for f in sorted(glob.glob(str(REPO / "results/v2/Magnets-*/seed_*/*/*_evaluations.csv"))):
    parts = f.split("/")
    problem, seed, strat = parts[-4], parts[-3], parts[-2]
    e = pd.read_csv(f)
    X = e[[c for c in e.columns if c.startswith("x_")]].values
    conv = pd.read_csv(f.replace("_evaluations.csv", "_convergence.csv"))
    rows.append(dict(problem=problem, seed=seed, strategy=strat,
                     recall_full=len(keys & _keys(X)) / len(keys),
                     hv_ratio_full=conv.total_hypervolume.iloc[-1] / max_hv,
                     hv_ratio_logged=conv.metric_hv_ratio.iloc[-1]))
R = pd.DataFrame(rows)
R.to_csv(REPO / "figures/v2/magnets_recall_full.csv", index=False)
print(R.groupby(["problem", "strategy"])[["recall_full", "hv_ratio_full", "hv_ratio_logged"]].mean().round(4).to_string())
