"""Cache the full pool, its oracle values and true Pareto mask for one problem (used by the resource screens).

Usage: python analysis/screen_pool.py Magnets-MAIN  -> results/screens/pool_Magnets.npz
"""
import sys
from pathlib import Path

import numpy as np
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume

from resource_allocation.design_space import DesignSpace
from resource_allocation.experiments.config import EXPERIMENTS
from resource_allocation.pareto import pareto_mask
from resource_allocation.truth_interface import TruthModelEvaluator

REPO = Path(__file__).resolve().parents[1]
name = sys.argv[1]
cfg = EXPERIMENTS[name]
ds = DesignSpace(components=cfg["components"], step=cfg["step"], seed=cfg["setup_seed"], groups=cfg.get("groups"))
P = lambda v: str(REPO / v) if isinstance(v, str) else v  # synthetic problems pass the function object itself
ev = TruthModelEvaluator(model_path=P(cfg["model_path"]), x_scaler_path=P(cfg["x_scaler_path"]),
                         y_scaler_path=P(cfg["y_scaler_path"]), postprocess_outputs=cfg["postprocess_fn"],
                         normalize_outputs=False)
X = np.asarray(ds.space, dtype=float)
Y = ev.evaluate(X).y
ref = Y.min(axis=0) - cfg["ref_point_margin"]
pm = pareto_mask(torch.as_tensor(Y, dtype=torch.double)).numpy()
max_hv = float(Hypervolume(ref_point=torch.as_tensor(ref)).compute(torch.as_tensor(Y[pm])))
out = REPO / "results/screens"
out.mkdir(parents=True, exist_ok=True)
np.savez(out / f"pool_{name.split('_')[0].split('-MAIN')[0]}.npz", X=X, Y=Y, ref=ref, pareto=pm, max_hv=max_hv,
         elements=np.array([c[0] for c in cfg["components"]]))
print(f"{name}: pool {len(X)}, Pareto {pm.sum()}, max HV {max_hv:.4f}")
