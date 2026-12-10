"""Refit the campaign GP iteration by iteration from saved evaluations and record pool uncertainty and
hyperparameters, to see whether total uncertainty rises late and whether lengthscales shrink with it.

Writes figures/v2/replay_gp.csv (one row per run x iteration x objective) and prints a summary.
"""

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from resource_allocation.design_space import DesignSpace
from resource_allocation.experiments.config import EXPERIMENTS
from resource_allocation.gp_models import GPModelManager

REPO = Path(__file__).resolve().parents[1]
RUNS = {"Magnets-MAIN": [282, 1089, 4029], "MP-D_MAIN": [2024, 3741, 6788]}
STRATS = ["qEHVI", "Random", "JES-only"]
DTYPE = torch.double


def main():
    rows = []
    for problem, seeds in RUNS.items():
        cfg = EXPERIMENTS[problem]
        ds = DesignSpace(components=cfg["components"], step=cfg["step"], seed=cfg["setup_seed"], groups=cfg.get("groups"))
        bounds = torch.tensor(ds.get_bounds(), dtype=DTYPE)
        gpm = GPModelManager(bounds)
        pool = torch.tensor(ds.sample(5000, method="sobol", seed=cfg["setup_seed"]), dtype=DTYPE)
        for seed in seeds:
            for s in STRATS:
                f = REPO / f"results/v2/{problem}/seed_{seed}/{s}/{s}_evaluations.csv"
                e = pd.read_csv(f)
                X = e[[c for c in e.columns if c.startswith("x_")]].values
                Y = e[cfg["objective_names"]].values
                Y = (Y - Y[:5].mean(0)) / Y[:5].std(0).clip(1e-6)  # scale only; lengthscales are unaffected
                it = e.iteration.values
                for t in range(1, int(it.max()) + 2):
                    m = it < t
                    model = gpm.fit_model(torch.tensor(X[m]), torch.tensor(Y[m]))
                    _, std = gpm.predict(model, pool)
                    for k, gp in enumerate(model.models):
                        ls = gp.covar_module.base_kernel.lengthscale.detach().cpu().numpy().ravel() \
                            if hasattr(gp.covar_module, "base_kernel") else gp.covar_module.lengthscale.detach().cpu().numpy().ravel()
                        rows.append(dict(problem=problem, seed=seed, strategy=s, t=t, obj=k, n=int(m.sum()),
                                         pool_std=float(std[:, k].mean()), ls_geo=float(np.exp(np.log(ls).mean())),
                                         ls_min=float(ls.min()), noise=float(gp.likelihood.noise.item()),
                                         outputscale=float(gp.covar_module.outputscale.item()) if hasattr(gp.covar_module, "outputscale") else np.nan))
                print(problem, seed, s, "done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(REPO / "figures/v2/replay_gp.csv", index=False)
    print("\nmean pool posterior std (objective-averaged) and geometric-mean lengthscale at iterations 5, 15, 25, 40;"
          " std is relative to its value at iteration 5")
    for (p, s), g in R.groupby(["problem", "strategy"]):
        gg = g.groupby("t")[["pool_std", "ls_geo", "noise"]].mean()
        base = gg.pool_std.loc[5]
        print(f"  {p:13s} {s:9s} std " + " ".join(f"{gg.pool_std.loc[t] / base:5.2f}" for t in (5, 15, 25, 40) if t in gg.index)
              + " | lengthscale " + " ".join(f"{gg.ls_geo.loc[t]:5.2f}" for t in (5, 15, 25, 40) if t in gg.index)
              + " | noise " + " ".join(f"{gg.noise.loc[t]:.1e}" for t in (5, 40) if t in gg.index))


if __name__ == "__main__":
    main()
