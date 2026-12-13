"""Design-space figure for the synthetic problem (skeleton section 5.1). Output: paper/figures/fig_design_synthetic.png

    PYTHONPATH=../resource-allocation-stock/src .venv/bin/python analysis/figure_synthetic.py

Left: the two objectives of every composition, with the Pareto front and the compositions on or next to a peak marked.
Right: both objectives along a straight line of compositions through one peak centre, with the grid compositions near
the line marked, to show that a peak is about as wide as the grid spacing."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from resource_allocation.design_space import DesignSpace  # noqa: F401  (config builds the grid)
from resource_allocation.experiments.config import EXPERIMENTS, _PEAKS_GRID
from resource_allocation.pareto import pareto_mask

REPO = Path(__file__).resolve().parents[1]
f = EXPERIMENTS["SYN-PEAKS_MAIN"]["model_path"]
grid = np.asarray(_PEAKS_GRID, dtype=float)
Y = f.predict(grid)
peaks = np.array(f.peaks)
front = pareto_mask(torch.as_tensor(Y)).numpy()
near = (np.linalg.norm(grid[:, None] - peaks[None], axis=-1) <= 0.0708).any(1)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3))
ax[0].scatter(Y[:, 0], Y[:, 1], s=2, color="0.75", rasterized=True, label="all compositions")
ax[0].scatter(Y[front, 0], Y[front, 1], s=9, color="tab:blue", label="Pareto front")
ax[0].scatter(Y[near, 0], Y[near, 1], s=14, facecolors="none", edgecolors="tab:red", lw=0.8, label="on or next to a peak")
ax[0].set_xlabel("objective 1"); ax[0].set_ylabel("objective 2"); ax[0].legend(frameon=False, fontsize=7)
c = peaks[0]
d = grid[np.argsort(np.linalg.norm(grid - c, axis=1))[40]] - c          # a direction toward another grid composition
d /= np.linalg.norm(d)
t = np.linspace(-0.35, 0.35, 400)
line = c + t[:, None] * d
ok = (line >= -1e-9).all(1)
Yl = f.predict(line[ok])
ax[1].plot(t[ok], Yl[:, 0], color="tab:blue", label="objective 1")
ax[1].plot(t[ok], Yl[:, 1], color="tab:orange", label="objective 2")
ax[1].axvspan(-0.0708, 0.0708, color="0.9", lw=0)
ax[1].set_xlabel("distance from the peak centre along a line of compositions")
ax[1].set_ylabel("objective value"); ax[1].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(REPO / "paper/figures/fig_design_synthetic.png", dpi=200)
print(f"{len(grid)} compositions, {front.sum()} on the Pareto front, {near.sum()} on or next to a peak")
