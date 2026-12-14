"""Design and objective spaces of the three problems in one figure. Output: paper/figures/fig3_design_space.png

    PYTHONPATH=../resource-allocation-stock/src .venv/bin/python analysis/figure_design_spaces.py

Panels a to f are the figure of the submitted paper, drawn by make_fig3_design_space in paper_figures_v1.py (the
figure script of the submitted paper, restored from commit 54b1c59c). Panels g and h add the synthetic problem in
the same style: the five-component design space as an affine projection, and the two objectives, each with the
Pareto front as stars.
ponytail: the old function is reused by editing its source text (one more row, two more panels) instead of
copying its 130 lines; if that function is ever changed, copy it here and edit it directly."""
import inspect
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_figures_v1 as v1
from resource_allocation.experiments.config import EXPERIMENTS, _PEAKS_GRID
from resource_allocation.pareto import pareto_mask

f = EXPERIMENTS["SYN-PEAKS_MAIN"]["model_path"]
v1.SYN_X = np.asarray(_PEAKS_GRID, dtype=float)
v1.SYN_Y = f.predict(v1.SYN_X)
v1.SYN_PF = pareto_mask(torch.as_tensor(v1.SYN_Y)).numpy()

EXTRA = '''
    ax_b.set_box_aspect(0.95)      # as wide as the plots of the other rows, centred in its half of the row
    syn_v = _ngon_vertices(SYN_X.shape[1])
    syn_xlim, syn_ylim = _ngon_limits(SYN_X, syn_v)
    syn_q = (np.argsort(np.argsort(SYN_Y[:, 0])) / (len(SYN_Y) - 1)).reshape(-1, 1)      # rank of objective 1, 0 to 1
    syn_colors = np.clip(RHEA_LOW_COLOR + syn_q * (RHEA_HIGH_COLOR - RHEA_LOW_COLOR), 0.0, 1.0)
    syn_2d = SYN_X @ syn_v
    order = _luminance_order(syn_colors)
    _draw_ngon_frame(ax_g, syn_v, ["A", "B", "C", "D", "E"], syn_xlim, syn_ylim)
    ax_g.scatter(syn_2d[order, 0], syn_2d[order, 1], c=syn_colors[order], s=4, alpha=0.6, linewidths=0, zorder=1)
    ax_g.set_xlim(*syn_xlim); ax_g.set_ylim(*syn_ylim)
    ax_g.scatter(syn_2d[SYN_PF, 0], syn_2d[SYN_PF, 1], c=syn_colors[SYN_PF], s=40, marker="*", edgecolors="k", linewidths=0.3, zorder=4)
    ax_g.set_title(_panel_title("g", "Synthetic — design space\\n" f"($n_{{ds}}={len(SYN_X):,}$)"))
    ax_h.scatter(SYN_Y[order, 0], SYN_Y[order, 1], c=syn_colors[order], s=2, alpha=0.5, linewidths=0)
    ax_h.scatter(SYN_Y[SYN_PF, 0], SYN_Y[SYN_PF, 1], c=syn_colors[SYN_PF], s=60, marker="*", edgecolors="k", linewidths=0.3, zorder=5)
    ax_h.set_xlabel("Objective 1"); ax_h.set_ylabel("Objective 2")
    ax_h.set_title(_panel_title("h", "Synthetic — objective space\\n" f"($n_{{pf}}={int(SYN_PF.sum()):,}$ Pareto points)"))
'''
src = inspect.getsource(v1)
src = src[src.index("def make_fig3_design_space"):src.index("# Figure 4: baseline")]
src = src[:src.rindex("# ====")]
# three rows of three: a b (refractory) and a free cell, then c d e, then f g h, so the figure is about as wide as it is tall
for a, b in [("figsize=(FIG_W_DOUBLE, FIG_H_STANDARD * 3 + 0.8)", "figsize=(10.2, 10.4)"), ("fig.add_gridspec(3, 2)", "fig.add_gridspec(3, 6)"),
             ("gs[0, 0])", "gs[0, 0:3])"), ("gs[0, 1])", "gs[0, 3:6])"), ("gs[1, 0])", "gs[1, 0:2])"), ("gs[1, 1])", "gs[1, 2:4])"),
             ("    ax_e = fig.add_subplot(gs[2, 0])\n", "    ax_e = fig.add_subplot(gs[1, 4:6])\n"),
             ("    ax_f = fig.add_subplot(gs[2, 1])\n", "    ax_f = fig.add_subplot(gs[2, 0:2])\n    ax_g = fig.add_subplot(gs[2, 2:4])\n    ax_h = fig.add_subplot(gs[2, 4:6])\n"),
             ("    _save(fig, out_dir", EXTRA + "    _save(fig, out_dir")]:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
exec(src, v1.__dict__)
with v1._style(scale=1.0):
    v1.make_fig3_design_space(None, Path(__file__).resolve().parents[1] / "paper/figures")
print(f"{len(v1.SYN_X)} synthetic compositions, {int(v1.SYN_PF.sum())} on the Pareto front")
