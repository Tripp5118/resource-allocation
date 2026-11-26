"""FeCoNi design space and objective space under the per-property oracle
(ground_truth_models/.../per_property/, trained on measured rows only).

Usage: python analysis/fig_magnets_design_space.py [--out figures/fig_magnets_design_space_v2.png]
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_figures import (FIG_H_STANDARD, FIG_W_DOUBLE, GROUND_TRUTH, MAG_ELEMENTS, MAG_GT_DIR,
                           _draw_ternary_frame, _feconi_colors, _luminance_order, _panel_title,
                           _pareto_mask, _save, _style, _ternary_xy)

PER_PROPERTY = MAG_GT_DIR / "per_property"
RAW_DATA = GROUND_TRUTH / "data" / "FeNiCo_comp-prop.csv"


@_style(scale=1.0)
def make_figure(out_path):
    X = pd.read_csv(MAG_GT_DIR / "design_space_inputs.csv")[MAG_ELEMENTS].values
    preds = pd.read_csv(PER_PROPERTY / "design_space_predictions.csv")
    ms, loghc, loghv = preds["Ms"].values, preds["LogHC"].values, preds["LogHV"].values

    raw = pd.read_csv(RAW_DATA)
    measured = raw[["Ms", "Hc", "HV"]].notna()
    train = raw[measured.any(axis=1)]
    train_X = train[MAG_ELEMENTS].values / 100.0
    train_X /= np.where(train_X.sum(axis=1, keepdims=True) == 0, 1.0, train_X.sum(axis=1, keepdims=True))
    n_train = len(np.unique(train_X.round(4), axis=0))
    counts = {p: int(raw[p].notna().sum()) for p in ("Ms", "Hc", "HV")}

    ranges = [(v.min(), v.max()) for v in (ms, loghc, loghv)]
    colors = _feconi_colors(ms, loghc, loghv, *ranges)
    pareto = _pareto_mask(np.column_stack([ms, -loghc, loghv]))
    order = _luminance_order(colors)
    i_fe, i_co, i_ni = (MAG_ELEMENTS.index(e) for e in ("Fe", "Co", "Ni"))

    fig, axes = plt.subplots(2, 2, figsize=(FIG_W_DOUBLE, FIG_H_STANDARD * 2 + 0.4), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    tx, ty = _ternary_xy(X[:, i_fe], X[:, i_co], X[:, i_ni])
    ttx, tty = _ternary_xy(train_X[:, i_fe], train_X[:, i_co], train_X[:, i_ni])
    _draw_ternary_frame(ax_a)
    ax_a.scatter(tx[order], ty[order], c=colors[order], s=0.3, alpha=0.15, linewidths=0, zorder=1)
    ax_a.scatter(ttx, tty, c="#444444", s=5, alpha=0.6, linewidths=0, zorder=2)
    ax_a.scatter(tx[pareto], ty[pareto], c=colors[pareto], s=30, marker="*",
                 edgecolors="k", linewidths=0.3, zorder=4)
    ax_a.set_title(_panel_title("a", "FeCoNi — design space\n"
                                f"($n_{{ds}}={len(X):,}$, $n_{{tr}}={n_train}$ compositions)"))
    ax_a.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#aaaaaa", markeredgewidth=0,
               markersize=3, alpha=0.5, label="Design space"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#444444", markeredgewidth=0,
               markersize=5, label=f"Measured data ($M_s$ {counts['Ms']}, $H_c$ {counts['Hc']}, $H_V$ {counts['HV']} rows)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#888888", markeredgecolor="k",
               markeredgewidth=0.4, markersize=7, label="Pareto front"),
    ], loc="upper center", bbox_to_anchor=(0.5, 0.0), bbox_transform=ax_a.transAxes,
        fontsize="xx-small", framealpha=0.9, borderpad=0.4, handlelength=1.2)

    n_pf = int(pareto.sum())
    for ax, x, y, xlabel, ylabel, letter in [
        (ax_b, ms, -loghc, r"$M_s$", r"$-\log H_c$", "b"),
        (ax_c, ms, loghv, r"$M_s$", r"$\log H_V$", "c"),
        (ax_d, -loghc, loghv, r"$-\log H_c$", r"$\log H_V$", "d"),
    ]:
        ax.scatter(x[order], y[order], c=colors[order], s=1, alpha=0.25, linewidths=0)
        ax.scatter(x[pareto], y[pareto], c=colors[pareto], s=30, marker="*",
                   edgecolors="k", linewidths=0.2, zorder=5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(_panel_title(letter, f"FeCoNi — {xlabel} vs. {ylabel}\n"
                                          f"($n_{{pf}}={n_pf:,}$ Pareto points)"))
    ax_b.legend(handles=[
        Patch(facecolor=(0.8, 0.1, 0.1), label=r"R: $M_s$ ↑"),
        Patch(facecolor=(0.1, 0.65, 0.1), label=r"G: $\log H_V$ ↑"),
        Patch(facecolor=(0.15, 0.15, 0.80), label=r"B: $\log H_c$ ↓"),
    ], loc="upper right", fontsize="xx-small", framealpha=0.9, borderpad=0.4,
        handlelength=1.0, title="Color key", title_fontsize="xx-small")

    _save(fig, out_path, tight=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "figures" / "fig_magnets_design_space_v2.png")
    out = ap.parse_args().out
    out.parent.mkdir(exist_ok=True)
    make_figure(out)
