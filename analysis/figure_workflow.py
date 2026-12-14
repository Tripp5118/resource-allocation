"""Workflow figure of the methods (one iteration of a campaign). Output: paper/figures/workflow_v2.pdf

    .venv/bin/python analysis/figure_workflow.py

Redrawn to match the final experiments, in the layout of the hand-drawn figure of the submitted paper
(paper/figures/workflow.pdf, which is left as it is)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE, ORANGE, GREEN, GREY = ("#dbe8fb", "#5b8fd6"), ("#fde9cf", "#e0962f"), ("#dcefd9", "#6aa860"), ("#f3f3f3", "#bdbdbd")
fig, ax = plt.subplots(figsize=(10.2, 5.3))
ax.set_xlim(0, 102); ax.set_ylim(0, 53); ax.axis("off")

def box(x, y, w, h, head, body="", col=BLUE, fs=8.2, dashed=False, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=col[0], ec=col[1],
                                lw=1, ls="--" if dashed else "-", zorder=z))
    if body:
        ax.text(x + w / 2, y + h * 0.68, head, ha="center", va="center", fontsize=fs, fontweight="bold", zorder=z + 1)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=fs - 1.2, zorder=z + 1, linespacing=1.15)
    elif head:
        ax.text(x + w / 2, y + h / 2, head, ha="center", va="center", fontsize=fs, fontweight="bold", zorder=z + 1)
    return (x, y, w, h)


def arrow(p, q, dashed=False, col="k", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=1, color=col, ls="--" if dashed else "-",
                                 connectionstyle=f"arc3,rad={rad}", zorder=4))


mid = lambda b, side: {"l": (b[0], b[1] + b[3] / 2), "r": (b[0] + b[2], b[1] + b[3] / 2),
                       "t": (b[0] + b[2] / 2, b[1] + b[3]), "b": (b[0] + b[2] / 2, b[1])}[side]

# left: the campaign, shared by every strategy
box(1, 1, 62, 51, "", col=GREY, z=0)
ax.text(32, 49.3, "Campaign workflow", ha="center", fontsize=10.5, fontweight="bold")
ax.text(32, 46.9, "The same for every allocation strategy", ha="center", fontsize=8, style="italic", color="0.35")
gt = box(3.5, 38, 17.5, 7, "Ground truth models", "Stand in for\nexperiments", fs=7.8)
ps = box(23, 38, 17.5, 7, "Problem setup", "Design space, objectives,\nbudget and element stock", col=ORANGE, fs=7.8)
ini = box(42.5, 38, 17.5, 7, "Initial points", "5 compositions\nevaluated", col=GREEN, fs=7.8)
arrow(mid(gt, "r"), mid(ps, "l")); arrow(mid(ps, "r"), mid(ini, "l"))
box(3, 3, 58, 32.5, "", col=("#f9f9f9", "#8a8a8a"), dashed=True, z=1)
ax.text(32, 33, "One iteration of the campaign", ha="center", fontsize=8.3, style="italic", color="0.3")
w, h, X = 13, 9.4, [4.4, 18.6, 32.8, 47.0]
s1 = box(X[0], 20.5, w, h, "1. Constraints", "Budget, time and\nstock are updated", fs=7.2)
s2 = box(X[1], 20.5, w, h, "2. Surrogate", "One Gaussian\nprocess per\nobjective", fs=7.2)
s3 = box(X[2], 20.5, w, h, "3. State", "Campaign state:\nPareto front, hyper-\nvolume, uncertainty", fs=7.2)
s4 = box(X[3], 20.5, w, h, "4. Candidates", "EHVI and IVR\nbatches for each\nallocation", fs=7.2)
s5 = box(X[3], 6, w, h, "5. Allocation", "Chosen by the\nallocation\nstrategy", col=ORANGE, fs=7.2)
s6 = box(X[2], 6, w, h, "6. Evaluation", "Batch of two on\nthe ground truth\nmodel", fs=7.2)
s7 = box(X[1], 6, w, h, "7. Update", "Data, resources,\nhypervolume\nand NLPD", fs=7.2)
for a, b in [(s1, s2), (s2, s3), (s3, s4)]:
    arrow(mid(a, "r"), mid(b, "l"))
arrow(mid(s4, "b"), mid(s5, "t")); arrow(mid(s5, "l"), mid(s6, "r")); arrow(mid(s6, "l"), mid(s7, "r"))
cx = X[0] + w / 2
ax.plot([s7[0], cx], [10.7, 10.7], color="k", lw=1, zorder=4); arrow((cx, 10.7), mid(s1, "b"))

# right: how the allocation is chosen. The three kinds of strategy are alternatives, so no arrows join them.
box(66, 1, 35, 51, "", col=GREY, z=0)
ax.text(83.5, 49.3, "Allocation strategies", ha="center", fontsize=10.5, fontweight="bold")
ax.text(83.5, 46.9, "Choose how the batch of two is allocated", ha="center", fontsize=8, style="italic", color="0.35")
al = box(68.5, 37.5, 30, 7.5, "Three possible allocations", "2 EHVI   |   1 EHVI + 1 IVR   |   2 IVR", fs=8)
box(67.5, 10.3, 32, 24.6, "", col=("#f9f9f9", "#8a8a8a"), dashed=True, z=1)
ax.text(83.5, 32.6, "A campaign uses one strategy", ha="center", fontsize=8, style="italic", color="0.3")
fx = box(69, 25.3, 29, 6.2, "Fixed balances", "Exploitation only, random allocation\nat 12 to 75%, exploration only", col=GREEN, fs=7.8)
sc = box(69, 18.3, 29, 6.2, "Fixed schedules", "Exploration first, exploitation first,\ninitial exploration", col=GREEN, fs=7.8)
ad = box(69, 11.3, 29, 6.2, "Adaptive strategies", "Rule-based strategy, GP-Hedge,\nLLM agent, from the campaign state", col=ORANGE, fs=7.8)
ch = box(68.5, 3, 30, 4.6, "Chosen batch", col=BLUE)
arrow(mid(al, "b"), (83.5, 34.9)); arrow((83.5, 10.3), mid(ch, "t"))
arrow(mid(s4, "r"), mid(al, "l"), dashed=True, col=BLUE[1], rad=-0.25)
arrow(mid(ch, "l"), mid(s5, "r"), dashed=True, col=GREEN[1], rad=-0.15)
fig.savefig(Path(__file__).resolve().parents[1] / "paper/figures/workflow_v2.pdf", bbox_inches="tight", pad_inches=0.05)
print("wrote paper/figures/workflow_v2.pdf")
