"""Composition overlap of the Fe-Co-Ni ground truth data (referee 2, comment 4). Output: paper/figures/fig_truth_overlap.pdf

    .venv/bin/python analysis/figure_overlap.py

Reads figures/ground_truth/fe_co_ni_checks.txt. Plot a: share of the test rows of the random split whose composition
is also in the training set. Plot b: R2 with the random split and with compositions kept together."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
d = json.loads((REPO / "figures/ground_truth/fe_co_ni_checks.txt").read_text())["properties"]
names = {"Ms": "Saturation\nMagnetization", "LogHc": "Coercivity\n(Log)", "LogHv": "Hardness\n(Log)"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(5.2, 2.5))
x = range(len(names))
shared = [100 * d[k]["random_split"]["test_rows_whose_composition_is_in_train"] for k in names]
ax[0].bar(x, shared, 0.6, color="tab:red", label="Composition also in the training set")
ax[0].bar(x, [100 - s for s in shared], 0.6, bottom=shared, color="0.8", label="Composition not in the training set")
ax[0].set_ylabel("Test Rows of the Random Split (%)"); ax[0].set_ylim(0, 128); ax[0].set_yticks([0, 25, 50, 75, 100])
ax[0].legend(frameon=False, fontsize=6, loc="upper center")
ax[1].bar([i - 0.2 for i in x], [d[k]["random_split"]["r2"] for k in names], 0.4, color="tab:blue", label="Random split")
ax[1].bar([i + 0.2 for i in x], [d[k]["grouped_cv"]["r2"] for k in names], 0.4, color="tab:orange", label="Compositions kept together")
ax[1].axhline(0, color="k", lw=0.6); ax[1].set_ylabel("$R^2$"); ax[1].legend(frameon=False, fontsize=6, loc="lower left")
for a, letter, t in zip(ax, "ab", ["Composition Overlap", "Accuracy on Held-Out Rows"]):
    a.set_xticks(list(x)); a.set_xticklabels(names.values(), fontsize=7); a.set_title(rf"$\bf{{({letter})}}$ {t}", loc="left", fontsize=8.5)
fig.tight_layout(); fig.savefig(REPO / "paper/figures/fig_truth_overlap.pdf", bbox_inches="tight")
print("wrote paper/figures/fig_truth_overlap.pdf")
