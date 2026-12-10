"""Write hpc/branch_tasks.txt: one line per run, "<experiment> <seed> <strategy> <output dir>".

Branches: Random with all-qEHVI (opt0) or all-JES (opt2) forced at iteration t, everything else
identical, on the first 15 canonical seeds. Sweep: Random-75pct-JES and Random-25pct-JES on 25 seeds.
"""
import contextlib
import sys
from pathlib import Path

with contextlib.redirect_stdout(sys.stderr):
    from resource_allocation.experiments.run_campaign import SEEDS

BRANCH_POINTS = {
    "SYN-HARD_MAIN": [2, 5, 10, 15, 20, 25, 30, 35],
    "MP-D_MAIN": [2, 5, 10, 15, 20, 25, 30, 35],
    "SYN-HARD_BUDGET": [2, 5, 8, 11, 14, 17, 20],
}
SWEEP = ["SYN-EASY_MAIN", "SYN-HARD_MAIN", "SYN-HARD_BUDGET", "MP-D_MAIN", "MP-D_BUDGET", "MP-D_DUAL"]

lines = []
for exp, ts in BRANCH_POINTS.items():
    for seed in SEEDS[exp][:15]:
        for t in ts:
            for opt in (0, 2):
                lines.append(f"{exp} {seed} Random_t{t}_opt{opt} results/branch")
for strat in ("Random-75pct-JES", "Random-25pct-JES"):
    for exp in SWEEP:
        for seed in SEEDS[exp][:25]:
            lines.append(f"{exp} {seed} {strat} results/v2")
out = Path(__file__).resolve().parent / "branch_tasks.txt"
out.write_text("\n".join(lines) + "\n")
print(f"{len(lines)} runs -> {out}")
