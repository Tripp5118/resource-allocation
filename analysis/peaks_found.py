"""How many of the synthetic problem's three narrow peaks each strategy evaluates, and when.

    PYTHONPATH=../resource-allocation-stock/src .venv/bin/python analysis/peaks_found.py

Purpose in the storyline (question 3): the skeleton says the initial-exploration schedule ends with a higher final
hypervolume on the synthetic problem because its two exploratory batches locate peaks that the optimizing acquisition
function then uses. This counts it. A peak counts as evaluated when a measured composition lies on its centre or on
one of the centre's nearest grid neighbours (distance <= 0.0708). Output: figures/v4/peaks_found.txt"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from resource_allocation.experiments.config import EXPERIMENTS

REPO = Path(__file__).resolve().parents[1]
peaks = np.array(EXPERIMENTS["SYN-PEAKS_MAIN"]["model_path"].peaks)
X = [f"x_{i}" for i in range(peaks.shape[1])]
rows = []
for folder in ["v4", "v4_controls", "burst22", "v4_agent_opus"]:
    for f in glob.glob(str(REPO / f"results/{folder}/SYN-PEAKS_MAIN/seed_*/*/*_evaluations.csv")):
        d = pd.read_csv(f)
        dist = np.linalg.norm(d[X].to_numpy()[:, None, :] - peaks[None], axis=-1)      # points x peaks
        hit = dist <= 0.0708
        first = [d.iteration[hit[:, k]].min() if hit[:, k].any() else np.nan for k in range(len(peaks))]
        rows.append(dict(strategy=Path(f).parent.name, seed=Path(f).parents[1].name, found=int(np.sum(~np.isnan(first))),
                         found_by_2=int(np.sum(np.array(first) <= 2)), first=np.nanmin(first) if np.any(~np.isnan(first)) else np.nan))
d = pd.DataFrame(rows).drop_duplicates(["strategy", "seed"])
g = d.groupby("strategy").agg(runs=("seed", "size"), peaks_evaluated=("found", "mean"), runs_with_a_peak=("found", lambda x: (x > 0).mean()),
                              peaks_by_iteration_2=("found_by_2", "mean"), first_iteration=("first", "mean")).round(2)
out = ["Peaks of the synthetic problem evaluated per run (3 peaks; mean over seeds).",
       "A peak is evaluated when a measured composition is on its centre or a nearest grid neighbour.", "", g.to_string(), ""]
w = d.pivot(index="seed", columns="strategy", values="found")
for a, b in [("Seq-22", "qEHVI"), ("Seq-22", "Random-12pct-IVR"), ("Random-12pct-IVR", "qEHVI")]:
    x = (w[a] - w[b]).dropna()
    out.append(f"{a} minus {b}: peaks evaluated {x.mean():+.2f} (t {x.mean() / (x.std(ddof=1) / np.sqrt(len(x))):+.1f}, n {len(x)})")
(REPO / "figures/v4/peaks_found.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
