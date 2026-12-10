"""Held-out benchmark problems for tuning the agent prompt (frozen 2026-12-10; see bench/README.md).

BENCH-<draw> builds one random two-objective problem from its draw number: 3-6 neutral components on the
simplex, a random SimplexBumps landscape (easy, hard or peaks), and a random stock condition (none, 1.0x or
1.25x). Nothing here comes from Fe-Co-Ni, MP-D or SYN-PEAKS beyond the generic test-function family."""
import numpy as np

from resource_allocation.design_space import DesignSpace
from resource_allocation.synthetic import SimplexBumps

STEPS = {3: 0.02, 4: 0.05, 5: 0.1, 6: 0.1}   # pool sizes 1,326 / 1,771 / 1,001 / 3,003


def bench_config(draw: int, base: dict) -> dict:
    rng = np.random.default_rng([draw, 2026_12_10])
    n = int(rng.choice([3, 4, 5, 6]))
    comps = [(f"component {i}", 0.0, 1.0) for i in range(1, n + 1)]
    grid = DesignSpace(components=comps, step=STEPS[n], seed=42).space
    level = str(rng.choice(["easy", "hard", "peaks"]))
    model = SimplexBumps(level, grid, seed=int(rng.integers(2**31)))
    if level == "peaks":
        try:
            model.peaks
        except RuntimeError:  # no peak placement fits this landscape: use the hard variant of the same draw
            level, model = "hard", SimplexBumps("hard", grid, seed=int(rng.integers(2**31)))
    stock = [None, 1.0, 1.25][int(rng.integers(3))]
    text = f"Two competing objectives over {n}-component compositions.\n\nObjectives:\n- Maximize Objective A\n- Maximize Objective B"
    return {**base, "name": f"BENCH-{draw}", "components": comps, "step": STEPS[n], "model_path": model, "events_fn": None,
            "problem_text": text, "problem_description": text, "bench_level": level, "bench_stock": stock,
            "init_seed": int(rng.integers(2**31))}
