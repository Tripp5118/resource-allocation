"""Held-out benchmark problems for tuning the agent prompt (see bench/README.md).

BENCH-<draw> builds one random problem from its draw number, from the same family as the paper's problems
without copying any of them:

- Design space, one of three kinds (as Fe-Co-Ni, MP-D and SYN-PEAKS):
    "dopants": 2-4 major components (0-100%, together 90-100%) plus 3-6 minor ones (0-4% or 0-6% each, together
               at most 10%), step 2%;
    "bounded": 6-7 components with element-specific bounds (one or two base components with a lower bound),
               step 5%;
    "simplex": 4-6 components each 0-100%, step 5%.
- Objectives: 2, or 3 (half of "dopants" draws, a quarter of the others), all maximized and partly in conflict.
- Landscape: a random smooth function per objective (linear + quadratic + 2-8 Gaussian bumps), plus, on a third of
  draws, three narrow hidden peaks that lift every objective.
- Oracle: on two thirds of draws, as for Fe-Co-Ni and MP-D, the truth is a random forest trained on 150-1000 noisy
  samples of that function (piecewise constant, with ties); otherwise the smooth function itself.
- Conditions, as in the paper: a third with element stocks (half 1.0x, half 1.25x), a third with a budget cut, a
  sixth with a time cut then a budget cut, the rest with neither.
"""
import numpy as np

from resource_allocation.design_space import DesignSpace

N_GRID_MAX = 60000  # landscape fitting and peak placement use at most this many grid points


class RandomLandscape:
    """M-objective test function on compositions; all objectives maximized. Optionally replaced by a random forest
    fitted to noisy samples of itself (piecewise-constant truth, like the paper's random-forest oracles)."""

    def __init__(self, grid: np.ndarray, n_obj: int, rng: np.random.Generator, peaks: bool, forest: bool):
        n = grid.shape[1]
        lo, hi = grid.min(0), grid.max(0)
        span = np.where(hi > lo, hi - lo, 1.0)
        self.lo, self.span = lo, span
        a1 = rng.uniform(0.5, 1.5, n)
        self.A = [a1] + [-a1 * rng.uniform(0.6, 1.2) + rng.normal(0, 0.4, n) for _ in range(n_obj - 1)]
        self.B = []
        for _ in range(n_obj):
            B = rng.normal(0, 0.3, (n, n)); self.B.append((B + B.T) / 2)
        self.bumps = []  # (centre, width, amplitude, objective or -1 for all)
        for _ in range(int(rng.integers(2, 9))):
            self.bumps.append((rng.uniform(0, 1, n), rng.uniform(0.08, 0.2), rng.uniform(0.3, 1.0), int(rng.integers(n_obj))))
        if peaks:  # narrow lifts of every objective at random grid points
            for c in grid[rng.choice(len(grid), 3, replace=False)]:
                self.bumps.append(((c - lo) / span, 0.05, 0.5, -1))
        self.forest = None
        if forest:
            from sklearn.ensemble import RandomForestRegressor
            k = int(rng.integers(150, 1001))
            centres = grid[rng.choice(len(grid), int(rng.integers(3, 9)))]
            near = centres[rng.integers(len(centres), size=k // 2)] + rng.normal(0, 0.05, (k // 2, n)) * span
            X = np.vstack([grid[rng.choice(len(grid), k - k // 2)], np.clip(near, lo, hi)])
            Y = self._smooth(X)
            Y = Y + rng.normal(0, 1, Y.shape) * Y.std(0) * rng.uniform(0.05, 0.15)
            self.forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=int(rng.integers(1, 4)),
                                                max_features=float(rng.uniform(0.5, 1.0)), n_jobs=1,
                                                random_state=int(rng.integers(2**31))).fit(X, Y)

    def _smooth(self, X):
        Z = (np.asarray(X, float) - self.lo) / self.span
        F = np.column_stack([Z @ a + np.einsum("ni,ij,nj->n", Z, B, Z) for a, B in zip(self.A, self.B)])
        for c, w, amp, m in self.bumps:
            g = amp * np.exp(-np.sum((Z - c) ** 2, axis=1) / (2 * w ** 2))
            if m < 0:
                F += g[:, None]
            else:
                F[:, m] += g
        return F

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, float)
        return self.forest.predict(X).reshape(len(X), -1) if self.forest is not None else self._smooth(X)


def _design(kind, rng):
    if kind == "dopants":
        nm, nd = int(rng.integers(2, 5)), int(rng.integers(3, 7))
        cap = float(rng.choice([0.04, 0.06]))
        comps = [(f"component {i+1}", 0.0, 1.0) for i in range(nm)] + [(f"component {nm+i+1}", 0.0, cap) for i in range(nd)]
        groups = [("majors", [c[0] for c in comps[:nm]], 0.90, 1.00), ("minors", [c[0] for c in comps[nm:]], 0.0, 0.10)]
        return comps, groups, 0.02
    if kind == "bounded":
        n = int(rng.integers(6, 8))
        nb = int(rng.integers(1, 3))
        comps = []
        for i in range(n):
            if i < nb:
                comps.append((f"component {i+1}", float(rng.choice([0.1, 0.15, 0.2, 0.25])), float(rng.choice([0.6, 0.65, 0.7]))))
            else:
                comps.append((f"component {i+1}", 0.0, float(rng.choice([0.125, 0.25, 0.35, 0.45, 0.5]))))
        return comps, None, 0.05
    n = int(rng.integers(4, 7))
    return [(f"component {i+1}", 0.0, 1.0) for i in range(n)], None, 0.05


def _events(kind):
    from resource_allocation.experiments.config import _budget_events, _dual_events
    return {"budget": _budget_events, "dual": _dual_events}.get(kind)


def bench_config(draw: int, base: dict) -> dict:
    rng = np.random.default_rng([draw, 2026_12_10, 2])
    kind = str(rng.choice(["dopants", "bounded", "simplex"]))
    for _ in range(20):
        comps, groups, step = _design(kind, rng)
        grid = DesignSpace(components=comps, step=step, seed=42, groups=groups).space
        if 1000 <= len(grid) <= 600000:  # Fe-Co-Ni's pool is 331,227 compositions; MP-D's 9,454
            break
    sub = grid[rng.choice(len(grid), min(len(grid), N_GRID_MAX), replace=False)]
    n_obj = 3 if rng.uniform() < (0.5 if kind == "dopants" else 0.25) else 2
    peaks, forest = bool(rng.uniform() < 1 / 3), bool(rng.uniform() < 2 / 3)
    model = RandomLandscape(sub, n_obj, rng, peaks, forest)
    u = rng.uniform()
    stock = 1.0 if u < 1 / 6 else 1.25 if u < 1 / 3 else None
    event = "budget" if 1 / 3 <= u < 2 / 3 else "dual" if 2 / 3 <= u < 5 / 6 else None
    names = [f"Objective {chr(65 + m)}" for m in range(n_obj)]
    bounds = ", ".join(f"{c[0]} {100*c[1]:g}-{100*c[2]:g}%" for c in comps)
    text = (f"{n_obj} competing objectives over {len(comps)}-component compositions ({bounds}).\n\nObjectives:\n"
            + "\n".join(f"- Maximize {nm}" for nm in names))
    return {**base, "name": f"BENCH-{draw}", "components": comps, "groups": groups, "step": step,
            "model_path": model, "events_fn": _events(event), "objective_names": names, "objective_display": names,
            "problem_text": text, "problem_description": text,
            "bench_kind": kind, "bench_objectives": n_obj, "bench_peaks": peaks, "bench_forest": forest,
            "bench_stock": stock, "bench_event": event, "bench_pool": len(grid), "init_seed": int(rng.integers(2**31))}
