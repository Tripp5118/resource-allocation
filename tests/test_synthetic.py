import numpy as np
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume
from resource_allocation.design_space import DesignSpace
from resource_allocation.pareto import pareto_mask
from resource_allocation.synthetic import SimplexBumps
from resource_allocation.truth_interface import TruthModelEvaluator

COMPONENTS = [
    ("Ti", 0.0,   0.35),
    ("V",  0.0,   0.50),
    ("Nb", 0.225, 0.675),
    ("Mo", 0.0,   0.125),
    ("Hf", 0.0,   0.125),
    ("Ta", 0.0,   0.45),
    ("W",  0.0,   0.125),
]
GRID = DesignSpace(components=COMPONENTS, step=0.05, seed=42).space


def _hv(Y, ref):
    Y = torch.as_tensor(Y, dtype=torch.double)
    P = Y[pareto_mask(Y)]
    return Hypervolume(ref_point=torch.as_tensor(ref, dtype=torch.double)).compute(P)


def _setup(level):
    f = SimplexBumps(level, GRID)
    Y = f.predict(GRID)
    ref = Y.min(0) - 0.1
    return f, Y, ref, _hv(Y, ref)


def test_true_pareto_set_is_large_enough():
    for level in ("easy", "hard"):
        _, Y, _, _ = _setup(level)
        assert int(pareto_mask(torch.as_tensor(Y)).sum()) >= 30, level


def test_random_five_point_draws_cover_under_half_the_hypervolume():
    rng = np.random.default_rng(0)
    for level in ("easy", "hard"):
        _, Y, ref, H = _setup(level)
        ratios = [_hv(Y[rng.choice(len(GRID), 5, replace=False)], ref) / H for _ in range(20)]
        assert np.mean(ratios) < 0.5, level


def test_removing_needle_neighbourhood():
    for level, lo, hi in (("easy", 0.95, np.inf), ("hard", -np.inf, 0.8)):
        f, Y, ref, H = _setup(level)
        keep = np.linalg.norm(GRID - f.needle_center, axis=1) > 0.15
        ratio = _hv(Y[keep], ref) / H
        assert lo <= ratio <= hi, (level, ratio)


def test_truth_evaluator_accepts_model_object():
    out = TruthModelEvaluator(model_path=SimplexBumps("easy", GRID), normalize_outputs=False).evaluate(GRID[:5])
    assert out.y.shape == (5, 2)
