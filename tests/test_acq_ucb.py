import numpy as np
import torch
from botorch.utils.multi_objective.pareto import is_non_dominated
from resource_allocation.acq_ucb import AcquisitionFunctionManager
from resource_allocation.gp_models import GPModelManager
from resource_allocation.pareto import pareto_mask

DTYPE = torch.double
D = 4


def _toy(n, n_obj, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = 2 * torch.rand(n, D, generator=g, dtype=DTYPE)
    centers = [torch.full((D,), 0.5 + 0.5 * k, dtype=DTYPE) for k in range(n_obj)]
    Y = torch.stack([-((X - c) ** 2).sum(-1) for c in centers], dim=-1)
    bounds = torch.stack([torch.zeros(D, dtype=DTYPE), 2 * torch.ones(D, dtype=DTYPE)])
    return X, Y, bounds


def _setup():
    X, Y, bounds = _toy(30, 2)
    gpm = GPModelManager(bounds)
    model = gpm.fit_model(X, Y)
    pool = 2 * torch.rand(300, D, generator=torch.Generator().manual_seed(1), dtype=DTYPE)
    pareto_front, ref = AcquisitionFunctionManager(bounds).compute_pareto_front(Y)
    afm = AcquisitionFunctionManager(bounds, n_objectives=2, mi_num_samples=10, pareto_set_size=10)
    return afm, model, pool, pareto_front, ref


def test_pareto_front_shape_2obj():
    _, _, bounds = _toy(30, 2)
    _, Y, _ = _toy(30, 2)
    pareto_front, ref = AcquisitionFunctionManager(bounds).compute_pareto_front(Y)
    assert pareto_front.shape[1] == 2
    assert ref.shape[0] == 2


def test_pareto_front_shape_3obj():
    _, Y, bounds = _toy(30, 3)
    pareto_front, ref = AcquisitionFunctionManager(bounds, n_objectives=3).compute_pareto_front(Y)
    assert pareto_front.shape[1] == 3
    assert ref.shape[0] == 3


def test_pareto_mask_matches_botorch():
    Y = torch.rand(2000, 2, generator=torch.Generator().manual_seed(3), dtype=DTYPE)
    assert torch.equal(pareto_mask(Y), is_non_dominated(Y))


def test_all_allocations_structure():
    afm, model, pool, pareto_front, ref = _setup()
    res = afm.compute_all_allocations(
        model, pareto_front, ref, mc_samples=64, total_batch_size=2, acq_choices=pool,
    )
    assert [(o.num_exploitation, o.num_exploration) for o in res.options] == [(2, 0), (1, 1), (0, 2)]
    pool_np = pool.numpy()
    for o in res.options:
        pts = o.all_points
        assert pts.shape == (2, D)
        assert len(np.unique(pts, axis=0)) == 2
        for p in pts:
            assert np.abs(pool_np - p).max(axis=1).min() < 1e-9
        assert np.isfinite(o.information_gain) and o.information_gain >= 0
        assert abs(sum(o.information_gain_per_objective) - o.information_gain) < 1e-6
        assert len(o.information_gain_per_objective) == 2
    assert afm.pareto_sets.shape == (10, 10, D)
    assert afm.pareto_fronts.shape == (10, 10, 2)


def test_single_allocation_matches_requested_split():
    afm, model, pool, pareto_front, ref = _setup()
    res = afm.compute_single_allocation(
        model, 1, 1, pareto_front, ref, mc_samples=64, acq_choices=pool,
    )
    assert len(res.options) == 1
    o = res.options[0]
    assert (o.num_exploitation, o.num_exploration) == (1, 1)
    assert len(np.unique(o.all_points, axis=0)) == 2


def test_score_pool_no_nan():
    afm, model, pool, pareto_front, ref = _setup()
    afm.compute_all_allocations(model, pareto_front, ref, mc_samples=64, total_batch_size=2, acq_choices=pool)
    ehvi, jes = afm.score_pool(model, pool, pareto_front, ref, mc_samples=64)
    assert ehvi.shape == (300,) and jes.shape == (300,)
    assert not np.isnan(ehvi).any() and not np.isnan(jes).any()
