import torch
from botorch.models import ModelListGP
from resource_allocation.gp_models import GPModelManager

DTYPE = torch.double
D = 4


def _toy(n, n_obj, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = 2 * torch.rand(n, D, generator=g, dtype=DTYPE)  # inside bounds [0, 2]^D
    centers = [torch.full((D,), 0.5 + 0.5 * k, dtype=DTYPE) for k in range(n_obj)]
    Y = torch.stack([-((X - c) ** 2).sum(-1) for c in centers], dim=-1)
    bounds = torch.stack([torch.zeros(D, dtype=DTYPE), 2 * torch.ones(D, dtype=DTYPE)])
    return X, Y, bounds


def test_fit_model_returns_model_list_with_one_gp_per_objective():
    X, Y, bounds = _toy(30, 2)
    model = GPModelManager(bounds).fit_model(X, Y)
    assert isinstance(model, ModelListGP)
    assert model.num_outputs == 2


def test_predict_shapes_and_positive_std():
    X, Y, bounds = _toy(30, 2)
    gpm = GPModelManager(bounds)
    model = gpm.fit_model(X, Y)
    mean, std = gpm.predict(model, X[:4])
    assert mean.shape == (4, 2)
    assert std.shape == (4, 2)
    assert (std > 0).all()


def test_predict_chunking_matches_single_call():
    X, Y, bounds = _toy(30, 2)
    gpm = GPModelManager(bounds)
    model = gpm.fit_model(X, Y)
    m1, s1 = gpm.predict(model, X, chunk_size=2000)
    m2, s2 = gpm.predict(model, X, chunk_size=7)
    assert abs(m1 - m2).max() < 1e-9
    assert abs(s1 - s2).max() < 1e-9


def test_fit_model_three_objectives():
    X, Y, bounds = _toy(30, 3)
    model = GPModelManager(bounds).fit_model(X, Y)
    assert model.num_outputs == 3
