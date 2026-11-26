import numpy as np
import torch
from resource_allocation.oracle_metrics import OracleMetrics

DTYPE = torch.double
D = 3


class _Post:
    def __init__(self, mean, var):
        self.mean = mean
        self.variance = var


class _StubModel:
    """Returns the same mean for every input, so tests must pass X_test itself."""

    def __init__(self, mean):
        self.mean = torch.as_tensor(mean, dtype=DTYPE)

    def posterior(self, X, observation_noise=False):
        assert observation_noise
        return _Post(self.mean, torch.full_like(self.mean, 0.01))


class _StubGP:
    def __init__(self, d):
        self.bounds = torch.stack([torch.zeros(d, dtype=DTYPE), torch.ones(d, dtype=DTYPE)])


def _data():
    rng = np.random.default_rng(0)
    t = np.linspace(0.1, 0.9, 6)
    front = np.stack([t, 1 - t], axis=1)          # 6 mutually non-dominated points
    dominated = 0.5 * front[:4]                    # each dominated by a front point
    Y = np.vstack([front, dominated])
    X = rng.uniform(size=(10, D))
    Y_norm = Y.copy()
    return X, Y, Y_norm


def _oracle():
    X, Y, Y_norm = _data()
    m = OracleMetrics(X, Y, Y_norm, ref_point_raw=np.zeros(2))
    return X, Y, Y_norm, m


def test_true_pareto_and_max_hv():
    _, _, _, m = _oracle()
    assert m.true_pareto.sum() == 6
    assert m.max_hv > 0


def test_perfect_model_gives_full_inferred_hv_and_coverage():
    X, Y, Y_norm, m = _oracle()
    gp = _StubGP(D)
    out = m.compute(_StubModel(Y_norm), gp, X[m.true_pareto], current_hv=m.max_hv)
    assert abs(out["metric_inferred_hv_ratio"] - 1.0) < 1e-9
    assert abs(out["metric_hv_ratio"] - 1.0) < 1e-9
    assert out["metric_cov95_obj0"] == 1.0
    assert out["metric_cov95_obj1"] == 1.0
    assert all(np.isfinite(v) for v in out.values())


def test_recall_is_half_when_half_of_pareto_is_in_history():
    X, Y, Y_norm, m = _oracle()
    pareto_X = X[m.true_pareto]
    out = m.compute(_StubModel(Y_norm), _StubGP(D), pareto_X[:3], current_hv=0.0)
    assert out["metric_pareto_recall"] == 0.5


def test_offset_mean_gives_zero_coverage95():
    X, Y, Y_norm, m = _oracle()
    out = m.compute(_StubModel(Y_norm + 5.0), _StubGP(D), X[:0], current_hv=0.0)
    assert out["metric_cov95_obj0"] == 0.0
    assert out["metric_cov95_obj1"] == 0.0
