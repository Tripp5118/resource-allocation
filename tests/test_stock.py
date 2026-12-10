"""Plain-assert checks for the finite-stock code. Run: PYTHONPATH=src python tests/test_stock.py"""
import numpy as np

from resource_allocation.stock import feasible, grams

LAB = ["Fe", "Co", "Ni"]


def test_grams_sum_to_10g():
    X = np.random.default_rng(0).dirichlet(np.ones(3), size=50)
    assert np.allclose(grams(X, LAB).sum(axis=1), 10.0)


def test_mask():
    X = np.array([[0.8, 0.1, 0.1], [0.1, 0.45, 0.45]])
    fe = grams(X, LAB)[:, 0]                       # ~8.0 g and ~0.97 g of Fe
    rem = {"Fe": 2 * (fe[1] + fe[0]) / 2}          # remaining/q sits between the two
    assert feasible(X, LAB, rem, 2).tolist() == [False, True]


def test_no_stock_leaves_pool():
    X = np.random.default_rng(1).dirichlet(np.ones(3), size=20)
    assert feasible(X, LAB, {}, 2).all()


def test_depletion_prefers_cheaper_at_equal_ehvi():
    from resource_allocation.fixed_policy import depletion_pick
    G = np.array([[6.0, 4.0], [2.0, 8.0]])      # grams of two stocked elements per candidate
    R = np.array([100.0, 200.0])                # c = 0.08 and 0.06
    assert depletion_pick(lambda picked: np.zeros(2), G, R, 1) == [1]
    assert depletion_pick(lambda picked: np.zeros(2), G, R, 2) == [1, 0]  # second pick never repeats the first


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
