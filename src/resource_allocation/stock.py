"""Finite element stocks: grams each composition uses, starting stocks, and the pool feasibility mask.

Every evaluated composition is a 10 g sample. Grams of element e = 10 * x_e * AW_e / sum_k(x_k * AW_k),
with x the atomic fractions. Same arithmetic as analysis/screen_inventory.py.
"""
import numpy as np

SAMPLE_G = 10.0
AW = dict(Fe=55.845, Co=58.933, Ni=58.693, V=50.942, Mo=95.95, Cr=52.0, Cu=63.546, Mn=54.938, C=12.011,
          W=183.84, Ta=180.95, Nb=92.906, Al=26.98, Ti=47.867, Si=28.086, Hf=178.49)


def grams(X, labels):
    """(n, d) atomic fractions -> (n, d) grams of each element in a 10 g sample."""
    # Synthetic components have no atomic mass: weigh them equally, so grams are composition fraction x 10 g.
    w = np.atleast_2d(X) * np.array([AW.get(e, 1.0) for e in labels])
    return SAMPLE_G * w / w.sum(axis=1, keepdims=True)


def initial_stocks(space, labels, level, n_total):
    """stock_e = level * n_total * mean grams of e over the whole enumerated pool; elements the pool never uses get none."""
    mean = grams(space, labels).mean(axis=0)
    return {e: float(level * n_total * m) for e, m in zip(labels, mean) if m > 0}


def feasible(X, labels, remaining, q):
    """True for each composition that uses at most remaining_e / q grams of every stocked element,
    so any q such compositions together cannot overdraw a stock.
    ponytail: conservative near the end (a batch of one heavy and one light point is refused);
    the upgrade is checking the batch jointly."""
    G = grams(X, labels)
    ok = np.ones(len(G), dtype=bool)
    for e, r in remaining.items():
        ok &= G[:, labels.index(e)] <= max(r, 0.0) / q
    return ok
