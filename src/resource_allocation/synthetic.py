import numpy as np

A_NEEDLE = 3.0  # needle amplitude; chosen with the bump widths so tests/test_synthetic.py passes


class SimplexBumps:
    """Two-objective test function on the composition simplex; both objectives are maximized."""

    def __init__(self, level: str, grid: np.ndarray, seed: int = 0):
        if level not in ("easy", "hard"):
            raise ValueError(f"level must be 'easy' or 'hard', got {level!r}")
        grid = np.asarray(grid, dtype=float)
        n = grid.shape[1]
        rng = np.random.default_rng(seed)
        a = rng.uniform(0.5, 1.5, n)
        b = -a + rng.normal(0, 0.3, n)
        B = rng.normal(0, 0.3, (n, n))
        B = (B + B.T) / 2
        centers = grid[rng.choice(len(grid), 8, replace=False)]
        pool = grid[rng.choice(len(grid), 50, replace=False)]
        needle = pool[np.argmin(pool @ a)]

        self.a, self.b, self.B = a, b, B
        self.needle_center = needle
        # (center, width, amplitude); bumps are added to objective 1 only
        self.bumps = [(centers[k], 0.1, 1.0) for k in range(2)]
        if level == "hard":
            self.bumps += [(centers[k], 0.08, 0.8) for k in range(2, 7)]
            self.bumps += [(needle, 0.1, A_NEEDLE)]

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        f1 = X @ self.a
        f2 = X @ self.b + np.einsum("ni,ij,nj->n", X, self.B, X)
        for c, w, amp in self.bumps:
            f1 = f1 + amp * np.exp(-np.sum((X - c) ** 2, axis=1) / (2 * w ** 2))
        return np.column_stack([f1, f2])
