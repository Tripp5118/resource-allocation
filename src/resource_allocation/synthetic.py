import numpy as np

A_NEEDLE = 3.0  # needle amplitude; chosen with the bump widths so tests/test_synthetic.py passes
PEAK_W, PEAK_AMP = 0.05, 0.5  # "peaks" level: three narrow peaks on both objectives, below the base objective ranges (0.58, 0.73);
                              # width just under the grid's nearest-neighbour spacing (0.071), so each peak is visible on ~25 grid points
FOOT_W, FOOT_AMP = 0.15, 0.1  # low foothill under each peak, so a model that samples the slope is drawn toward the peak


class SimplexBumps:
    """Two-objective test function on the composition simplex; both objectives are maximized."""

    def __init__(self, level: str, grid: np.ndarray, seed: int = 0):
        if level not in ("easy", "hard", "peaks"):
            raise ValueError(f"level must be 'easy', 'hard' or 'peaks', got {level!r}")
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
        self._pending_peaks = (grid, rng) if level == "peaks" else None  # placed on first predict (slow)

    @property
    def peaks(self):
        if self._pending_peaks is not None:
            grid, rng = self._pending_peaks
            self._pending_peaks = None
            self._peaks = self._place_peaks(grid, rng)
            self.bumps += [(c, PEAK_W, PEAK_AMP, "both") for c in self._peaks]
            self.bumps += [(c, FOOT_W, FOOT_AMP, "both") for c in self._peaks]
        return getattr(self, "_peaks", None)

    def _place_peaks(self, grid, rng, n_peaks=3, lo=0.02, hi=0.25, min_sep=0.3, tries=200):
        """Random centres among grid points whose lifted value (base + PEAK_AMP on both objectives) would be
        non-dominated by the base front, at least min_sep apart, redrawn until every peak costs between lo and
        hi of true HV when missed. Width PEAK_W sits just under the grid's nearest-neighbour spacing (0.071),
        so each peak is visible on a few dozen grid points. Unrestricted random placement leaves half the
        peaks dominated (worth < 2% HV)."""
        import torch
        from botorch.utils.multi_objective.hypervolume import Hypervolume
        from resource_allocation.pareto import pareto_mask

        base = self.predict(grid)
        front_mask = pareto_mask(torch.as_tensor(base)).numpy()
        front = base[front_mask]
        lifted = base + PEAK_AMP
        dominated = ((front[None, :, :] >= lifted[:, None, :]).all(-1)).any(1)
        # a hill is a disconnected piece of the front: its centre is at least min_sep from every base-front composition
        near_front = (np.linalg.norm(grid[:, None, :] - grid[front_mask][None, :, :], axis=-1) < min_sep).any(1)
        cand = np.where(~dominated & ~near_front)[0]
        def mutually_nondominated(i, idx):
            return all((lifted[i] > lifted[j]).any() and (lifted[j] > lifted[i]).any() for j in idx)

        for _ in range(tries):
            idx = []
            for i in rng.permutation(cand):
                if mutually_nondominated(i, idx) and all(np.linalg.norm(grid[i] - grid[j]) >= min_sep for j in idx):
                    idx.append(i)
                if len(idx) == n_peaks:
                    break
            centers = grid[idx]
            g = np.stack([np.exp(-np.sum((grid - c) ** 2, axis=1) / (2 * PEAK_W ** 2)) for c in centers], 1)
            h = np.stack([np.exp(-np.sum((grid - c) ** 2, axis=1) / (2 * FOOT_W ** 2)) for c in centers], 1)
            Y = base + PEAK_AMP * g.sum(1, keepdims=True) + FOOT_AMP * h.sum(1, keepdims=True)
            Yt = torch.as_tensor(Y)
            hv = Hypervolume(ref_point=Yt.min(0).values - 0.1)
            full = hv.compute(Yt[pareto_mask(Yt)])
            ok = True
            for j in range(n_peaks):
                keep = g[:, j] < 0.1 / PEAK_AMP  # outside this peak's visible basin
                Yo = Yt[keep]
                loss = 1 - hv.compute(Yo[pareto_mask(Yo)]) / full
                if not (lo <= loss <= hi):
                    ok = False
                    break
            if ok:
                return centers
        raise RuntimeError("could not place peaks within the HV-loss band")

    def predict(self, X) -> np.ndarray:
        self.peaks
        X = np.asarray(X, dtype=float)
        f1 = X @ self.a
        f2 = X @ self.b + np.einsum("ni,ij,nj->n", X, self.B, X)
        for c, w, amp, *both in self.bumps:
            g = amp * np.exp(-np.sum((X - c) ** 2, axis=1) / (2 * w ** 2))
            f1 = f1 + g
            if both:
                f2 = f2 + g
        return np.column_stack([f1, f2])
