# resource_allocation/oracle_metrics.py
import numpy as np
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.transforms import normalize

from resource_allocation.pareto import pareto_mask

DTYPE = torch.double
CHUNK = 2000
Z = {50: 0.674, 90: 1.645, 95: 1.960}


def _keys(X):
    return {tuple(row) for row in np.round(np.asarray(X, dtype=float), 4).tolist()}


class OracleMetrics:
    def __init__(self, X_test, Y_test_raw, Y_test_norm, ref_point_raw, X_pool=None, Y_pool=None):
        """X_test/Y_test: where NLPD and coverage are scored (may be a sample of the pool).
        X_pool/Y_pool: the full pool, used for the true Pareto set, max HV and recall; defaults to the test set."""
        self.X_test = np.asarray(X_test, dtype=float)
        self.Y_test_raw = np.asarray(Y_test_raw, dtype=float)
        self.Y_test_norm = np.asarray(Y_test_norm, dtype=float)
        self.n_obj = self.Y_test_raw.shape[1]
        self.ref = torch.as_tensor(ref_point_raw, dtype=DTYPE)
        self.true_pareto = pareto_mask(
            torch.as_tensor(self.Y_test_raw, dtype=DTYPE)
        ).numpy()
        X_pool = self.X_test if X_pool is None else np.asarray(X_pool, dtype=float)
        Y_pool = self.Y_test_raw if Y_pool is None else np.asarray(Y_pool, dtype=float)
        pool_pareto = pareto_mask(torch.as_tensor(Y_pool, dtype=DTYPE)).numpy()
        self.max_hv = self._hv(Y_pool[pool_pareto])
        self.pareto_keys = _keys(X_pool[pool_pareto])

    def _hv(self, Y):
        return float(Hypervolume(ref_point=self.ref).compute(torch.as_tensor(Y, dtype=DTYPE)))

    def _posterior(self, model, gp_manager):
        X = torch.as_tensor(self.X_test, dtype=DTYPE, device=gp_manager.bounds.device)
        means, variances = [], []
        with torch.no_grad():
            for start in range(0, X.shape[0], CHUNK):
                X_chunk = normalize(X[start : start + CHUNK], gp_manager.bounds)
                post = model.posterior(X_chunk, observation_noise=True)
                means.append(post.mean.cpu())
                variances.append(post.variance.cpu())
        return torch.cat(means).numpy(), torch.cat(variances).numpy()

    def compute(self, model, gp_manager, X_history, current_hv) -> dict:
        mu, var = self._posterior(model, gp_manager)
        y = self.Y_test_norm
        sigma = np.sqrt(var)
        nlpd = 0.5 * np.log(2 * np.pi * var) + (y - mu) ** 2 / (2 * var)
        metrics = {}
        for k in range(self.n_obj):
            metrics[f"metric_nlpd_obj{k}"] = float(nlpd[:, k].mean())
            metrics[f"metric_nlpd_front_obj{k}"] = float(nlpd[self.true_pareto, k].mean())
            for pct, z in Z.items():
                covered = np.abs(y[:, k] - mu[:, k]) <= z * sigma[:, k]
                metrics[f"metric_cov{pct}_obj{k}"] = float(covered.mean())
        history = _keys(X_history)
        metrics["metric_pareto_recall"] = len(self.pareto_keys & history) / len(self.pareto_keys)
        inferred = pareto_mask(torch.as_tensor(mu, dtype=DTYPE)).numpy()
        metrics["metric_inferred_hv_ratio"] = self._hv(self.Y_test_raw[inferred]) / self.max_hv
        metrics["metric_hv_ratio"] = float(current_hv) / self.max_hv
        return metrics
