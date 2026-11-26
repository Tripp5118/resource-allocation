# resource_allocation/gp_models.py
import torch
from botorch.models import ModelListGP, SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from botorch.utils.transforms import normalize
from gpytorch.mlls import SumMarginalLogLikelihood

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.double


class GPModelManager:
    def __init__(self, bounds: torch.Tensor):
        """
        Args:
            bounds: (2, d) tensor of [lower, upper] for each dimension.
        """
        self.bounds = bounds.to(dtype=DTYPE, device=DEVICE)

    def fit_model(self, X: torch.Tensor, Y: torch.Tensor) -> ModelListGP:
        """
        Fit one independent SingleTaskGP per objective column of Y.

        X: (n, d), unnormalized
        Y: (n, n_obj)
        """
        X = X.to(dtype=DTYPE, device=DEVICE)
        Y = Y.to(dtype=DTYPE, device=DEVICE)
        X_norm = normalize(X, self.bounds)

        models = [
            SingleTaskGP(X_norm, Y[:, k : k + 1], outcome_transform=None)
            for k in range(Y.shape[1])
        ]
        model = ModelListGP(*models)
        fit_gpytorch_mll(SumMarginalLogLikelihood(model.likelihood, model))
        return model

    def predict(self, model: ModelListGP, X: torch.Tensor, chunk_size: int = 2000):
        """
        Latent posterior mean and std at inputs X (no observation noise).

        X: (n, d), unnormalized
        Returns:
            mean: (n, n_obj) numpy array
            std:  (n, n_obj) numpy array
        """
        X = X.to(dtype=DTYPE, device=DEVICE)
        mean_chunks, var_chunks = [], []
        for start in range(0, X.shape[0], chunk_size):
            X_chunk = normalize(X[start : start + chunk_size], self.bounds)
            with torch.no_grad():
                post = model.posterior(X_chunk)
            mean_chunks.append(post.mean.cpu())
            var_chunks.append(post.variance.cpu())
        mean = torch.cat(mean_chunks, dim=0)
        std = torch.sqrt(torch.cat(var_chunks, dim=0))
        return mean.numpy(), std.numpy()
