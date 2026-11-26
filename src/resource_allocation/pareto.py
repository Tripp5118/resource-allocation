import torch
from botorch.utils.multi_objective.pareto import is_non_dominated


def pareto_mask(Y: torch.Tensor) -> torch.Tensor:
    # ponytail: CPU call, the GPU version is 9-20 s above 1000 points
    return is_non_dominated(Y.cpu()).to(Y.device)
