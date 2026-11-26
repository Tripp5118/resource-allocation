import torch
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass, field

from botorch.models import ModelListGP
from botorch.utils.transforms import normalize
from botorch.acquisition.multi_objective.monte_carlo import qExpectedHypervolumeImprovement
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.acquisition.multi_objective.joint_entropy_search import qLowerBoundMultiObjectiveJointEntropySearch
from botorch.acquisition.multi_objective.utils import compute_sample_box_decomposition
from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.sampling.pathwise import draw_matheron_paths
from botorch.optim.optimize import optimize_acqf_discrete

from resource_allocation.pareto import pareto_mask

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.double


@dataclass
class AllocationOption:
    num_exploitation: int
    num_exploration: int
    exploitation_points: np.ndarray
    exploration_points: np.ndarray
    hypervolume_improvement: float
    information_gain: float
    information_gain_per_objective: list = field(default_factory=list)
    total_batch_size: int = 2
    is_custom: bool = False

    @property
    def all_points(self) -> np.ndarray:
        if self.exploitation_points.shape[0] > 0 and self.exploration_points.shape[0] > 0:
            return np.vstack([self.exploitation_points, self.exploration_points])
        elif self.exploitation_points.shape[0] > 0:
            return self.exploitation_points
        elif self.exploration_points.shape[0] > 0:
            return self.exploration_points
        else:
            return np.empty((0, self.exploitation_points.shape[1]))


@dataclass
class AllocationResults:
    options: List[AllocationOption]
    metadata: Optional[dict] = None


class _SafeJES(qLowerBoundMultiObjectiveJointEntropySearch):
    def forward(self, X):
        return torch.nan_to_num(super().forward(X), nan=float("-inf"))


class AcquisitionFunctionManager:

    def __init__(
        self,
        bounds: torch.Tensor,
        n_objectives: int = 2,
        mi_num_samples: int = 10,
        pareto_set_size: int = 10,
    ):
        if bounds.shape[0] != 2:
            raise ValueError(f"bounds must have shape (2, d), got {bounds.shape}")

        self.bounds = bounds.to(dtype=DTYPE, device=DEVICE)
        self.input_dim = self.bounds.shape[1]
        self.n_objectives = n_objectives
        self.mi_num_samples = mi_num_samples
        self.pareto_set_size = pareto_set_size
        self.pareto_sets: Optional[torch.Tensor] = None
        self.pareto_fronts: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # Pareto utilities
    # ------------------------------------------------------------------

    def compute_pareto_front(self, objectives: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if objectives.shape[0] == 0:
            raise ValueError("Cannot compute Pareto front from empty objectives")
        nd = pareto_mask(objectives)
        pareto_front = objectives[nd]
        if len(pareto_front) == 0:
            raise ValueError("No non-dominated points found")
        n_obj = objectives.shape[-1]
        reference_point = pareto_front.min(dim=0).values - 0.1 * torch.ones(n_obj, dtype=DTYPE, device=pareto_front.device)
        return pareto_front, reference_point

    def _denormalize(self, normalized_points: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
        return bounds[0] + normalized_points * (bounds[1] - bounds[0])

    # ------------------------------------------------------------------
    # Acquisition functions
    # ------------------------------------------------------------------

    def _qlogehvi(self, model: ModelListGP, pareto_front, reference_point, mc_samples: int):
        return qLogExpectedHypervolumeImprovement(
            model=model,
            ref_point=reference_point.tolist(),
            partitioning=FastNondominatedPartitioning(ref_point=reference_point, Y=pareto_front),
            sampler=SobolQMCNormalSampler(sample_shape=torch.Size([mc_samples])),
        )

    def _jes(self, model: ModelListGP, X_pending: Optional[torch.Tensor]):
        return _SafeJES(
            model=model,
            pareto_sets=self.pareto_sets,
            pareto_fronts=self.pareto_fronts,
            hypercell_bounds=compute_sample_box_decomposition(self.pareto_fronts),
            X_pending=X_pending,
            estimation_type="LB",
        )

    def sample_pareto_sets(self, model: ModelListGP, X_pool: torch.Tensor):
        """Draw Pareto sets from posterior samples; sets pareto_sets (S, P, d) normalized and pareto_fronts (S, P, M)."""
        S, P = self.mi_num_samples, self.pareto_set_size
        pool_norm = normalize(X_pool.to(dtype=DTYPE, device=DEVICE), self.bounds)
        paths = draw_matheron_paths(model, torch.Size([S]))
        with torch.no_grad():
            F = torch.stack(paths(pool_norm), -1)  # (S, n, M)
        sets, fronts = [], []
        for s in range(S):
            idx = pareto_mask(F[s]).nonzero().squeeze(-1)
            if len(idx) > P:
                idx = idx[torch.randperm(len(idx), device=idx.device)[:P]]
            elif len(idx) < P:
                idx = idx[torch.randint(len(idx), (P,), device=idx.device)]
            sets.append(pool_norm[idx])
            fronts.append(F[s, idx])
        self.pareto_sets = torch.stack(sets)
        self.pareto_fronts = torch.stack(fronts)

    # ------------------------------------------------------------------
    # Allocation computation
    # ------------------------------------------------------------------

    def _build_option(
        self,
        model: ModelListGP,
        num_exploitation: int,
        num_exploration: int,
        exploit_norm: torch.Tensor,
        pool_norm: torch.Tensor,
        pareto_front: torch.Tensor,
        reference_point: torch.Tensor,
        mc_samples: int,
    ) -> AllocationOption:
        if num_exploration > 0:
            if num_exploitation > 0:
                is_exploit = (pool_norm.unsqueeze(1) == exploit_norm.unsqueeze(0)).all(-1).any(-1)
                choices = pool_norm[~is_exploit]
                pending = exploit_norm
            else:
                choices = pool_norm
                pending = None
            with torch.no_grad():
                explore_norm, _ = optimize_acqf_discrete(
                    self._jes(model, pending), q=num_exploration, choices=choices,
                    max_batch_size=512, unique=True,
                )
        else:
            explore_norm = pool_norm[:0]

        exploitation_points = self._denormalize(exploit_norm, self.bounds).cpu().numpy()
        exploration_points = self._denormalize(explore_norm, self.bounds).cpu().numpy()
        option = AllocationOption(
            num_exploitation=num_exploitation,
            num_exploration=num_exploration,
            exploitation_points=exploitation_points,
            exploration_points=exploration_points,
            hypervolume_improvement=0.0,
            information_gain=0.0,
            total_batch_size=num_exploitation + num_exploration,
        )
        option.hypervolume_improvement = self._evaluate_hypervolume_improvement(
            model=model,
            points=option.all_points,
            pareto_front=pareto_front,
            reference_point=reference_point,
            mc_samples=mc_samples,
        )
        option.information_gain, option.information_gain_per_objective = self._evaluate_mutual_information(
            model=model, points=option.all_points
        )
        return option

    def _qehvi_points(self, model, pareto_front, reference_point, mc_samples, q, pool_norm) -> torch.Tensor:
        with torch.no_grad():
            cand, _ = optimize_acqf_discrete(
                self._qlogehvi(model, pareto_front, reference_point, mc_samples),
                q=q, choices=pool_norm, max_batch_size=512, unique=True,
            )
        return cand

    def compute_single_allocation(
        self,
        model: ModelListGP,
        num_exploitation: int,
        num_exploration: int,
        pareto_front: torch.Tensor,
        reference_point: torch.Tensor,
        mc_samples: int,
        acq_choices: torch.Tensor,
    ) -> AllocationResults:
        pool_norm = normalize(acq_choices.to(dtype=DTYPE, device=DEVICE), self.bounds)
        self.sample_pareto_sets(model, acq_choices)
        exploit_norm = pool_norm[:0]
        if num_exploitation > 0:
            exploit_norm = self._qehvi_points(model, pareto_front, reference_point, mc_samples, num_exploitation, pool_norm)
        option = self._build_option(
            model, num_exploitation, num_exploration, exploit_norm, pool_norm,
            pareto_front, reference_point, mc_samples,
        )
        return AllocationResults(options=[option], metadata={"mc_samples": mc_samples})

    def compute_all_allocations(
        self,
        model: ModelListGP,
        pareto_front: torch.Tensor,
        reference_point: torch.Tensor,
        mc_samples: int,
        total_batch_size: int,
        acq_choices: torch.Tensor,
    ) -> AllocationResults:
        pool_norm = normalize(acq_choices.to(dtype=DTYPE, device=DEVICE), self.bounds)
        self.sample_pareto_sets(model, acq_choices)
        qehvi_norm = self._qehvi_points(model, pareto_front, reference_point, mc_samples, total_batch_size, pool_norm)

        options = []
        for num_exploitation in range(total_batch_size, -1, -1):
            options.append(self._build_option(
                model, num_exploitation, total_batch_size - num_exploitation,
                qehvi_norm[:num_exploitation], pool_norm,
                pareto_front, reference_point, mc_samples,
            ))
        return AllocationResults(options=options, metadata={"mc_samples": mc_samples, "total_options": len(options)})

    def score_pool(
        self,
        model: ModelListGP,
        X_pool: torch.Tensor,
        pareto_front: torch.Tensor,
        reference_point: torch.Tensor,
        mc_samples: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        pool_norm = normalize(X_pool.to(dtype=DTYPE, device=DEVICE), self.bounds)
        qehvi = self._qlogehvi(model, pareto_front, reference_point, mc_samples)
        jes = self._jes(model, None)
        ehvi_scores, jes_scores = [], []
        with torch.no_grad():
            for start in range(0, pool_norm.shape[0], 1000):
                X = pool_norm[start : start + 1000].unsqueeze(1)
                ehvi_scores.append(torch.exp(qehvi(X)))
                jes_scores.append(jes(X))
        return torch.cat(ehvi_scores).cpu().numpy(), torch.cat(jes_scores).cpu().numpy()

    # ------------------------------------------------------------------
    # Metric evaluation
    # ------------------------------------------------------------------

    def _evaluate_hypervolume_improvement(
        self,
        model: ModelListGP,
        points: np.ndarray,
        pareto_front: torch.Tensor,
        reference_point: torch.Tensor,
        mc_samples: int = 256,
    ) -> float:
        if points.shape[0] == 0:
            return 0.0

        points_tensor = torch.tensor(points, dtype=DTYPE, device=DEVICE)
        normalized_points = normalize(points_tensor, self.bounds)

        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([mc_samples]))
        partitioning = FastNondominatedPartitioning(ref_point=reference_point, Y=pareto_front)

        result = None
        try:
            # qLogEHVI is numerically more stable and avoids merge-sort CUDA errors.
            # It returns log(EHVI), so we exp() to keep agent-visible numbers on the
            # same scale as the legacy qEHVI output.
            qlogehvi = qLogExpectedHypervolumeImprovement(
                model=model,
                ref_point=reference_point.tolist(),
                partitioning=partitioning,
                sampler=sampler,
            )
            with torch.no_grad():
                log_value = qlogehvi(normalized_points.unsqueeze(0))
            result = float(torch.exp(log_value).item())
            del qlogehvi, log_value
        except Exception as e:
            print(f"[AcqFn] qLogEHVI failed ({type(e).__name__}: {e}), falling back to qEHVI")
            try:
                qehvi = qExpectedHypervolumeImprovement(
                    model=model,
                    ref_point=reference_point.tolist(),
                    partitioning=partitioning,
                    sampler=sampler,
                )
                with torch.no_grad():
                    value = qehvi(normalized_points.unsqueeze(0))
                result = float(value.item())
                del qehvi, value
            except Exception as e2:
                print(f"[AcqFn] qEHVI fallback also failed ({type(e2).__name__}: {e2}), returning 0.0")
                result = 0.0

        del sampler, partitioning, points_tensor, normalized_points
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return result

    def _evaluate_mutual_information(self, model: ModelListGP, points: np.ndarray) -> Tuple[float, List[float]]:
        """Information gain about the Pareto sets, per objective GP and summed."""
        if points.shape[0] == 0:
            return 0.0, [0.0] * model.num_outputs

        n = points.shape[0]
        Xp = normalize(torch.tensor(points, dtype=DTYPE, device=DEVICE), self.bounds)
        I_n = torch.eye(n, dtype=DTYPE, device=DEVICE)
        I_P = torch.eye(self.pareto_sets.shape[1], dtype=DTYPE, device=DEVICE)
        per_objective = []
        with torch.no_grad():
            for gp in model.models:
                H_prior = torch.logdet(gp.posterior(Xp).mvn.covariance_matrix + 1e-6 * I_n)
                H_cond = 0.0
                for s in range(self.pareto_sets.shape[0]):
                    K = gp.posterior(torch.cat([Xp, self.pareto_sets[s]])).mvn.covariance_matrix
                    K11, K12, K22 = K[:n, :n], K[:n, n:], K[n:, n:]
                    schur = K11 - K12 @ torch.linalg.solve(K22 + 1e-6 * I_P, K12.T)
                    H_cond = H_cond + torch.logdet(schur + 1e-6 * I_n)
                H_cond = H_cond / self.pareto_sets.shape[0]
                per_objective.append(float(0.5 * (H_prior - H_cond)))
        return float(sum(per_objective)), per_objective
