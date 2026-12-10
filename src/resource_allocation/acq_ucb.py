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


# Exploration arms selectable with --explore-acq: the name the agent sees and what the arm does. The agent's
# system prompt is filled from here, so an arm with no entry cannot be run.
EXPLORE_ARMS = {
    "jes": ("JES", "joint entropy search: points that most reduce the GP's uncertainty about where the Pareto front lies"),
    "maxvar": ("MaxVar", "maximum variance: the pool points with the largest GP posterior variance, summed over objectives; ignores the front"),
    "varred": ("IVR", "integrated variance reduction: points whose measurement most reduces GP variance averaged over a 1000-point subsample of the whole candidate pool; ignores the front and the measured values"),
    "farpoint": ("FarPoint", "farthest-point sampling: each point is the candidate farthest from every evaluated point and every point already in the batch; ignores the GP"),
    "ucb": ("UCB", "scalarized upper confidence bound: each point maximizes mean + beta * std under random weights over the objectives"),
}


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
        explore_acq: str = "jes",
        ucb_beta: float = 2.0,
    ):
        if bounds.shape[0] != 2:
            raise ValueError(f"bounds must have shape (2, d), got {bounds.shape}")
        if explore_acq not in EXPLORE_ARMS:
            raise ValueError(f"explore_acq must be one of {', '.join(EXPLORE_ARMS)}; got {explore_acq!r}")

        self.explore_acq = explore_acq
        self.ucb_beta = ucb_beta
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

    def _reference(self) -> torch.Tensor:
        """Points IVR averages variance over: the unmasked pool draw when stocks mask candidates, else the pool."""
        ref = getattr(self, "ivr_reference", None)
        return self.pool_norm if ref is None else normalize(ref, self.bounds)

    def _denormalize(self, normalized_points: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
        return bounds[0] + normalized_points * (bounds[1] - bounds[0])

    def _normalize_points(self, points: torch.Tensor) -> torch.Tensor:
        return normalize(points.to(dtype=DTYPE, device=DEVICE), self.bounds)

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
        self.pool_F, self.pool_norm = F, pool_norm  # kept for menu_metrics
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
            if self.explore_acq == "maxvar":
                explore_norm = self._maxvar_points(model, choices, num_exploration)
            elif self.explore_acq == "varred":
                explore_norm = self._varred_points(model, choices, num_exploration)
            elif self.explore_acq == "farpoint":
                explore_norm = self._farpoint_points(model, choices, num_exploration, pending)
            elif self.explore_acq == "ucb":
                explore_norm = self._ucb_points(model, choices, num_exploration)
            else:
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

    def _maxvar_points(self, model: ModelListGP, choices: torch.Tensor, q: int) -> torch.Tensor:
        """Pure exploration arm: the q pool points with the largest posterior variance, summed over
        objectives after dividing each by the variance of its training targets. No reference to the Pareto front."""
        with torch.no_grad():
            score = torch.zeros(choices.shape[0], dtype=DTYPE, device=DEVICE)
            for gp in model.models:
                var = torch.cat([gp.posterior(choices[s : s + 2000]).variance.squeeze(-1) for s in range(0, choices.shape[0], 2000)])
                score += var / gp.train_targets.var().clamp_min(1e-9)
        return choices[torch.topk(score, q).indices]

    def _varred_points(self, model: ModelListGP, choices: torch.Tensor, q: int, n_sub: int = 1000) -> torch.Tensor:
        """Integrated variance reduction: greedily pick the q candidates that most reduce the average posterior
        variance over a pool subsample, summed over objectives (each divided by its training-target variance).
        Rank-1 posterior updates between picks; noise-free conditioning."""
        sub = self._reference()[:n_sub]
        n_sub = sub.shape[0]  # a stock-masked pool can hold fewer than n_sub points
        n_c = choices.shape[0]
        picked = []
        with torch.no_grad():
            Ks = []
            for gp in model.models:
                K = gp.posterior(torch.cat([sub, choices])).mvn.covariance_matrix / gp.train_targets.var().clamp_min(1e-9)
                Ks.append(K.clone())
            for _ in range(q):
                score = torch.zeros(n_c, dtype=DTYPE, device=DEVICE)
                for K in Ks:
                    Csc = K[:n_sub, n_sub:]                      # cov(sub, candidates)
                    var_c = torch.diagonal(K)[n_sub:].clamp_min(1e-9)
                    score += (Csc ** 2).mean(0) / var_c           # mean variance drop over sub per candidate
                if picked:
                    score[picked] = -float("inf")
                j = int(torch.argmax(score))
                picked.append(j)
                for K in Ks:                                      # condition every covariance on candidate j
                    k_j = K[:, n_sub + j]
                    K -= torch.outer(k_j, k_j) / k_j[n_sub + j].clamp_min(1e-9)
        return choices[picked]

    def _ucb_scores(self, model: ModelListGP, choices: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Weighted sum of per-objective UCBs (mu + beta*sigma on standardized targets); random weights per pick, Paria et al. 2019."""
        ucb = []
        with torch.no_grad():
            for gp in model.models:
                post = [gp.posterior(choices[s : s + 2000]) for s in range(0, choices.shape[0], 2000)]
                mu = torch.cat([p.mean.squeeze(-1) for p in post])
                sd = torch.cat([p.variance.squeeze(-1).clamp_min(0).sqrt() for p in post])
                scale = gp.train_targets.std().clamp_min(1e-9)
                ucb.append((mu + self.ucb_beta * sd) / scale)
            U = torch.stack(ucb, -1)                      # (n, M)
            return (weights * U).sum(-1)

    def _ucb_points(self, model: ModelListGP, choices: torch.Tensor, q: int) -> torch.Tensor:
        """Exploration arm: q picks, each the argmax of a scalarized UCB under fresh random simplex weights."""
        M = len(model.models)
        picked = []
        for _ in range(q):
            w = torch.distributions.Dirichlet(torch.ones(M, dtype=DTYPE, device=DEVICE)).sample()
            score = self._ucb_scores(model, choices, w)
            if picked:
                score[picked] = -float("inf")
            picked.append(int(torch.argmax(score)))
        return choices[picked]

    def _farpoint_points(self, model: ModelListGP, choices: torch.Tensor, q: int, pending: Optional[torch.Tensor]) -> torch.Tensor:
        """Farthest-point (maximin) sampling: each pick is the candidate farthest from every evaluated point
        and every point already in the batch. Model-free coverage of the design space."""
        X = model.models[0].train_inputs[0]
        if pending is not None and pending.shape[0] > 0:
            X = torch.cat([X, pending])
        picked = []
        with torch.no_grad():
            dmin = torch.cdist(choices, X).min(1).values
            for _ in range(q):
                if picked:
                    dmin[picked] = -1.0
                j = int(torch.argmax(dmin))
                picked.append(j)
                dmin = torch.minimum(dmin, torch.cdist(choices, choices[j : j + 1]).squeeze(1))
        return choices[picked]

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
        """Per pool point: qEHVI value, and the exploration arm's score (JES value, or for IVR the mean
        pool-variance reduction from measuring that point alone)."""
        pool_norm = normalize(X_pool.to(dtype=DTYPE, device=DEVICE), self.bounds)
        qehvi = self._qlogehvi(model, pareto_front, reference_point, mc_samples)
        ehvi_scores = []
        with torch.no_grad():
            for start in range(0, pool_norm.shape[0], 1000):
                ehvi_scores.append(torch.exp(qehvi(pool_norm[start : start + 1000].unsqueeze(1))))
            if self.explore_acq == "varred":
                explore = self._varred_scores(model, pool_norm)
            elif self.explore_acq == "ucb":
                explore = self._ucb_scores(model, pool_norm, torch.full((len(model.models),), 1.0 / len(model.models), dtype=DTYPE, device=DEVICE))
            else:
                jes = self._jes(model, None)
                explore = torch.cat([jes(pool_norm[s : s + 1000].unsqueeze(1)) for s in range(0, pool_norm.shape[0], 1000)])
        return torch.cat(ehvi_scores).cpu().numpy(), explore.cpu().numpy()

    def _varred_scores(self, model: ModelListGP, choices: torch.Tensor, n_sub: int = 1000) -> torch.Tensor:
        """Mean pool-variance reduction from measuring each candidate alone, summed over objectives (scaled)."""
        sub = self._reference()[:n_sub]
        n_sub = sub.shape[0]
        score = torch.zeros(choices.shape[0], dtype=DTYPE, device=DEVICE)
        with torch.no_grad():
            for gp in model.models:
                scale = gp.train_targets.var().clamp_min(1e-9)
                var_c = torch.cat([gp.posterior(choices[s : s + 2000]).variance.squeeze(-1) for s in range(0, choices.shape[0], 2000)])
                for s in range(0, choices.shape[0], 500):
                    C = gp.posterior(torch.cat([sub, choices[s : s + 500]])).mvn.covariance_matrix[:n_sub, n_sub:]
                    score[s : s + 500] += (C ** 2).mean(0) / var_c[s : s + 500].clamp_min(1e-9) / scale
        return score

    def batch_variance_reduction(self, model: ModelListGP, points: np.ndarray, n_sub: int = 1000) -> float:
        """Expected mean pool-variance reduction from evaluating the batch, averaged over objectives (scaled)."""
        pts = normalize(torch.as_tensor(points, dtype=DTYPE, device=DEVICE), self.bounds)
        sub = self._reference()[:n_sub]
        q = pts.shape[0]
        total = 0.0
        with torch.no_grad():
            for gp in model.models:
                C = gp.posterior(torch.cat([pts, sub])).mvn.covariance_matrix
                Cbb, Cpb = C[:q, :q], C[q:, :q]
                r = (Cpb @ torch.linalg.solve(Cbb + 1e-6 * torch.eye(q, dtype=C.dtype, device=C.device), Cpb.T)).diagonal()
                total += float(r.mean() / gp.train_targets.var().clamp_min(1e-9))
        return total / len(model.models)

    def batch_nlpd_change(self, model: ModelListGP, points: np.ndarray, n_sub: int = 1000) -> float:
        """Predicted change in the GP's mean Gaussian NLPD (with observation noise, as the final score uses) over the
        same pool subset as batch_variance_reduction, if the GP is right and its hyperparameters do not change:
        mean of 0.5*log((s2 - r + noise) / (s2 + noise)), averaged over objectives. Never positive; in nats, so it does
        not depend on how the objectives are scaled. Conditions on noisy observations of the batch."""
        pts = normalize(torch.as_tensor(points, dtype=DTYPE, device=DEVICE), self.bounds)
        sub = self._reference()[:n_sub]
        q = pts.shape[0]
        total = 0.0
        with torch.no_grad():
            for gp in model.models:
                C = gp.posterior(torch.cat([pts, sub])).mvn.covariance_matrix
                n2 = gp.likelihood.noise.reshape(-1)[0]
                Cbb, Cpb, s2 = C[:q, :q], C[q:, :q], C[q:, q:].diagonal()
                r = (Cpb @ torch.linalg.solve(Cbb + n2 * torch.eye(q, dtype=C.dtype, device=C.device), Cpb.T)).diagonal()
                total += float((0.5 * torch.log((s2 - r + n2).clamp_min(1e-12) / (s2 + n2))).mean())
        return total / len(model.models)

    def pool_mean_variance(self, model: ModelListGP, n_sub: int = 1000) -> float:
        """Mean GP variance over the pool, same subset and scaling as batch_variance_reduction."""
        sub = self._reference()[:n_sub]
        with torch.no_grad():
            return sum(float(gp.posterior(sub).variance.mean() / gp.train_targets.var().clamp_min(1e-9))
                       for gp in model.models) / len(model.models)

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
