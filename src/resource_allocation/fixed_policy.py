# resource_allocation/fixed_policy.py
"""
Non-LLM decision policies for BO comparison baselines.

- FixedMixedPolicy: explore → balanced → exploit, driven by resources remaining.
- JESOnlyPolicy: always the last option (all JES).
- FixedExploitPolicy: always option 0 (all qEHVI).
- RuleBasedPolicy: fixed rules over recent outcomes.
- RandomPolicy: uniform random option per call.
- GPHedgePolicy: GP-Hedge bandit over options.
- DepletionQEHVIPolicy: all-qEHVI batches, points chosen by EHVI per unit of remaining stock used.
- PureExploitation / PureExploration: legacy helpers still imported by batched_runs.
"""

import numpy as np
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.transforms import normalize
from typing import List, Optional, Tuple

from resource_allocation.decision_maker import DecisionMaker
from resource_allocation.decision_state import DecisionState
from resource_allocation.pareto import pareto_mask
from resource_allocation.acq_ucb import AllocationOption
from resource_allocation.stock import grams


def _effective_resources(state: DecisionState) -> Tuple[float, float, int]:
    """Budget and time remaining (lowered to an announced value if one is set), and the evaluations they allow."""
    b = state.budget_remaining
    if state.announced_budget_remaining is not None:
        b = min(b, state.announced_budget_remaining)
    t = state.time_remaining
    if state.announced_time_remaining is not None:
        t = min(t, state.announced_time_remaining)
    q = state.allocation_options.options[0].total_batch_size
    evals_left = min(int(b // state.cost_per_point), int(t // state.time_per_point) * q)
    return b, t, evals_left


class FixedMixedPolicy(DecisionMaker):
    """
    Phase-based policy. No LLM calls.

    Phases driven by the fraction of budget/time remaining, relative to a base:
      Explore   (fraction > explore_threshold=0.75)          : last option
      Balanced  (exploit_threshold < fraction ≤ 0.75)        : middle option
      Exploit   (fraction ≤ exploit_threshold=0.25)          : option 0
    Endgame (fraction ≤ endgame_fraction=0.20) forces option 0.

    The base starts at state.initial_budget / state.initial_time and is reset to the
    current budget/time on any iteration with recent_events or an announced
    budget/time value, so the schedule re-plans over what is left after a cut.
    The phase never moves backward, so a cut cannot restart exploration.
    """

    def __init__(
        self,
        explore_threshold: float = 0.75,
        exploit_threshold: float = 0.25,
        endgame_fraction:  float = 0.20,
    ):
        self.explore_threshold = explore_threshold
        self.exploit_threshold = exploit_threshold
        self.endgame_fraction  = endgame_fraction
        self._base = None

    def _resource_fraction(self, state: DecisionState, b: float, t: float) -> Optional[float]:
        if self._base is None:
            self._base = (state.initial_budget, state.initial_time)
        if (state.recent_events or state.announced_budget_remaining is not None
                or state.announced_time_remaining is not None):
            self._base = (b, t)
        base_b, base_t = self._base
        fracs = []
        if base_b and base_b > 0:
            fracs.append(b / base_b)
        if base_t and base_t > 0:
            fracs.append(t / base_t)
        return min(fracs) if fracs else None

    def make_decision(
        self, state: DecisionState
    ) -> Tuple[int, str, Optional[dict]]:
        num_options = len(state.allocation_options.options)
        b, t, _ = _effective_resources(state)
        frac = self._resource_fraction(state, b, t)

        if frac is not None and frac <= self.endgame_fraction:
            rank = 3
        elif frac is None or frac > self.explore_threshold:
            rank = 0
        elif frac > self.exploit_threshold:
            rank = 1
        else:
            rank = 2
        # Phases only move forward: rebasing after a cut must not send the schedule back to explore.
        self._rank = max(rank, getattr(self, "_rank", 0))
        phase = ("explore", "balanced", "exploit", "endgame")[self._rank]
        option = {0: num_options - 1, 1: (num_options - 1) // 2}.get(self._rank, 0)

        return option, f"FixedMixedPolicy ({phase}): option {option}", None


class ExploitFirstPolicy(FixedMixedPolicy):
    """Fixed-Mixed in reverse, same 50% exploration share: all qEHVI while more than 75% of the budget is left,
    1 qEHVI + 1 IVR in the middle, all IVR in the last 25%. Tests whether the order of exploring and exploiting
    matters, against Fixed-Mixed (explore first) and Random-50pct-IVR (random order)."""

    def make_decision(self, state: DecisionState) -> Tuple[int, str, Optional[dict]]:
        n = len(state.allocation_options.options)
        super().make_decision(state)  # advances self._rank with the same thresholds and re-planning
        rank = min(self._rank, 2)
        option = {0: 0, 1: (n - 1) // 2}.get(rank, n - 1)
        return option, f"ExploitFirstPolicy ({('exploit', 'balanced', 'explore')[rank]}): option {option}", None


class JESOnlyPolicy(DecisionMaker):
    """Always the last option (all JES)."""

    def make_decision(
        self, state: DecisionState
    ) -> Tuple[int, str, Optional[dict]]:
        option = len(state.allocation_options.options) - 1
        return option, "JESOnlyPolicy: last option (all JES)", None


class FixedExploitPolicy(DecisionMaker):
    """Always option 0 (all qEHVI)."""

    def make_decision(
        self, state: DecisionState
    ) -> Tuple[int, str, Optional[dict]]:
        return 0, "FixedExploitPolicy: option 0 (all qEHVI)", None


class RuleBasedPolicy(DecisionMaker):
    """
    Fixed rules over recent outcomes, checked in order. The first rule that fires picks the option.
    Outcomes are oldest first in state.strategy_outcomes.
    """

    def __init__(self, endgame_evals: int = 25):
        self.endgame_evals = endgame_evals

    def make_decision(
        self, state: DecisionState
    ) -> Tuple[int, str, Optional[dict]]:
        options = state.allocation_options.options
        outcomes = state.strategy_outcomes
        _, _, evals_left = _effective_resources(state)
        exploit_only = [o for o in outcomes if o.n_explore == 0]
        exploit_adding = [o for o in exploit_only if o.pareto_points_added > 0]

        if outcomes and outcomes[-1].n_explore > 0:
            return 0, "after_explore: last outcome used exploration, selecting option 0", None
        if evals_left < self.endgame_evals:
            return 0, f"endgame: {evals_left} evaluations left, selecting option 0", None
        last_two = exploit_only[-2:]
        if len(last_two) == 2 and all(o.pareto_points_added == 0 for o in last_two):
            return len(options) - 1, "stagnation: last 2 all-qEHVI iterations added no points, selecting last option", None
        last_three = exploit_adding[-3:]
        if len(last_three) == 3:
            ratios = [o.actual_improvement / o.pareto_points_added for o in last_three]
            if ratios[0] > ratios[1] > ratios[2]:
                return len(options) // 2, "crowding: HV gain per added point fell for 3 iterations, selecting middle option", None
        return 0, "default: selecting option 0", None


class Random75Policy(DecisionMaker):
    """Each of the q points is exploratory with probability p (0.75): the number of JES points is
    Binomial(q, p), so every option, including all-qEHVI, stays possible."""

    def __init__(self, seed: int, p_explore: float = 0.75):
        self._rng = np.random.default_rng(seed)
        self.p = p_explore

    def make_decision(self, state: DecisionState) -> Tuple[int, str, Optional[dict]]:
        opts = state.allocation_options.options
        n_jes = int(self._rng.binomial(opts[0].total_batch_size, self.p))
        option = next(i for i, o in enumerate(opts) if o.num_exploration == n_jes)
        return option, f"Random75Policy: {n_jes} JES points, option {option}", None

    def fast_forward(self, n_calls: int, batch_size: int):
        self._rng.binomial(batch_size, self.p, size=n_calls)


class ReplayPolicy(DecisionMaker):
    """Plays back a fixed sequence of exploration counts (one per call), e.g. another seed's Rule-Based run, so
    the same number and rough timing of exploration points is used without reading this run's state.
    Calls past the end of the sequence take all qEHVI."""

    def __init__(self, n_explore: List[int], source: str = ""):
        self.n_explore, self.source, self._i = [int(k) for k in n_explore], source, 0

    def make_decision(self, state: DecisionState) -> Tuple[int, str, Optional[dict]]:
        k = self.n_explore[self._i] if self._i < len(self.n_explore) else 0
        self._i += 1
        opts = state.allocation_options.options
        option = next(i for i, o in enumerate(opts) if o.num_exploration == k)
        return option, f"ReplayPolicy: {k} exploration points from {self.source}, option {option}", None


class ForcedAtPolicy(DecisionMaker):
    """Wraps a policy and overrides its choice at one iteration. The wrapped policy is still called
    there, so a seeded random policy draws the same numbers afterwards in every branch."""

    def __init__(self, base: DecisionMaker, iteration: int, option: int):
        self.base, self.iteration, self.option = base, iteration, option

    def make_decision(self, state: DecisionState) -> Tuple[int, str, Optional[dict]]:
        idx, reason, extra = self.base.make_decision(state)
        if state.iteration == self.iteration:
            return self.option, f"forced option {self.option} at iteration {self.iteration}", extra
        return idx, reason, extra


class RandomPolicy(DecisionMaker):
    """Uniform random option on every call, from a seeded generator."""

    def __init__(self, seed: int):
        self._rng = np.random.default_rng(seed)

    def make_decision(
        self, state: DecisionState
    ) -> Tuple[int, str, Optional[dict]]:
        option = int(self._rng.integers(len(state.allocation_options.options)))
        return option, f"RandomPolicy: option {option}", None

    def fast_forward(self, n_calls: int, batch_size: int):
        for _ in range(n_calls):
            self._rng.integers(batch_size + 1)


class GPHedgePolicy(DecisionMaker):
    """
    GP-Hedge bandit over option positions.

    Each call first credits the previous call's options: reward for option i is the percent
    hypervolume gain the GP predicts for adding option i's points to the current Pareto front.
    Then it samples an option from softmax(eta * cumulative reward).
    """

    def __init__(self, seed: int, eta: float = 1.0):  # ponytail: fixed eta, tune only if Hedge never commits
        self.eta = eta
        self._rng = np.random.default_rng(seed)
        self._gains = None
        self._prev_points = None
        self.probs = None

    def _reward(self, ctx: dict, points: np.ndarray) -> float:
        mu, _ = ctx["gp_manager"].predict(ctx["model"], torch.tensor(points))
        Y = ctx["pareto_Y_norm"]
        hv = Hypervolume(ref_point=ctx["ref_point_norm"])
        hv_before = hv.compute(Y[pareto_mask(Y)])
        Y_after = torch.cat([Y, torch.as_tensor(mu, dtype=Y.dtype, device=Y.device)])
        hv_after = hv.compute(Y_after[pareto_mask(Y_after)])
        return 100.0 * (hv_after - hv_before) / hv_before

    def make_decision(
        self, state: DecisionState
    ) -> Tuple[int, str, Optional[dict]]:
        option = self.step(state.context, [opt.all_points for opt in state.allocation_options.options])
        return option, f"GPHedgePolicy: option {option}, probs={np.round(self.probs, 3).tolist()}", None

    def step(self, ctx: dict, option_points: List[np.ndarray]) -> int:
        if self._gains is None:
            self._gains = np.zeros(len(option_points))
        if self._prev_points is not None:
            for i, points in enumerate(self._prev_points):
                self._gains[i] += self._reward(ctx, points)

        z = self.eta * self._gains
        p = np.exp(z - z.max())
        p /= p.sum()
        self.probs = p
        option = int(self._rng.choice(len(p), p=p))
        self._prev_points = option_points
        return option


def depletion_pick(log_ehvi, G: np.ndarray, R: np.ndarray, q: int) -> List[int]:
    """Greedy q picks, each the argmax of log_ehvi(picked) - log c(x), with c(x) = sum_e G[x, e] / R_e and
    R_e the remaining stock minus the grams of points already picked. log_ehvi(picked) returns one value per candidate."""
    picked: List[int] = []
    for _ in range(q):
        R_left = R - G[picked].sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            c = np.where(G > 0, G / np.maximum(R_left, 1e-12), 0.0).sum(axis=1)
        score = np.asarray(log_ehvi(picked), dtype=float) - np.log(np.maximum(c, 1e-12))
        score[picked] = -np.inf
        picked.append(int(np.argmax(score)))
    return picked


class DepletionQEHVIPolicy(DecisionMaker):
    """All-qEHVI batches whose points are picked by expected improvement per unit cost (Snoek, Larochelle and
    Adams 2012), with EHVI in place of EI and cost c(x) = sum over stocked elements of grams used / grams remaining,
    so an element gets dearer as its stock runs down. Needs --stock-level."""

    def make_decision(self, state: DecisionState) -> Tuple[int, str, Optional[dict]]:
        ctx = state.context
        if ctx.get("stock_remaining") is None:
            raise ValueError("qEHVI-depletion prices points by remaining stock; run it with --stock-level")
        acq_m, X_pool, labels, rem = ctx["acq_manager"], ctx["X_pool"], ctx["stock_labels"], ctx["stock_remaining"]
        X = X_pool.cpu().numpy()
        G = grams(X, labels)[:, [labels.index(e) for e in rem]]
        R = np.array(list(rem.values()), dtype=float)
        pool_norm = normalize(X_pool, acq_m.bounds)
        acq = acq_m._qlogehvi(ctx["model"], ctx["pareto_Y_norm"], ctx["ref_point_norm"], ctx["mc_samples"])

        def log_ehvi(picked):
            """log of the EHVI each candidate adds on top of the points already picked (so cost prices only x's
            own gain): log(EHVI(picked + x) - EHVI(picked)); -inf where x adds nothing."""
            acq.set_X_pending(pool_norm[picked] if picked else None)
            with torch.no_grad():
                lj = torch.cat([acq(pool_norm[s : s + 512].unsqueeze(1))
                                for s in range(0, len(pool_norm), 512)])
                if not picked:
                    return lj.cpu().numpy()
                acq.set_X_pending(None)
                lp = acq(pool_norm[picked].unsqueeze(0))
                d = (lp - lj).clamp_max(0.0)
                return torch.where(lj > lp, lj + torch.log1p(-torch.exp(d)), torch.full_like(lj, -torch.inf)).cpu().numpy()

        opts = state.allocation_options.options
        q = opts[0].total_batch_size
        pts = X[depletion_pick(log_ehvi, G, R, q)]
        option = AllocationOption(
            num_exploitation=q, num_exploration=0, exploitation_points=pts,
            exploration_points=np.empty((0, X.shape[1])), hypervolume_improvement=0.0, information_gain=0.0,
            total_batch_size=q, is_custom=True)
        option.hypervolume_improvement = acq_m._evaluate_hypervolume_improvement(
            ctx["model"], pts, ctx["pareto_Y_norm"], ctx["ref_point_norm"], ctx["mc_samples"])
        option.information_gain, option.information_gain_per_objective = acq_m._evaluate_mutual_information(ctx["model"], pts)
        opts.append(option)
        return len(opts) - 1, "DepletionQEHVIPolicy: all qEHVI, EHVI per unit of remaining stock", None


# ---------------------------------------------------------------------------
# Legacy helpers (old select_points interface, used by batched_runs)
# ---------------------------------------------------------------------------

class PureExploitation:
    """Pure exploitation policy: Select all 5 points from exploitation acquisition."""

    def __init__(self):
        self.name = "Pure_Exploitation"

    def select_points(self, allocation_results) -> Tuple[np.ndarray, str]:
        """
        Select all 5 points from exploitation (option 0).

        Args:
            allocation_results: AllocationResults object with options

        Returns:
            points: (5, d) array of selected points
            reasoning: Explanation string
        """
        # Option 0 is always full exploitation (5 exploit, 0 explore)
        option = allocation_results.options[0]

        # Get all exploitation points
        points = option.exploitation_points

        reasoning = (
            f"Pure Exploitation Strategy: Selected all {option.num_exploitation} points "
            f"from exploitation acquisition (full greedy optimization)."
        )

        return points, reasoning


class PureExploration:
    """Pure exploration policy: Select all 5 points from exploration acquisition."""

    def __init__(self):
        self.name = "Pure_Exploration"

    def select_points(self, allocation_results) -> Tuple[np.ndarray, str]:
        """
        Select all 5 points from exploration (option 5).

        Args:
            allocation_results: AllocationResults object with options

        Returns:
            points: (5, d) array of selected points
            reasoning: Explanation string
        """
        # Option 5 is always full exploration (0 exploit, 5 explore)
        option = allocation_results.options[-1]

        # Get all exploration points
        points = option.exploration_points

        reasoning = (
            f"Pure Exploration Strategy: Selected all {option.num_exploration} points "
            f"from exploration acquisition (full diverse sampling)."
        )

        return points, reasoning
