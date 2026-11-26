# resource_allocation/fixed_policy.py
"""
Non-LLM decision policies for BO comparison baselines.

- FixedMixedPolicy: explore → balanced → exploit, driven by resources remaining.
- JESOnlyPolicy: always the last option (all JES).
- FixedExploitPolicy: always option 0 (all qEHVI).
- RuleBasedPolicy: fixed rules over recent outcomes.
- RandomPolicy: uniform random option per call.
- GPHedgePolicy: GP-Hedge bandit over options.
- PureExploitation / PureExploration: legacy helpers still imported by batched_runs.
"""

import numpy as np
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume
from typing import Optional, Tuple

from resource_allocation.decision_maker import DecisionMaker
from resource_allocation.decision_state import DecisionState
from resource_allocation.pareto import pareto_mask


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
            option = 0
            phase  = "endgame"
        elif frac is None or frac > self.explore_threshold:
            option = num_options - 1          # all JES
            phase  = "explore"
        elif frac > self.exploit_threshold:
            option = (num_options - 1) // 2   # balanced (lower-middle)
            phase  = "balanced"
        else:
            option = 0                        # all qEHVI
            phase  = "exploit"

        return option, f"FixedMixedPolicy ({phase}): option {option}", None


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


class RandomPolicy(DecisionMaker):
    """Uniform random option on every call, from a seeded generator."""

    def __init__(self, seed: int):
        self._rng = np.random.default_rng(seed)

    def make_decision(
        self, state: DecisionState
    ) -> Tuple[int, str, Optional[dict]]:
        option = int(self._rng.integers(len(state.allocation_options.options)))
        return option, f"RandomPolicy: option {option}", None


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
        options = state.allocation_options.options
        if self._gains is None:
            self._gains = np.zeros(len(options))
        if self._prev_points is not None:
            for i, points in enumerate(self._prev_points):
                self._gains[i] += self._reward(state.context, points)

        z = self.eta * self._gains
        p = np.exp(z - z.max())
        p /= p.sum()
        self.probs = p
        option = int(self._rng.choice(len(p), p=p))
        self._prev_points = [opt.all_points for opt in options]
        return option, f"GPHedgePolicy: option {option}, probs={np.round(p, 3).tolist()}", None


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
