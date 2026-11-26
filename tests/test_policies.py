import numpy as np
import torch

from resource_allocation.acq_ucb import AllocationOption, AllocationResults
from resource_allocation.decision_state import DecisionState, StrategyOutcome
from resource_allocation.fixed_policy import (
    FixedExploitPolicy,
    FixedMixedPolicy,
    GPHedgePolicy,
    JESOnlyPolicy,
    RandomPolicy,
    RuleBasedPolicy,
)


def _options(n_opts=3, total=2, d=4):
    """Option i has total-i exploit points and i explore points."""
    opts = []
    for i in range(n_opts):
        pts = np.random.default_rng(i).random((total, d))
        opts.append(AllocationOption(
            num_exploitation=total - i, num_exploration=i,
            exploitation_points=pts[: total - i], exploration_points=pts[total - i:],
            hypervolume_improvement=0.0, information_gain=0.0, total_batch_size=total,
        ))
    return opts


def _state(options=None, budget=20500.0, time=100.0, initial_budget=None, initial_time=None,
           outcomes=(), recent_events=(), announced_budget=None, announced_time=None,
           context=None):
    return DecisionState(
        iteration=10,
        budget_remaining=budget, time_remaining=time,
        cost_per_point=100.0, time_per_point=1.0,
        strategy_outcomes=list(outcomes),
        allocation_options=AllocationResults(options=options or _options()),
        initial_budget=initial_budget, initial_time=initial_time,
        recent_events=list(recent_events),
        announced_budget_remaining=announced_budget,
        announced_time_remaining=announced_time,
        context=context,
    )


def _out(n_explore=0, added=0, actual=0.0):
    return StrategyOutcome(
        iteration=0, n_exploit=2 - n_explore, n_explore=n_explore,
        score_before=0.0, score_after=0.0, improvement=0.0,
        pareto_points_added=added, pareto_points_improved=0,
        expected_improvement=0.0, actual_improvement=actual,
    )


# RuleBasedPolicy

def test_rule_after_explore():
    opt, reason, _ = RuleBasedPolicy().make_decision(_state(outcomes=[_out(n_explore=1, added=1)]))
    assert opt == 0 and reason.startswith("after_explore")


def test_rule_endgame():
    # 1000 budget / 100 cost = 10 evaluations left, below 25
    opt, reason, _ = RuleBasedPolicy().make_decision(_state(budget=1000.0))
    assert opt == 0 and reason.startswith("endgame")


def test_rule_stagnation():
    outs = [_out(added=0), _out(added=0)]
    opt, reason, _ = RuleBasedPolicy().make_decision(_state(outcomes=outs))
    assert opt == 2 and reason.startswith("stagnation")


def test_rule_crowding():
    # HV gain per added point: 0.3, 0.2, 0.1 (strictly decreasing)
    outs = [_out(added=2, actual=0.6), _out(added=2, actual=0.4), _out(added=2, actual=0.2)]
    opt, reason, _ = RuleBasedPolicy().make_decision(_state(outcomes=outs))
    assert opt == 1 and reason.startswith("crowding")


def test_rule_default():
    # gain per point rising, so crowding does not fire
    outs = [_out(added=1, actual=0.1), _out(added=1, actual=0.2), _out(added=1, actual=0.3)]
    opt, reason, _ = RuleBasedPolicy().make_decision(_state(outcomes=outs))
    assert opt == 0 and reason.startswith("default")


# FixedMixedPolicy

def test_mixed_uses_initial_base_without_cut():
    # 5000 / 20500 = 0.24 remaining, exploit phase
    state = _state(budget=5000.0, initial_budget=20500.0, initial_time=100.0)
    opt, _, _ = FixedMixedPolicy().make_decision(state)
    assert opt == 0


def test_mixed_resets_base_on_cut():
    policy = FixedMixedPolicy()
    opt, _, _ = policy.make_decision(_state(budget=5000.0, initial_budget=20500.0, initial_time=100.0))
    assert opt == 0
    # the cut resets the base to 5000, so 5000 is now 100% remaining
    opt, _, _ = policy.make_decision(_state(budget=5000.0, initial_budget=20500.0, initial_time=100.0,
                                            recent_events=["cut"]))
    assert opt == 2


def test_mixed_announced_value_counts_as_cut():
    policy = FixedMixedPolicy()
    state = _state(budget=5000.0, initial_budget=20500.0, initial_time=100.0, announced_budget=5000.0)
    opt, _, _ = policy.make_decision(state)
    assert opt == 2


# JES-only, qEHVI-only, Random

def test_jes_only_returns_last():
    opt, _, _ = JESOnlyPolicy().make_decision(_state())
    assert opt == 2


def test_exploit_only_returns_zero():
    opt, _, _ = FixedExploitPolicy().make_decision(_state())
    assert opt == 0


def test_random_covers_all_and_is_seeded():
    state = _state()
    policy = RandomPolicy(seed=3)
    draws = [policy.make_decision(state)[0] for _ in range(300)]
    assert set(draws) == {0, 1, 2}
    policy_b = RandomPolicy(seed=3)
    draws_b = [policy_b.make_decision(state)[0] for _ in range(300)]
    assert draws == draws_b


# GP-Hedge

class _StubGP:
    """predict() returns a large mean for the given points and a small mean otherwise."""

    def __init__(self, dominant_points):
        self.dominant = dominant_points

    def predict(self, model, X, chunk_size=2000):
        X = X.numpy() if torch.is_tensor(X) else X
        mu = np.array([[1.0, 1.0] if any(np.allclose(x, d) for d in self.dominant) else [0.1, 0.1]
                       for x in X])
        return mu, np.ones_like(mu)


def test_gp_hedge_concentrates_on_dominant_option():
    opts = _options()
    ctx = {
        "gp_manager": _StubGP(opts[2].all_points),
        "model": None,
        "pareto_Y_norm": torch.tensor([[0.5, 0.5]], dtype=torch.double),
        "ref_point_norm": torch.zeros(2, dtype=torch.double),
    }
    policy = GPHedgePolicy(seed=0)
    for _ in range(10):
        policy.make_decision(_state(options=opts, context=ctx))
    assert policy.probs[2] > 0.8
