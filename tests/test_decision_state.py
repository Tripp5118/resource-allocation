from resource_allocation.decision_state import DecisionState, build_strategy_outcome
import numpy as np
import pytest


def test_decision_state_accepts_objective_names_list():
    state = DecisionState(
        iteration=1,
        budget_remaining=1000.0,
        time_remaining=10.0,
        cost_per_point=100.0,
        time_per_point=1.0,
        strategy_outcomes=[],
        objective_names=["Ms", "LogHc", "LogHv"],
        best_objectives=[0.5, -1.2, 0.9],
    )
    assert state.objective_names == ["Ms", "LogHc", "LogHv"]
    assert len(state.best_objectives) == 3


def test_decision_state_default_2_objectives():
    state = DecisionState(
        iteration=1,
        budget_remaining=500.0,
        time_remaining=5.0,
        cost_per_point=50.0,
        time_per_point=1.0,
        strategy_outcomes=[],
    )
    assert len(state.objective_names) == 2


def test_build_strategy_outcome_fields():
    outcome = build_strategy_outcome(
        iteration=1,
        selected_option_idx=2,
        n_exploit=3,
        n_explore=2,
        score_before=0.5,
        score_after=0.6,
        pareto_before={"num_points": 4, "hypervolume": 1.2},
        pareto_after={"num_points": 5, "hypervolume": 1.5, "points_improved": 0},
    )
    assert outcome.pareto_points_added == 1
    assert outcome.actual_improvement == pytest.approx(0.3)


def _agent_state_at(iteration):
    from resource_allocation.agent_manager import BOAgent, ResourceEvent
    from resource_allocation.decision_maker import BalancedPolicyDecisionMaker
    from resource_allocation.acq_ucb import AllocationResults

    agent = BOAgent(decision_maker=BalancedPolicyDecisionMaker(), log_dir=None)
    agent.add_event(ResourceEvent(6, "budget_change", "cut", lambda b: 5000.0))
    X = np.zeros((3, 2))
    Y = np.ones((3, 2))
    return agent._build_decision_state(
        iteration=iteration,
        budget_remaining=10000.0,
        time_remaining=5.0,
        cost_per_point=1.0,
        time_per_point=0.1,
        X_history=X,
        Y_history=Y,
        allocation_results=AllocationResults(options=[]),
        max_batch_size=2,
        score_fn=lambda Y: Y[:, 0],
        pareto_front_info=None,
    )


def test_announced_budget_visible_one_iteration_before_event():
    assert _agent_state_at(5).announced_budget_remaining == 5000.0
    assert _agent_state_at(4).announced_budget_remaining is None
