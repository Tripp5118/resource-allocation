import json
from types import SimpleNamespace

import numpy as np

from resource_allocation.acq_ucb import AllocationOption, AllocationResults
from resource_allocation.decision_state import DecisionState, StrategyOutcome
from resource_allocation.qehvi_first_policy import QEHVIFirstDecisionMaker


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    model, provider = "fake", "fake"

    def create(self, messages):
        self.prompts.append(messages[0]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))])


def _options(n_opts=3, total=2, d=4):
    """Option i has total-i qEHVI points and i JES points."""
    opts = []
    for i in range(n_opts):
        pts = np.random.default_rng(i).random((total, d))
        opts.append(AllocationOption(
            num_exploitation=total - i, num_exploration=i,
            exploitation_points=pts[: total - i], exploration_points=pts[total - i:],
            hypervolume_improvement=0.5, information_gain=0.1, total_batch_size=total,
        ))
    return opts


def _outcome(iteration, n_explore, added, actual):
    return StrategyOutcome(
        iteration=iteration, n_exploit=2 - n_explore, n_explore=n_explore,
        score_before=0.0, score_after=0.0, improvement=actual,
        pareto_points_added=added, pareto_points_improved=0,
        expected_improvement=0.0, actual_improvement=actual,
        hv_before=1.0, hv_after=1.0 + actual,
    )


def _state(outcomes):
    return DecisionState(
        iteration=len(outcomes) + 1,
        budget_remaining=20500.0, time_remaining=100.0,
        cost_per_point=100.0, time_per_point=1.0,
        strategy_outcomes=outcomes,
        allocation_options=AllocationResults(options=_options()),
        problem_description="Test problem",
        objective_names=["Yield", "Hardness"],
    )


def _dm(llm, **kwargs):
    return QEHVIFirstDecisionMaker(llm, min_seconds_between_calls=0.0, **kwargs)


def test_llm_choice_is_returned():
    llm = FakeLLM("SELECTED_OPTION: 1\nREASONING: test")
    option, reasoning, _ = _dm(llm).make_decision(_state([_outcome(1, 0, 1, 0.1)]))
    assert option == 1
    assert reasoning == "test"
    assert len(llm.prompts) == 1


def test_prompt_mentions_jes_and_has_no_removed_terms_or_placeholders():
    llm = FakeLLM("SELECTED_OPTION: 0\nREASONING: test")
    _dm(llm).make_decision(_state([_outcome(1, 0, 1, 0.1)]))
    prompt = llm.prompts[0]
    assert "JES" in prompt
    for banned in ["qUCB", "beta", "β", "{", "}"]:
        assert banned not in prompt, banned


def test_unparseable_reply_falls_back_to_zero():
    llm = FakeLLM("I would pick the second one.")
    option, _, _ = _dm(llm).make_decision(_state([]))
    assert option == 0


def test_log_records_rule_based_choice(tmp_path):
    llm = FakeLLM("SELECTED_OPTION: 2\nREASONING: test")
    # Last outcome used JES, so the rule-based choice is Option 0.
    _dm(llm, log_dir=str(tmp_path)).make_decision(_state([_outcome(1, 1, 1, 0.1)]))
    with open(tmp_path / "qehvi_first_iteration_2.json") as f:
        record = json.load(f)
    assert record["selected_option"] == 2
    assert record["rule_based_choice"] == 0
