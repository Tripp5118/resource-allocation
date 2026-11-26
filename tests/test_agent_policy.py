import copy
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from resource_allocation.acq_ucb import AcquisitionFunctionManager, AllocationResults
from resource_allocation.agent_policy import REASON_CODES, TRACE_COLUMNS, AgentDecisionMaker
from resource_allocation.decision_state import DecisionState, ParetoStatus
from resource_allocation.gp_models import GPModelManager

DTYPE = torch.double
D = 3
FORCED = {"type": "function", "function": {"name": "commit"}}


@pytest.fixture(scope="module")
def base():
    rng = np.random.default_rng(0)
    bounds = torch.stack([torch.zeros(D, dtype=DTYPE), torch.ones(D, dtype=DTYPE)])
    X = torch.tensor(rng.random((30, D)), dtype=DTYPE)
    Y = torch.stack([-((X - c) ** 2).sum(-1) for c in (0.3, 0.6)], dim=-1)
    gp = GPModelManager(bounds)
    model = gp.fit_model(X, Y)
    acq = AcquisitionFunctionManager(bounds, n_objectives=2)
    pool = torch.tensor(rng.random((200, D)), dtype=DTYPE)
    front, ref = acq.compute_pareto_front(Y)
    options = acq.compute_all_allocations(model, front, ref, mc_samples=32, total_batch_size=2, acq_choices=pool)
    return dict(gp=gp, model=model, acq=acq, pool=pool, X=X, front=front, ref=ref, options=options)


def _state(base):
    ctx = {
        "model": base["model"], "gp_manager": base["gp"], "acq_manager": base["acq"],
        "X_pool": base["pool"], "X_history": base["X"].numpy(),
        "pareto_Y_norm": base["front"], "ref_point_norm": base["ref"], "mc_samples": 32,
    }
    return DecisionState(
        iteration=10, budget_remaining=5000.0, time_remaining=50.0,
        cost_per_point=100.0, time_per_point=1.0, strategy_outcomes=[],
        pareto_status=ParetoStatus(num_points=len(base["front"]), hypervolume=1.0, hypervolume_change=0.0,
                                   hypervolume_change_pct=0.0, points_added_last_iter=0,
                                   points_improved_last_iter=0, status="GROWING"),
        allocation_options=AllocationResults(options=copy.deepcopy(base["options"].options)),
        context=ctx,
    )


def _resp(content=None, calls=(), usage=True):
    msg = SimpleNamespace(content=content, tool_calls=[
        SimpleNamespace(id=cid, function=SimpleNamespace(name=name, arguments=json.dumps(args)))
        for cid, name, args in calls
    ] or None)
    u = SimpleNamespace(prompt_tokens=100, completion_tokens=20,
                        completion_tokens_details=SimpleNamespace(reasoning_tokens=5)) if usage else None
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=u)


class FakeClient:
    """Each script item is a response, or a function of the messages sent so far returning one."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.model, self.provider = "fake", "fake"

    def create(self, **kw):
        self.requests.append(copy.copy(kw))
        assert self.script, "script exhausted"
        item = self.script.pop(0)
        return item(kw["messages"]) if callable(item) else item


def _tool_result(messages, call_id):
    return next(json.loads(m["content"]) for m in messages if m["role"] == "tool" and m["tool_call_id"] == call_id)


def _commit_pair_from_shortlist(shortlist_id):
    return lambda messages: _commit_pair(messages, shortlist_id)


def _commit_pair(messages, shortlist_id):
    sl = _tool_result(messages, shortlist_id)
    q_id = sl["qehvi"][0]["id"]
    q_set = {r["id"] for r in sl["qehvi"]}
    j_id = next(r["id"] for r in sl["jes"] if r["id"] not in q_set)
    return _resp(calls=[("c2", "commit", {"option_index": None, "point_ids": [q_id, j_id],
                                          "reason_code": "default", "rationale": "pair"})])


def test_shortlist_then_commit_point_ids(base):
    state = _state(base)
    client = FakeClient([
        _resp(calls=[("c1", "shortlist", {})]),
        _commit_pair_from_shortlist("c1"),
    ])
    dm = AgentDecisionMaker(client)
    index, reasoning, beliefs = dm.make_decision(state)

    assert index == 3 and beliefs is None and reasoning == "pair"
    custom = state.allocation_options.options[3]
    assert custom.is_custom
    assert (custom.num_exploitation, custom.num_exploration) == (1, 1)
    sl = _tool_result(client.requests[1]["messages"], "c1")
    X = base["pool"].numpy()
    assert np.allclose(custom.exploitation_points[0], X[sl["qehvi"][0]["id"]])
    jes_only = [r["id"] for r in sl["jes"] if r["id"] not in {q["id"] for q in sl["qehvi"]}]
    assert np.allclose(custom.exploration_points[0], X[jes_only[0]])


def test_invalid_point_ids_then_option_index(base):
    state = _state(base)
    client = FakeClient([
        _resp(calls=[("c1", "commit", {"option_index": None, "point_ids": [999999],
                                       "reason_code": "default", "rationale": ""})]),
        _resp(calls=[("c2", "commit", {"option_index": 2, "point_ids": None,
                                       "reason_code": "stagnation", "rationale": "use 2"})]),
    ])
    index, reasoning, _ = AgentDecisionMaker(client).make_decision(state)

    assert index == 2 and reasoning == "use 2"
    assert len(state.allocation_options.options) == 3
    assert "error" in _tool_result(client.requests[1]["messages"], "c1")


def test_no_commit_falls_back_and_forces_last_trip(base, tmp_path):
    state = _state(base)
    client = FakeClient([_resp(calls=[(f"s{i}", "get_campaign_state", {})]) for i in range(6)])
    dm = AgentDecisionMaker(client, log_dir=tmp_path, max_round_trips=6)
    index, reasoning, _ = dm.make_decision(state)

    assert index == 0 and reasoning.startswith("fallback")
    assert len(client.requests) == 6
    assert client.requests[0]["tool_choice"] == "auto"
    assert client.requests[-1]["tool_choice"] == FORCED
    with (tmp_path / "agent_trace.csv").open() as f:
        row = next(csv.DictReader(f))
    assert row["fallback"] == "True"


def test_no_temperature_and_log_files(base, tmp_path):
    state = _state(base)
    client = FakeClient([
        _resp(calls=[("c1", "write_notes", {"text": "try pairs"})]),
        _resp(calls=[("c2", "shortlist", {})]),
        _commit_pair_from_shortlist("c2"),
    ])
    dm = AgentDecisionMaker(client, log_dir=tmp_path)
    dm.notes = "earlier notes"
    dm.make_decision(state)

    assert all("temperature" not in r for r in client.requests)
    assert client.requests[0]["messages"][1]["content"] == "Your notes from earlier iterations:\nearlier notes"

    calls = [json.loads(line) for line in (tmp_path / "agent_calls.jsonl").read_text().splitlines()]
    assert len(calls) == 3
    assert calls[0]["usage"] == {"prompt_tokens": 100, "completion_tokens": 20, "reasoning_tokens": 5}

    with (tmp_path / "agent_trace.csv").open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == TRACE_COLUMNS
        row = next(reader)
    assert row["tools"] == "write_notes>shortlist>commit"
    assert row["n_exploit"] == "1" and row["n_explore"] == "1"
    assert row["reason_code"] in REASON_CODES
    assert row["rule_based_choice"] == "0"
    assert row["fallback"] == "False"
