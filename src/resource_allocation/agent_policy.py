# resource_allocation/agent_policy.py
"""Chat-model decision maker: the model calls tools to inspect the campaign and commits one batch per iteration."""

import csv
import inspect
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from resource_allocation.acq_ucb import AllocationOption
from resource_allocation.decision_maker import DecisionMaker
from resource_allocation.decision_state import DecisionState

PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"
REASON_CODES = ["stagnation", "event_response", "endgame", "front_gap", "high_uncertainty", "default"]
TRACE_COLUMNS = [
    "iteration", "tools", "left_menu", "n_exploit", "n_explore", "reason_code", "rationale",
    "prompt_tokens", "completion_tokens", "fallback", "rule_based_choice",
]
FORCED_COMMIT = {"type": "function", "function": {"name": "commit"}}


def _fn(name: str, description: str, properties: dict, required=()) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": list(required)},
    }}


TOOLS = [
    _fn("get_campaign_state", "Budget, time, evaluations left, announced cuts, Pareto front size and hypervolume, and the 10 latest outcomes.", {}),
    _fn("preview_options", "The prepared options: qEHVI and JES counts, acquisition values, and each point's GP mean, GP std and distance to evaluated points.", {}),
    _fn("shortlist", "Top pool points by qEHVI score and by JES score, with ids for commit.", {}),
    _fn("write_notes", "Save notes on your procedure for later iterations (first 500 characters kept).", {
        "text": {"type": "string"},
    }, required=["text"]),
    _fn("commit", "Commit this iteration's batch. Give exactly one of option_index or point_ids.", {
        "option_index": {"type": ["integer", "null"], "description": "Index of a prepared option, or null."},
        "point_ids": {"type": ["array", "null"], "items": {"type": "integer"}, "description": "Shortlist ids, exactly q of them, or null."},
        "reason_code": {"type": "string", "enum": REASON_CODES},
        "rationale": {"type": "string"},
    }, required=["option_index", "point_ids", "reason_code", "rationale"]),
]


def _usage(resp) -> Dict[str, int]:
    u = getattr(resp, "usage", None)
    if u is None:
        return {"prompt_tokens": 0, "completion_tokens": 0}
    usage = {"prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
             "completion_tokens": getattr(u, "completion_tokens", 0) or 0}
    details = getattr(u, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", None) if details is not None else None
    if reasoning is not None:
        usage["reasoning_tokens"] = reasoning
    return usage


class AgentDecisionMaker(DecisionMaker):
    """
    One chat-completion loop per iteration, at most max_round_trips requests. Tools expose the campaign
    context from state.context and commit either an existing option or a new batch of pool points.
    """

    def __init__(
        self,
        client,
        log_dir: Optional[str] = None,
        problem_description: str = "",
        objective_names: Optional[list] = None,
        max_round_trips: int = 6,
        shortlist_k: int = 5,
    ):
        self.client = client
        self.log_dir = Path(log_dir) if log_dir else None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        self.max_round_trips = max_round_trips
        self.shortlist_k = shortlist_k
        system = (PROMPT_DIR / "agent_system.md").read_text()
        if problem_description:
            system += f"\n\nProblem: {problem_description}"
        if objective_names:
            system += f"\nObjectives: {', '.join(objective_names)}"
        self.system = system
        self.notes: Optional[str] = None
        self._state: Optional[DecisionState] = None
        self._q = 0
        self._shortlist_cache: Optional[dict] = None
        self._qehvi_ids: set = set()
        self._jes_ids: set = set()
        self._committed: Optional[dict] = None

    # ------------------------------------------------------------------
    # Decision loop
    # ------------------------------------------------------------------

    def make_decision(self, state: DecisionState) -> Tuple[int, str, Optional[Dict]]:
        from resource_allocation.fixed_policy import RuleBasedPolicy

        # Computed before any commit appends an option, so it refers to the original menu.
        rule_based_choice = RuleBasedPolicy().make_decision(state)[0]
        self._state = state
        self._q = state.allocation_options.options[0].total_batch_size
        self._shortlist_cache = None
        self._committed = None

        messages = [{"role": "system", "content": self.system}]
        if self.notes:
            messages.append({"role": "user", "content": "Your notes from earlier iterations:\n" + self.notes})
        messages.append({"role": "user", "content": f"Iteration {state.iteration}. Choose this iteration's {self._q} points. Finish by calling commit."})

        tools_used, prompt_tokens, completion_tokens = [], 0, 0
        for trip in range(1, self.max_round_trips + 1):
            tool_choice = FORCED_COMMIT if trip == self.max_round_trips else "auto"
            t0 = time.time()
            resp = self.client.create(messages=messages, tools=TOOLS, tool_choice=tool_choice)
            latency = time.time() - t0
            msg = resp.choices[0].message
            calls = getattr(msg, "tool_calls", None) or []
            usage = _usage(resp)
            prompt_tokens += usage["prompt_tokens"]
            completion_tokens += usage["completion_tokens"]
            self._log_call(state.iteration, trip, msg, calls, usage, latency)

            # The TAMU API rejects content=None on tool-call-only assistant turns.
            assistant = {"role": "assistant", "content": msg.content or ""}
            if calls:
                assistant["tool_calls"] = [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.function.name, "arguments": c.function.arguments}}
                    for c in calls
                ]
            messages.append(assistant)
            for c in calls:
                tools_used.append(c.function.name)
                result = self._dispatch(c.function.name, c.function.arguments)
                messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(result, default=float)})
            if self._committed is not None:
                break

        opts = state.allocation_options.options
        if self._committed is not None:
            c = self._committed
            index, reasoning, fallback = c["index"], c["rationale"] or "fallback: committed without rationale", False
            n_exploit, n_explore = c["n_exploit"], c["n_explore"]
            left_menu = ";".join(str(i) for i in c["point_ids"])
            reason_code = c["reason_code"]
        else:
            index, fallback = 0, True
            reasoning = f"fallback: no valid commit in {self.max_round_trips} round trips, selecting option 0"
            n_exploit, n_explore = opts[0].num_exploitation, opts[0].num_exploration
            left_menu, reason_code = "", ""

        if self.log_dir:
            self._log_trace({
                "iteration": state.iteration, "tools": ">".join(tools_used), "left_menu": left_menu,
                "n_exploit": n_exploit, "n_explore": n_explore, "reason_code": reason_code,
                "rationale": reasoning, "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens, "fallback": fallback,
                "rule_based_choice": rule_based_choice,
            })
        return index, reasoning, None

    def _dispatch(self, name: str, raw_args: str) -> dict:
        handlers = {
            "get_campaign_state": self._get_campaign_state,
            "preview_options": self._preview_options,
            "shortlist": self._shortlist_tool,
            "write_notes": self._write_notes,
            "commit": self._commit,
        }
        if name not in handlers:
            return {"error": f"unknown tool {name}"}
        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError as e:
            return {"error": f"arguments are not valid JSON: {e}"}
        try:
            inspect.signature(handlers[name]).bind(**args)
        except TypeError as e:
            return {"error": f"bad arguments for {name}: {e}"}
        return handlers[name](**args)

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def _get_campaign_state(self) -> dict:
        s = self._state
        b = min(s.budget_remaining, s.announced_budget_remaining) if s.announced_budget_remaining is not None else s.budget_remaining
        t = min(s.time_remaining, s.announced_time_remaining) if s.announced_time_remaining is not None else s.time_remaining
        evals_left = min(int(b // s.cost_per_point), int(t // s.time_per_point) * self._q)
        p = s.pareto_status
        return {
            "iteration": s.iteration,
            "evaluations_left": evals_left,
            "budget_remaining": s.budget_remaining,
            "time_remaining": s.time_remaining,
            "announced_budget_remaining": s.announced_budget_remaining,
            "announced_time_remaining": s.announced_time_remaining,
            "recent_events": s.recent_events,
            "upcoming_events": s.upcoming_events,
            "hypervolume": p.hypervolume if p else None,
            "pareto_size": p.num_points if p else None,
            "recent_outcomes": [
                {"iteration": o.iteration, "n_qehvi": o.n_exploit, "n_jes": o.n_explore,
                 "hv_gain": o.actual_improvement, "pareto_points_added": o.pareto_points_added}
                for o in s.strategy_outcomes[-10:]
            ],
        }

    def _preview_options(self) -> dict:
        out = []
        for i, opt in enumerate(self._state.allocation_options.options):
            out.append({
                "index": i,
                "n_qehvi": opt.num_exploitation,
                "n_jes": opt.num_exploration,
                "qehvi_value": opt.hypervolume_improvement,
                "mutual_information_per_objective": opt.information_gain_per_objective,
                "points": self._point_rows(opt.all_points),
            })
        return {"options": out}

    def _shortlist_tool(self) -> dict:
        if self._shortlist_cache is None:
            ctx = self._state.context
            ehvi, jes = ctx["acq_manager"].score_pool(
                ctx["model"], ctx["X_pool"], ctx["pareto_Y_norm"], ctx["ref_point_norm"], ctx["mc_samples"],
            )
            X = ctx["X_pool"].cpu().numpy()
            q_ids = np.argsort(-ehvi)[: self.shortlist_k]
            j_ids = np.argsort(-jes)[: self.shortlist_k]
            self._qehvi_ids = {int(i) for i in q_ids}
            self._jes_ids = {int(i) for i in j_ids}
            self._shortlist_cache = {
                "qehvi": self._point_rows(X[q_ids], ids=q_ids, scores=ehvi[q_ids]),
                "jes": self._point_rows(X[j_ids], ids=j_ids, scores=jes[j_ids]),
            }
        return self._shortlist_cache

    def _write_notes(self, text: str) -> dict:
        self.notes = str(text)[:500]
        return {"ok": True}

    def _commit(self, option_index=None, point_ids=None, reason_code=None, rationale: str = "") -> dict:
        if self._committed is not None:
            return {"error": "already committed this iteration"}
        if reason_code not in REASON_CODES:
            return {"error": f"reason_code must be one of {REASON_CODES}"}
        if (option_index is None) == (point_ids is None):
            return {"error": "give exactly one of option_index or point_ids"}

        opts = self._state.allocation_options.options
        if option_index is not None:
            if isinstance(option_index, bool) or not isinstance(option_index, int) or not 0 <= option_index < len(opts):
                return {"error": f"option_index must be an integer from 0 to {len(opts) - 1}"}
            opt = opts[option_index]
            self._committed = {"index": option_index, "rationale": rationale, "reason_code": reason_code,
                               "point_ids": [], "n_exploit": opt.num_exploitation, "n_explore": opt.num_exploration}
            return {"ok": True, "option_index": option_index}

        if not isinstance(point_ids, list) or any(isinstance(i, bool) or not isinstance(i, int) for i in point_ids):
            return {"error": "point_ids must be a list of integers"}
        self._shortlist_tool()
        if len(point_ids) != self._q:
            return {"error": f"point_ids needs exactly {self._q} entries, got {len(point_ids)}"}
        if len(set(point_ids)) != len(point_ids):
            return {"error": "point_ids must be distinct"}
        shortlisted = self._qehvi_ids | self._jes_ids
        unknown = [i for i in point_ids if i not in shortlisted]
        if unknown:
            return {"error": f"ids not in the shortlists: {unknown}; use ids from shortlist"}

        exploit_ids = [i for i in point_ids if i in self._qehvi_ids]
        explore_ids = [i for i in point_ids if i not in self._qehvi_ids]
        X = self._state.context["X_pool"].cpu().numpy()
        option = AllocationOption(
            num_exploitation=len(exploit_ids),
            num_exploration=len(explore_ids),
            exploitation_points=X[np.array(exploit_ids, dtype=int)],
            exploration_points=X[np.array(explore_ids, dtype=int)],
            hypervolume_improvement=0.0,
            information_gain=0.0,
            total_batch_size=self._q,
            is_custom=True,
        )
        ctx = self._state.context
        acq, points = ctx["acq_manager"], option.all_points
        option.hypervolume_improvement = acq._evaluate_hypervolume_improvement(
            model=ctx["model"], points=points, pareto_front=ctx["pareto_Y_norm"],
            reference_point=ctx["ref_point_norm"], mc_samples=ctx["mc_samples"],
        )
        option.information_gain, option.information_gain_per_objective = acq._evaluate_mutual_information(
            model=ctx["model"], points=points,
        )
        opts.append(option)
        index = len(opts) - 1
        self._committed = {"index": index, "rationale": rationale, "reason_code": reason_code,
                           "point_ids": point_ids, "n_exploit": len(exploit_ids), "n_explore": len(explore_ids)}
        return {"ok": True, "option_index": index}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _point_rows(self, pts: np.ndarray, ids=None, scores=None) -> list:
        ctx = self._state.context
        mu, sd = ctx["gp_manager"].predict(ctx["model"], torch.tensor(pts))
        X_hist = np.asarray(ctx["X_history"])
        dist = np.linalg.norm(pts[:, None, :] - X_hist[None, :, :], axis=-1).min(axis=1)
        rows = []
        for j in range(len(pts)):
            row = {
                "composition": [round(float(v), 3) for v in pts[j]],
                "gp_mean": [round(float(v), 4) for v in mu[j]],
                "gp_std": [round(float(v), 4) for v in sd[j]],
                "dist": round(float(dist[j]), 4),
            }
            if ids is not None:
                row = {"id": int(ids[j]), "score": float(scores[j]), **row}
            rows.append(row)
        return rows

    def _log_call(self, iteration, trip, msg, calls, usage, latency) -> None:
        if not self.log_dir:
            return
        record = {
            "iteration": iteration, "trip": trip, "model": self.client.model, "provider": self.client.provider,
            "latency_s": round(latency, 3),
            "content": msg.content,
            "tool_calls": [{"name": c.function.name, "arguments": c.function.arguments} for c in calls],
            "usage": usage,
        }
        with (self.log_dir / "agent_calls.jsonl").open("a") as f:
            f.write(json.dumps(record, default=float) + "\n")

    def _log_trace(self, row: Dict[str, Any]) -> None:
        path = self.log_dir / "agent_trace.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=TRACE_COLUMNS)
            if new:
                w.writeheader()
            w.writerow(row)
