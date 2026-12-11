# resource_allocation/agent_policy.py
"""Agentic-RA: a chat model that gets the whole campaign state, a workbench (pool/history CSVs,
a python sandbox, a batch scorer) and commits one batch per iteration."""

import csv
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from botorch.utils.multi_objective.hypervolume import Hypervolume

from resource_allocation import menu_metrics
from resource_allocation.acq_ucb import EXPLORE_ARMS, AllocationOption
from resource_allocation.decision_maker import DecisionMaker
from resource_allocation.decision_state import DecisionState
from resource_allocation.pareto import pareto_mask
from resource_allocation.stock import grams

PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"
REASON_CODES = ["stagnation", "event_response", "endgame", "front_gap", "high_uncertainty", "default"]
TRACE_COLUMNS = [
    "iteration", "tools", "left_menu", "n_exploit", "n_explore", "reason_code", "rationale",
    "prompt_tokens", "completion_tokens", "fallback", "rule_based_choice",
]
MAX_SCORE_CALLS = 3
MAX_PYTHON_CALLS = 2
PYTHON_TIMEOUT_S = 10
PYTHON_MEM_BYTES = 2 * 1024 ** 3


def _fn(name, description, properties, required=()):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(required)}}}


TOOLS = [
    _fn("score_batch", f"EHVI, pool variance reduction and MI of any batch of exactly q pool ids, as the engine scores the prepared options. At most {MAX_SCORE_CALLS} calls per iteration.",
        {"point_ids": {"type": "array", "items": {"type": "integer"}}}, ["point_ids"]),
    _fn("run_python", f"Run a python snippet in the working directory (pool.csv, history.csv, options.json there; numpy, pandas, scipy, sklearn available; CPU only, {PYTHON_TIMEOUT_S}s limit, stdout returned). At most {MAX_PYTHON_CALLS} calls per iteration.",
        {"code": {"type": "string"}}, ["code"]),
    _fn("commit", "Commit this iteration's batch. Give exactly one of option_index or point_ids (any pool ids, exactly q).", {
        "option_index": {"type": ["integer", "null"]},
        "point_ids": {"type": ["array", "null"], "items": {"type": "integer"}},
        "reason_code": {"type": "string", "enum": REASON_CODES},
        "rationale": {"type": "string", "description": "What you reasoned from, what you traded, why this batch."},
        "note": {"type": "string", "description": "Note to your next iteration: your procedure, what to watch (500 characters kept)."},
    }, ["option_index", "point_ids", "reason_code", "rationale", "note"]),
]
SET_PLAN_TOOL = _fn("set_plan", "Set or revise your plan for the rest of the campaign: whole exploratory batches first, then one exploratory point per batch through an iteration you choose, then exploitation only. Required once on the first iteration; afterwards only with a reason the campaign gave you.", {
    "explore_batches": {"type": "integer", "description": "Whole exploratory batches (0 qEHVI + q exploration) to take first, starting now."},
    "mixed_through": {"type": "integer", "description": "Last iteration on which batches still carry one exploratory point; after it, exploitation only."},
    "text": {"type": "string", "description": "The plan in words and what would make you revise it (500 characters kept)."},
    "reason": {"type": "string", "description": "Why you are setting or revising it now."},
}, ["explore_batches", "mixed_through", "text", "reason"])
FORCED_COMMIT = {"type": "function", "function": {"name": "commit"}}
# Some models (Claude Sonnet 5.5, Opus 5.5) reject a forced tool choice with a 400. With LLM_FORCE_TOOL=0 the
# last round trip asks for commit in words instead; a model that still does not commit gets the option-0 fallback.
FORCE_TOOL = os.getenv("LLM_FORCE_TOOL", "1") == "1"
LAST_TRIP_ASK = "This is your last turn for this decision. Call commit now."


def split_tools(arm: str) -> list:
    """Tools for mode="split": the commit names a number of exploration points, not a row, and carries a prediction
    that code stores in place of the free-text note."""
    return [
        _fn("score_batch", f"Predicted HV gain (EHVI), predicted change in pool NLPD and pool variance reduction of any batch of exactly q pool ids, as the splits are scored. At most {MAX_SCORE_CALLS} calls per iteration.",
            {"point_ids": {"type": "array", "items": {"type": "integer"}}}, ["point_ids"]),
        TOOLS[1],
        _fn("commit", "Commit this iteration's batch. Give exactly one of n_explore or point_ids (any pool ids, exactly q).", {
            "n_explore": {"type": ["integer", "null"], "description": f"k: how many of the q points come from {arm}; the rest come from qEHVI."},
            "point_ids": {"type": ["array", "null"], "items": {"type": "integer"}},
            "rationale": {"type": "string", "description": "Which score this batch serves and why, from the numbers shown."},
            "prediction": {"type": "object", "description": "HV after this batch, and mean pool GP std per objective after the refit.",
                           "properties": {"hv_after": {"type": "number"},
                                          "mean_pool_std": {"type": "array", "items": {"type": "number"}}},
                           "required": ["hv_after", "mean_pool_std"]},
        }, ["n_explore", "point_ids", "rationale", "prediction"]),
    ]


def _usage(resp) -> Dict[str, int]:
    u = getattr(resp, "usage", None)
    if u is None:
        return {"prompt_tokens": 0, "completion_tokens": 0}
    return {"prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(u, "completion_tokens", 0) or 0}


def _f(x, nd=3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _pct(x, base) -> Optional[float]:
    return None if x is None or not base or base <= 0 else round(100.0 * x / base, 2)


def _limit_child():
    resource.setrlimit(resource.RLIMIT_AS, (PYTHON_MEM_BYTES, PYTHON_MEM_BYTES))
    resource.setrlimit(resource.RLIMIT_CPU, (PYTHON_TIMEOUT_S, PYTHON_TIMEOUT_S))


class AgentDecisionMaker(DecisionMaker):

    def __init__(self, client, log_dir: Optional[str] = None, problem_description: str = "",
                 objective_names: Optional[list] = None, max_round_trips: int = 6, shortlist_k: int = 8,
                 prompt_file: str = "agent_system.md", plan_mode: bool = False, mode: str = "menu",
                 explore_acq: str = "varred", seed: int = 0):
        """mode="menu": numbered option rows in fixed order, commit option_index, free-text note (every run before
        2026-12-09). mode="split": rows named by k (exploration points) in random order with predicted HV gain and pool
        NLPD change, no shortlists in the prompt, commit n_explore, a stored prediction instead of the note. The
        exploration arm's name and description come from acq_ucb.EXPLORE_ARMS and fill {arm} and {arm_text} in the
        split prompt file."""
        if mode not in ("menu", "split"):
            raise ValueError(f"mode must be menu or split, got {mode!r}")
        self.mode = mode
        self.explore_acq = explore_acq
        self.arm = EXPLORE_ARMS[explore_acq][0] if mode == "split" else "IVR"
        self._rng = np.random.default_rng(seed)
        self._shown_order: list = []
        self._prediction: Optional[dict] = None
        self._option_nlpd: dict = {}
        self._last_nlpd: Optional[float] = None
        self._loo: Optional[np.ndarray] = None
        self.client = client
        self.log_dir = Path(log_dir) if log_dir else None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        self.max_round_trips = max_round_trips
        self.shortlist_k = shortlist_k
        self.objective_names = list(objective_names or [])
        system = (Path(prompt_file) if os.path.isabs(prompt_file) else PROMPT_DIR / prompt_file).read_text()
        if mode == "split":
            name, text = EXPLORE_ARMS[explore_acq]
            system = system.format(arm=name, arm_text=text)
        self.plan_mode = plan_mode
        self.plan: Optional[dict] = None
        self.plan_revisions = 0
        self._explore_taken = 0      # exploratory points taken since the plan was set
        self._full_explore_taken = 0  # whole exploratory batches since the plan was set
        if problem_description:
            system += f"\n\nProblem: {problem_description}"
        if self.objective_names:
            system += f"\nObjectives: {', '.join(self.objective_names)}"
        self.system = system
        self.note: Optional[str] = None
        self.workdir = Path(tempfile.mkdtemp(prefix="agentic_ra_"))
        self._state: Optional[DecisionState] = None
        self._q = 0
        self._pool_scores: Optional[dict] = None
        self._qehvi_top: set = set()
        self._committed: Optional[dict] = None
        self._calls = {"score_batch": 0, "run_python": 0}
        self._decisions: Dict[int, dict] = {}
        self._outcomes: Dict[int, Any] = {}  # the state only carries the last 8; keep them all
        self._prev_mean_std: Optional[np.ndarray] = None
        self._option_vr: dict = {}
        self._last_vr: Optional[float] = None
        self._prev_cov: Optional[tuple] = None

    # ------------------------------------------------------------------
    # Decision loop
    # ------------------------------------------------------------------

    def make_decision(self, state: DecisionState) -> Tuple[int, str, Optional[Dict]]:
        from resource_allocation.fixed_policy import RuleBasedPolicy

        rule_based_choice = RuleBasedPolicy().make_decision(state)[0]
        self._state = state
        if self.mode == "split" and state.context["acq_manager"].explore_acq != self.explore_acq:
            raise ValueError(f"agent was built for explore_acq={self.explore_acq!r} but the campaign runs "
                             f"{state.context['acq_manager'].explore_acq!r}; the prompt would name the wrong arm")
        self._q = state.allocation_options.options[0].total_batch_size
        self._committed = None
        self._pool_scores = None
        self._calls = {"score_batch": 0, "run_python": 0}

        prompt = self._build_prompt()
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": prompt}]
        tools_used, prompt_tokens, completion_tokens = [], 0, 0
        for trip in range(1, self.max_round_trips + 1):
            last = trip == self.max_round_trips
            tool_choice = FORCED_COMMIT if last and FORCE_TOOL else "auto"
            if last and not FORCE_TOOL:
                messages.append({"role": "user", "content": LAST_TRIP_ASK})
            t0 = time.time()
            tools = split_tools(self.arm) if self.mode == "split" else TOOLS + [SET_PLAN_TOOL] if self.plan_mode else TOOLS
            resp = self.client.create(messages=messages, tools=tools, tool_choice=tool_choice)
            msg = resp.choices[0].message
            calls = getattr(msg, "tool_calls", None) or []
            usage = _usage(resp)
            prompt_tokens += usage["prompt_tokens"]
            completion_tokens += usage["completion_tokens"]
            self._log_call(state.iteration, trip, prompt if trip == 1 else None, msg, calls, usage, time.time() - t0)
            assistant = {"role": "assistant", "content": msg.content or ""}
            if calls:
                assistant["tool_calls"] = [{"id": c.id, "type": "function",
                                            "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                           for c in calls]
            messages.append(assistant)
            if not calls:
                messages.append({"role": "user", "content": "Use the tools or call commit."})
                continue
            for c in calls:
                tools_used.append(c.function.name)
                result = self._dispatch(c.function.name, c.function.arguments)
                self._log_tool(state.iteration, trip, c.function.name, c.function.arguments, result)
                messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(result, default=float)})
            if self._committed is not None:
                break

        opts = state.allocation_options.options
        if self._committed is not None:
            c = self._committed
            index, reasoning, fallback = c["index"], c["rationale"], False
            n_exploit, n_explore = c["n_exploit"], c["n_explore"]
            left_menu = ";".join(str(i) for i in c["point_ids"])
            reason_code = c["reason_code"]
            self.note = c["note"]
            if self.mode == "split":
                self._prediction = {"iteration": state.iteration, "n_explore": n_explore, **c["prediction"]}
            if self.plan_mode and self.plan is not None:
                self._explore_taken += n_explore
                self._full_explore_taken += int(n_explore == self._q)
        else:
            index, fallback = 0, True
            reasoning = f"fallback: no valid commit in {self.max_round_trips} round trips, selecting option 0"
            n_exploit, n_explore = opts[0].num_exploitation, opts[0].num_exploration
            left_menu, reason_code = "", ""

        opt = opts[index]
        self._decisions[state.iteration] = {"qehvi": opt.hypervolume_improvement, "mi": opt.information_gain, "vr": self._option_vr.get(index)}
        if self.log_dir:
            self._log_trace({
                "iteration": state.iteration, "tools": ">".join(tools_used), "left_menu": left_menu,
                "n_exploit": n_exploit, "n_explore": n_explore, "reason_code": reason_code,
                "rationale": reasoning, "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens, "fallback": fallback,
                "rule_based_choice": rule_based_choice,
                **({"shown_order": ";".join(map(str, self._shown_order))} if self.mode == "split" else {}),
            })
        return index, reasoning, None

    def _dispatch(self, name: str, raw_args: str) -> dict:
        handlers = {"score_batch": self._score_batch, "run_python": self._run_python,
                    "commit": self._commit_split if self.mode == "split" else self._commit, "set_plan": self._set_plan}
        if name not in handlers:
            return {"error": f"unknown tool {name}"}
        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError as e:
            return {"error": f"arguments are not valid JSON: {e}"}
        if not isinstance(args, dict):
            return {"error": "arguments must be an object"}
        try:
            return handlers[name](**args)
        except TypeError as e:
            return {"error": f"bad arguments for {name}: {e}"}

    # ------------------------------------------------------------------
    # Prompt and workbench files
    # ------------------------------------------------------------------

    def _build_prompt(self) -> str:
        s = self._state
        ctx = s.context
        opts = s.allocation_options.options
        b = min(s.budget_remaining, s.announced_budget_remaining) if s.announced_budget_remaining is not None else s.budget_remaining
        t = min(s.time_remaining, s.announced_time_remaining) if s.announced_time_remaining is not None else s.time_remaining
        evals_left = min(int(b // s.cost_per_point), int(t // s.time_per_point) * self._q)
        p = s.pareto_status

        X_pool = ctx["X_pool"]
        mu_pool, sd_pool = ctx["gp_manager"].predict(ctx["model"], X_pool)
        mean_std = sd_pool.mean(axis=0)
        trend = "" if self._prev_mean_std is None else " (last iteration: " + ", ".join(_f(v, 4) for v in self._prev_mean_std) + ")"
        self._prev_mean_std = mean_std
        self._write_workbench(mu_pool, sd_pool)

        lines = [f"ITERATION {s.iteration}. Batch size q = {self._q}.", "",
                 "CAMPAIGN STATE",
                 f"Evaluations left: {evals_left}  (budget {_f(s.budget_remaining, 1)}, time {_f(s.time_remaining, 1)}, "
                 f"cost per point {_f(s.cost_per_point, 2)}, time per iteration {_f(s.time_per_point, 2)})"]
        if s.announced_budget_remaining is not None or s.announced_time_remaining is not None:
            lines.append(f"Announced cut, applies after this batch: budget {_f(s.announced_budget_remaining, 1)}, "
                         f"time {_f(s.announced_time_remaining, 1)} (evaluations left above already uses it)")
        if s.upcoming_events:
            lines.append("Upcoming events: " + "; ".join(map(str, s.upcoming_events)))
        if s.recent_events:
            lines.append("Recent events: " + "; ".join(map(str, s.recent_events)))
        rem = ctx.get("stock_remaining")
        if rem is not None:
            init, last = ctx["stock_initial"], ctx.get("stock_used_last") or {}
            lines.append(f"Element stocks in grams (each evaluated composition is a 10 g sample; compositions using more than "
                         f"remaining/{self._q} g of any stocked element are not in the pool):")
            for e, r in rem.items():
                lines.append(f"    {e}: stock at start {init[e]:.2f}, remaining {r:.2f}, used last iteration {_f(last.get(e), 2)}")
        if p is not None:
            lines.append(f"Pareto front: {p.num_points} points, HV {_f(p.hypervolume, 4)}, "
                         f"change last iteration {_f(p.hypervolume_change, 4)} ({_f(p.hypervolume_change_pct, 1)}%)")
        lines.append(f"Points evaluated: {s.total_points_evaluated}; candidate pool: {len(X_pool)}")
        lines.append("Mean GP std over the pool, per objective (objectives are standardized, prior std 1.0): "
                     + ", ".join(_f(v, 4) for v in mean_std) + trend)
        X_np, X_hist = X_pool.cpu().numpy(), np.asarray(ctx["X_history"])
        dist = np.linalg.norm(X_np[:, None, :] - X_hist[None, :, :], axis=-1).min(axis=1)
        cov_now = (float(np.median(dist)), float(np.percentile(dist, 90)))
        cov_trend = "" if self._prev_cov is None else f" (last iteration: {self._prev_cov[0]:.3f} / {self._prev_cov[1]:.3f})"
        self._prev_cov = cov_now
        lines.append(f"Pool coverage, distance from pool points to the nearest evaluated point: median {cov_now[0]:.3f}, 90th percentile {cov_now[1]:.3f}{cov_trend}")

        split = self.mode == "split"
        if split:
            lines.append("Leave-one-out 90% interval coverage at evaluated points, per objective: "
                         + ", ".join(_f(float((np.abs(self._loo[:, j]) <= 1.645).mean()), 2) for j in range(self._loo.shape[1]))
                         + " (score (2) uses 90% coverage over the whole pool at the end; this is the only coverage measured before then)")
            lines += ["", "HISTORY (oldest first; HV gain = HV after minus HV before; "
                      "surprise = how far the batch's measured values fell from the GP's prediction, in NLPD: near 0 or below means the GP already knew, above ~1 means it was wrong there)",
                      f"iter | qEHVI pts | {self.arm} pts | HV before -> after | HV gain | Pareto pts added | EHVI of batch | var. reduction | surprise"]
        else:
            lines += ["", "HISTORY (oldest first; HV gain = HV after minus HV before; MI = mutual information of the chosen batch; "
                      "surprise = how far the batch's measured values fell from the GP's prediction, in NLPD: near 0 or below means the GP already knew, above ~1 means it was wrong there)",
                      "iter | qEHVI pts | IVR pts | HV before -> after | HV gain | Pareto pts added | EHVI of batch | var. reduction | MI | cum. MI | surprise"]
        for o in s.strategy_outcomes:
            self._outcomes[o.iteration] = o
        cum_mi = 0.0
        if not self._outcomes:
            lines.append("(no completed iterations yet)")
        for _, o in sorted(self._outcomes.items()):
            d = self._decisions.get(o.iteration, {})
            mi = d.get("mi")
            cum_mi += mi or 0.0
            mid = "" if split else f"{_f(mi, 3)} | {_f(cum_mi, 2)} | "
            lines.append(f"{o.iteration} | {o.n_exploit} | {o.n_explore} | {_f(o.hv_before, 4)} -> {_f(o.hv_after, 4)} | "
                         f"{_f(o.actual_improvement, 4)} | {o.pareto_points_added} | {_f(d.get('qehvi'), 4)} | {_f(d.get('vr'), 4)} | {mid}{_f(o.surprise, 2)}")

        if self._outcomes:
            lines += ["", "REALIZED SO FAR, BY ARM AND BY BATCH TYPE"]
            src = np.asarray(ctx.get("sources") or [], dtype=object)
            pm = ctx.get("pareto_mask")
            if len(src) == len(X_hist) and pm is not None:
                for arm, label in (("qEHVI", "qEHVI points"), ("explore", f"{self.arm} points"), ("agent", "points you composed")):
                    m = src == arm
                    if m.any():
                        lines.append(f"{label}: {int(m.sum())} evaluated, {int(pm[m].sum())} now on the Pareto front")
            groups = {"all-qEHVI batches": [o for o in self._outcomes.values() if o.n_explore == 0],
                      "mixed batches": [o for o in self._outcomes.values() if 0 < o.n_explore < self._q],
                      f"all-{self.arm} batches": [o for o in self._outcomes.values() if o.n_explore == self._q]}
            for label, os_ in groups.items():
                if os_:
                    sur = [o.surprise for o in os_ if o.surprise is not None]
                    lines.append(f"{label}: {len(os_)}, mean HV gain {_f(np.mean([o.actual_improvement for o in os_]), 4)}, "
                                 f"Pareto pts added in total {sum(o.pareto_points_added for o in os_)}, "
                                 f"mean surprise {_f(np.mean(sur), 2) if sur else 'n/a'}")

        if split:
            return "\n".join(lines + self._split_lines(X_pool, mean_std))
        lines += ["", "PREPARED OPTIONS (commit with option_index)"]
        for i, opt in enumerate(opts):
            mi_obj = ", ".join(_f(v, 3) for v in (opt.information_gain_per_objective or []))
            lines.append(f"Option {i}: {opt.num_exploitation} qEHVI + {opt.num_exploration} IVR | "
                         f"EHVI {_f(opt.hypervolume_improvement, 4)} ({_f(_pct(opt.hypervolume_improvement, self._hv_norm), 2)}% of current HV) | "
                         f"var. reduction {_f(self._option_vr.get(i), 4)} ({_f(_pct(self._option_vr.get(i), self._pool_var), 2)}% of pool variance) | "
                         f"MI {_f(opt.information_gain, 3)} [{mi_obj}]")
            for row in self._point_rows(opt.all_points):
                lines.append("    " + self._fmt_row(row))
            if rem is not None:
                labels = ctx["stock_labels"]
                g = grams(opt.all_points, labels).sum(axis=0)
                lines.append("    grams this batch uses (remaining after it): "
                             + ", ".join(f"{e} {g[labels.index(e)]:.2f} ({r - g[labels.index(e)]:.2f})" for e, r in rem.items()))

        ps = self._pool_scores
        lines += ["", f"CANDIDATE SHORTLISTS (pool ids; the full pool is in pool.csv)"]
        for title, ids in (("top by qEHVI", ps["top_qehvi"]), ("top by variance reduction (IVR)", ps["top_jes"]), ("top by GP std", ps["top_std"])):
            lines.append(title + ":")
            for i in ids:
                lines.append(f"    id {i}: qEHVI {_f(ps['ehvi'][i], 4)} var.red {_f(ps['jes'][i], 4)} | "
                             + self._fmt_row(ps["rows"][i]))

        lines += ["", f"WORKING DIRECTORY FILES: pool.csv ({len(X_pool)} rows: id, composition, GP mean and std per objective, "
                  "distance to nearest evaluated point, qEHVI score, variance-reduction score), history.csv (every evaluated point: "
                  "composition, raw objective values, is_pareto, and loo_z per objective: the current GP's leave-one-out "
                  "standardized residual at that point, so |loo_z| above ~2 marks where the GP is wrong, not merely uncertain), "
                  "options.json (the prepared options).",
                  "", *self._plan_lines(),
                  "YOUR NOTE FROM LAST ITERATION", self.note or "(none)", "",
                  "Decide this batch and call commit."]
        return "\n".join(lines)

    def _grams_line(self, pts) -> str:
        ctx = self._state.context
        rem, labels = ctx["stock_remaining"], ctx["stock_labels"]
        g = grams(pts, labels).sum(axis=0)
        return ("    grams this batch uses (remaining after it): "
                + ", ".join(f"{e} {g[labels.index(e)]:.2f} ({r - g[labels.index(e)]:.2f})" for e, r in rem.items()))

    def _split_lines(self, X_pool, mean_std) -> list:
        """mode="split" tail of the prompt: last stored prediction against what was measured, then the batch splits
        by k in an order drawn per call."""
        s = self._state
        lines = ["", "YOUR LAST PREDICTION (stored by code)"]
        pr = self._prediction
        if pr is None:
            lines.append("(none yet)")
        else:
            hv_now = s.pareto_status.hypervolume if s.pareto_status is not None else None
            lines.append(f"At iteration {pr['iteration']} you committed k = {pr['n_explore']} and predicted HV after {_f(pr['hv_after'], 4)}, "
                         f"mean pool std [{', '.join(_f(v, 4) for v in pr['mean_pool_std'])}]. "
                         f"Measured: HV {_f(hv_now, 4)}, mean pool std [{', '.join(_f(v, 4) for v in mean_std)}].")
        opts = s.allocation_options.options
        prepared = [i for i, o in enumerate(opts) if not o.is_custom]
        order = [prepared[j] for j in self._rng.permutation(len(prepared))]
        self._shown_order = [opts[i].num_exploration for i in order]
        lines += ["", f"BATCH SPLITS (k = points from {self.arm}, q - k from qEHVI; commit with n_explore = k; random order)"]
        rem = s.context.get("stock_remaining")
        for i in order:
            opt = opts[i]
            lines.append(f"k = {opt.num_exploration}: {opt.num_exploitation} qEHVI + {opt.num_exploration} {self.arm} | "
                         f"predicted HV gain {_f(opt.hypervolume_improvement, 4)} ({_f(_pct(opt.hypervolume_improvement, self._hv_norm), 2)}% of current HV) | "
                         f"predicted change in pool NLPD {_f(self._option_nlpd.get(i), 4)} nats | "
                         f"pool variance reduction {_f(self._option_vr.get(i), 4)} ({_f(_pct(self._option_vr.get(i), self._pool_var), 2)}% of pool variance)")
            for row in self._point_rows(opt.all_points):
                lines.append("    " + self._fmt_row(row))
            if rem is not None:
                lines.append(self._grams_line(opt.all_points))
        lines += ["", f"WORKING DIRECTORY FILES: pool.csv ({len(X_pool)} rows: id, composition, GP mean and std per objective, "
                  f"distance to nearest evaluated point, qEHVI score, {self.arm} score"
                  + (", grams per stocked element" if rem is not None else "") + "), history.csv (every evaluated point: composition, "
                  "raw objective values, is_pareto, loo_z per objective), options.json (the splits with their numbers).",
                  "", "Decide this batch and call commit."]
        return lines

    def _plan_lines(self) -> list:
        if not self.plan_mode:
            return []
        if self.plan is None:
            return ["YOUR PLAN", "(none yet: call set_plan before commit)", ""]
        p = self.plan
        it = self._state.iteration
        left_full = p["explore_batches"] - self._full_explore_taken
        if left_full > 0:
            phase = f"phase 1, whole exploratory batches: {self._full_explore_taken} of {p['explore_batches']} taken, this batch is one of them"
        elif it <= p["mixed_through"]:
            phase = f"phase 2, one exploratory point per batch through iteration {p['mixed_through']} ({p['mixed_through'] - it + 1} batches including this one)"
        else:
            phase = f"phase 3, exploitation only (since iteration {p['mixed_through'] + 1})"
        return [f"YOUR PLAN (set at iteration {p['set_at']}, revised {self.plan_revisions} times)",
                f"{p['explore_batches']} whole exploratory batches first, then one exploratory point per batch through iteration {p['mixed_through']}, then exploitation only.",
                f"Now: {phase}. Exploratory points taken since the plan was set: {self._explore_taken}.",
                p["text"], ""]

    def _set_plan(self, explore_batches=None, mixed_through=None, text: str = "", reason: str = "") -> dict:
        for name, v in (("explore_batches", explore_batches), ("mixed_through", mixed_through)):
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                return {"error": f"{name} must be a non-negative integer"}
        if self.plan is not None:
            self.plan_revisions += 1
        self.plan = {"explore_batches": explore_batches, "mixed_through": mixed_through,
                     "text": str(text or "")[:500], "reason": str(reason or "")[:300], "set_at": self._state.iteration}
        self._explore_taken = 0
        self._full_explore_taken = 0
        return {"ok": True, "plan": self.plan}

    def _write_workbench(self, mu_pool, sd_pool) -> None:
        ctx = self._state.context
        X = ctx["X_pool"].cpu().numpy()
        X_hist = np.asarray(ctx["X_history"])
        ehvi, jes = ctx["acq_manager"].score_pool(
            ctx["model"], ctx["X_pool"], ctx["pareto_Y_norm"], ctx["ref_point_norm"], ctx["mc_samples"])
        ehvi, jes = np.asarray(ehvi), np.asarray(jes)
        dist = np.linalg.norm(X[:, None, :] - X_hist[None, :, :], axis=-1).min(axis=1)
        k = self.shortlist_k
        rows = {}
        top = {"top_qehvi": [int(i) for i in np.argsort(-ehvi)[:k]],
               "top_jes": [int(i) for i in np.argsort(-jes)[:k]],
               "top_std": [int(i) for i in np.argsort(-sd_pool.sum(axis=1))[:k]]}
        for i in set(top["top_qehvi"]) | set(top["top_jes"]) | set(top["top_std"]):
            rows[i] = {"composition": [round(float(v), 3) for v in X[i]],
                       "gp_mean": [round(float(v), 4) for v in mu_pool[i]],
                       "gp_std": [round(float(v), 4) for v in sd_pool[i]],
                       "dist": round(float(dist[i]), 4)}
        self._qehvi_top = set(top["top_qehvi"])
        self._pool_scores = {"ehvi": ehvi, "jes": jes, "rows": rows, **top}
        acq = ctx["acq_manager"]
        self._option_vr = {i: acq.batch_variance_reduction(ctx["model"], opt.all_points)
                           for i, opt in enumerate(self._state.allocation_options.options)}
        self._pool_var = acq.pool_mean_variance(ctx["model"])
        if self.mode == "split":
            self._option_nlpd = {i: acq.batch_nlpd_change(ctx["model"], opt.all_points)
                                 for i, opt in enumerate(self._state.allocation_options.options)}
        Yp = ctx["pareto_Y_norm"]
        self._hv_norm = Hypervolume(ref_point=ctx["ref_point_norm"]).compute(Yp[pareto_mask(Yp)])

        d = X.shape[1]
        n_obj = mu_pool.shape[1]
        names = self.objective_names or [f"obj{j}" for j in range(n_obj)]
        with (self.workdir / "pool.csv").open("w", newline="") as f:
            w = csv.writer(f)
            rem, labels = ctx.get("stock_remaining"), ctx.get("stock_labels")
            G = grams(X, labels)[:, [labels.index(e) for e in rem]] if rem is not None else np.empty((len(X), 0))
            w.writerow(["id"] + [f"x{j}" for j in range(d)] + [f"gp_mean_{n}" for n in names]
                       + [f"gp_std_{n}" for n in names] + ["dist_to_evaluated", "qehvi", f"{self.arm}_score" if self.mode == "split" else "var_red"]
                       + [f"grams_{e}" for e in (rem or {})])
            for i in range(len(X)):
                w.writerow([i] + [round(float(v), 4) for v in X[i]] + [round(float(v), 5) for v in mu_pool[i]]
                           + [round(float(v), 5) for v in sd_pool[i]] + [round(float(dist[i]), 4),
                                                                          round(float(ehvi[i]), 6), round(float(jes[i]), 6)]
                           + [round(float(v), 3) for v in G[i]])
        Y_hist = np.asarray(ctx.get("Y_history"))
        mask = ctx.get("pareto_mask")
        loo = self._loo = np.column_stack([menu_metrics.loo_z(gp).cpu().numpy() for gp in ctx["model"].models])
        with (self.workdir / "history.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow([f"x{j}" for j in range(d)] + list(names) + ["is_pareto"] + [f"loo_z_{n}" for n in names])
            for i in range(len(X_hist)):
                y = [round(float(v), 5) for v in Y_hist[i]] if Y_hist.ndim == 2 and i < len(Y_hist) else []
                z = [round(float(v), 3) for v in loo[i]] if i < len(loo) else [""] * len(names)
                w.writerow([round(float(v), 4) for v in X_hist[i]] + y + [int(mask[i]) if mask is not None and i < len(mask) else ""] + z)
        opts = []
        for i, opt in enumerate(self._state.allocation_options.options):
            opts.append({"index": i, "n_qehvi": opt.num_exploitation, "n_ivr": opt.num_exploration,
                         "ehvi": opt.hypervolume_improvement, "var_red": self._option_vr.get(i), "mi": opt.information_gain,
                         **({"nlpd_change": self._option_nlpd.get(i)} if self.mode == "split" else {}),
                         "points": [[round(float(v), 4) for v in p] for p in opt.all_points]})
        (self.workdir / "options.json").write_text(json.dumps(opts))

    def _point_rows(self, pts: np.ndarray) -> list:
        ctx = self._state.context
        mu, sd = ctx["gp_manager"].predict(ctx["model"], torch.tensor(pts))
        X_hist = np.asarray(ctx["X_history"])
        dist = np.linalg.norm(pts[:, None, :] - X_hist[None, :, :], axis=-1).min(axis=1)
        return [{"composition": [round(float(v), 3) for v in pts[j]],
                 "gp_mean": [round(float(v), 4) for v in mu[j]],
                 "gp_std": [round(float(v), 4) for v in sd[j]],
                 "dist": round(float(dist[j]), 4)} for j in range(len(pts))]

    @staticmethod
    def _fmt_row(row: dict) -> str:
        return f"x={row['composition']} mean={row['gp_mean']} std={row['gp_std']} dist to evaluated={row['dist']}"

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def _check_ids(self, point_ids):
        n = len(self._state.context["X_pool"])
        if not isinstance(point_ids, list) or any(isinstance(i, bool) or not isinstance(i, int) for i in point_ids):
            return "point_ids must be a list of integers"
        if len(point_ids) != self._q:
            return f"point_ids needs exactly {self._q} entries, got {len(point_ids)}"
        if len(set(point_ids)) != len(point_ids):
            return "point_ids must be distinct"
        bad = [i for i in point_ids if not 0 <= i < n]
        if bad:
            return f"ids outside the pool (0..{n - 1}): {bad}"
        return None

    def _score_points(self, point_ids):
        ctx = self._state.context
        X = ctx["X_pool"].cpu().numpy()
        pts = X[np.array(point_ids, dtype=int)]
        acq = ctx["acq_manager"]
        ehvi = acq._evaluate_hypervolume_improvement(
            model=ctx["model"], points=pts, pareto_front=ctx["pareto_Y_norm"],
            reference_point=ctx["ref_point_norm"], mc_samples=ctx["mc_samples"])
        mi, mi_obj = acq._evaluate_mutual_information(model=ctx["model"], points=pts)
        self._last_vr = acq.batch_variance_reduction(ctx["model"], pts)
        if self.mode == "split":
            self._last_nlpd = acq.batch_nlpd_change(ctx["model"], pts)
        return pts, float(ehvi), float(mi), [float(v) for v in mi_obj]

    def _score_batch(self, point_ids=None) -> dict:
        if self._calls["score_batch"] >= MAX_SCORE_CALLS:
            return {"error": f"score_batch limit of {MAX_SCORE_CALLS} per iteration reached"}
        err = self._check_ids(point_ids)
        if err:
            return {"error": err}
        self._calls["score_batch"] += 1
        pts, ehvi, mi, mi_obj = self._score_points(point_ids)
        if self.mode == "split":
            out = {"point_ids": point_ids, "predicted_hv_gain": ehvi, "pct_of_hv": _pct(ehvi, self._hv_norm),
                   "predicted_pool_nlpd_change": self._last_nlpd, "var_red": self._last_vr,
                   "var_red_pct_of_pool_var": _pct(self._last_vr, self._pool_var)}
        else:
            out = {"point_ids": point_ids, "ehvi": ehvi, "ehvi_pct_of_hv": _pct(ehvi, self._hv_norm), "var_red": self._last_vr,
                   "var_red_pct_of_pool_var": _pct(self._last_vr, self._pool_var), "mi": mi, "mi_per_objective": mi_obj}
        rem, labels = self._state.context.get("stock_remaining"), self._state.context.get("stock_labels")
        if rem is not None:
            g = grams(pts, labels).sum(axis=0)
            out["grams_used_and_remaining_after"] = {e: [round(float(g[labels.index(e)]), 2),
                                                         round(float(r - g[labels.index(e)]), 2)] for e, r in rem.items()}
        return out

    def _run_python(self, code=None) -> dict:
        if self._calls["run_python"] >= MAX_PYTHON_CALLS:
            return {"error": f"run_python limit of {MAX_PYTHON_CALLS} per iteration reached"}
        if not isinstance(code, str) or not code.strip():
            return {"error": "code must be a non-empty string"}
        self._calls["run_python"] += 1
        script = self.workdir / "snippet.py"
        script.write_text(code)
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.workdir), "CUDA_VISIBLE_DEVICES": "",
               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            r = subprocess.run([sys.executable, "-I", str(script)], cwd=self.workdir, env=env,
                               capture_output=True, text=True, timeout=PYTHON_TIMEOUT_S, preexec_fn=_limit_child)
        except subprocess.TimeoutExpired:
            return {"error": f"timed out after {PYTHON_TIMEOUT_S}s"}
        return {"returncode": r.returncode, "stdout": r.stdout[-4000:], "stderr": r.stderr[-1500:]}

    def _commit(self, option_index=None, point_ids=None, reason_code=None, rationale: str = "", note: str = "") -> dict:
        if self._committed is not None:
            return {"error": "already committed this iteration"}
        if reason_code not in REASON_CODES:
            return {"error": f"reason_code must be one of {REASON_CODES}"}
        if (option_index is None) == (point_ids is None):
            return {"error": "give exactly one of option_index or point_ids"}
        rationale, note = str(rationale or ""), str(note or "")[:500]
        if self.plan_mode and self.plan is None:
            return {"error": "call set_plan before commit"}
        opts = self._state.allocation_options.options
        if option_index is not None:
            if isinstance(option_index, bool) or not isinstance(option_index, int) or not 0 <= option_index < len(opts):
                return {"error": f"option_index must be an integer from 0 to {len(opts) - 1}"}
            opt = opts[option_index]
            self._committed = {"index": option_index, "rationale": rationale, "reason_code": reason_code, "note": note,
                               "point_ids": [], "n_exploit": opt.num_exploitation, "n_explore": opt.num_exploration}
            return {"ok": True, "option_index": option_index}
        err = self._check_ids(point_ids)
        if err:
            return {"error": err}
        index, n_exploit, n_explore = self._add_custom(point_ids)
        ehvi, mi = opts[index].hypervolume_improvement, opts[index].information_gain
        self._committed = {"index": index, "rationale": rationale, "reason_code": reason_code, "note": note,
                           "point_ids": point_ids, "n_exploit": n_exploit, "n_explore": n_explore}
        return {"ok": True, "option_index": index, "ehvi": ehvi, "ehvi_pct_of_hv": _pct(ehvi, self._hv_norm),
                "var_red": self._last_vr, "var_red_pct_of_pool_var": _pct(self._last_vr, self._pool_var), "mi": mi}

    def _add_custom(self, point_ids):
        """Append the composed batch as a custom option; returns (index, n_exploit, n_explore). A point counts as
        exploitation when it is in the qEHVI shortlist."""
        opts = self._state.allocation_options.options
        pts, ehvi, mi, mi_obj = self._score_points(point_ids)
        exploit = [i for i in point_ids if i in self._qehvi_top]
        explore = [i for i in point_ids if i not in self._qehvi_top]
        X = self._state.context["X_pool"].cpu().numpy()
        option = AllocationOption(
            num_exploitation=len(exploit), num_exploration=len(explore),
            exploitation_points=X[np.array(exploit, dtype=int)] if exploit else np.empty((0, X.shape[1])),
            exploration_points=X[np.array(explore, dtype=int)] if explore else np.empty((0, X.shape[1])),
            hypervolume_improvement=ehvi, information_gain=mi, information_gain_per_objective=mi_obj,
            total_batch_size=self._q, is_custom=True)
        opts.append(option)
        index = len(opts) - 1
        self._option_vr[index] = self._last_vr
        self._option_nlpd[index] = self._last_nlpd
        return index, len(exploit), len(explore)

    def _commit_split(self, n_explore=None, point_ids=None, rationale: str = "", prediction=None) -> dict:
        if self._committed is not None:
            return {"error": "already committed this iteration"}
        if (n_explore is None) == (point_ids is None):
            return {"error": "give exactly one of n_explore or point_ids"}
        n_obj = len(self._state.context["model"].models)
        try:
            pred = {"hv_after": float(prediction["hv_after"]),
                    "mean_pool_std": [float(v) for v in prediction["mean_pool_std"]]}
        except (TypeError, KeyError, ValueError):
            return {"error": "prediction must be {hv_after: number, mean_pool_std: [number per objective]}"}
        if len(pred["mean_pool_std"]) != n_obj:
            return {"error": f"mean_pool_std needs {n_obj} entries"}
        opts = self._state.allocation_options.options
        if n_explore is not None:
            match = [i for i, o in enumerate(opts) if not o.is_custom and o.num_exploration == n_explore]
            if isinstance(n_explore, bool) or not match:
                return {"error": f"n_explore must be one of {sorted(o.num_exploration for o in opts if not o.is_custom)}"}
            index, ids = match[0], []
            n_exploit = opts[index].num_exploitation
        else:
            err = self._check_ids(point_ids)
            if err:
                return {"error": err}
            index, n_exploit, n_explore = self._add_custom(point_ids)
            ids = point_ids
        self._committed = {"index": index, "rationale": str(rationale or ""), "reason_code": "", "note": "",
                           "point_ids": ids, "n_exploit": n_exploit, "n_explore": n_explore, "prediction": pred}
        return {"ok": True, "n_explore": n_explore, "predicted_hv_gain": opts[index].hypervolume_improvement,
                "predicted_pool_nlpd_change": self._option_nlpd.get(index)}

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_call(self, iteration, trip, prompt, msg, calls, usage, latency) -> None:
        if not self.log_dir:
            return
        record = {"iteration": iteration, "trip": trip, "model": self.client.model, "provider": self.client.provider,
                  "latency_s": round(latency, 3), "prompt": prompt, "content": msg.content,
                  "tool_calls": [{"name": c.function.name, "arguments": c.function.arguments} for c in calls],
                  "usage": usage}
        with (self.log_dir / "agent_calls.jsonl").open("a") as f:
            f.write(json.dumps(record, default=float) + "\n")

    def _log_tool(self, iteration, trip, name, args, result) -> None:
        if not self.log_dir:
            return
        with (self.log_dir / "agent_tools.jsonl").open("a") as f:
            f.write(json.dumps({"iteration": iteration, "trip": trip, "tool": name, "arguments": args,
                                "result": result}, default=float) + "\n")

    def _log_trace(self, row: Dict[str, Any]) -> None:
        path = self.log_dir / "agent_trace.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=TRACE_COLUMNS + (["shown_order"] if self.mode == "split" else []))
            if new:
                w.writeheader()
            w.writerow(row)
