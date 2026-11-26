# resource_allocation/qehvi_first_policy.py
"""
QEHVIFirstDecisionMaker — one LLM call per iteration (Rule-Swap).

The LLM receives the history table, the allocation options and the rules in
prompts/rule_swap.md, filled with the campaign state. It replies with
SELECTED_OPTION and REASONING. An unparseable reply selects Option 0.
"""

from __future__ import annotations

import json
import os
import re
import time
import logging
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

from resource_allocation.decision_maker import DecisionMaker
from resource_allocation.decision_state import DecisionState, StrategyOutcome

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------

class _RateLimiter:
    def __init__(self, min_seconds: float = 0.0, max_qpm: Optional[int] = None):
        self.min_gap = min_seconds
        self.qpm = max_qpm
        self._last: float = 0.0
        self._times: Deque[float] = deque()

    def wait(self):
        now = time.monotonic()
        gap = self.min_gap - (now - self._last)
        if gap > 0:
            time.sleep(gap)
            now = time.monotonic()
        if self.qpm is not None:
            cutoff = now - 60.0
            while self._times and self._times[0] < cutoff:
                self._times.popleft()
            if len(self._times) >= self.qpm:
                sleep_for = self._times[0] + 60.0 - now
                if sleep_for > 0:
                    time.sleep(sleep_for)
                    now = time.monotonic()
        self._last = now
        self._times.append(now)


def _call_llm(client, prompt: str) -> str:
    return client.create(messages=[{"role": "user", "content": prompt}]).choices[0].message.content


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _hv_per_pt(o: StrategyOutcome) -> Optional[float]:
    if o.pareto_points_added > 0:
        return o.actual_improvement / o.pareto_points_added
    return None


def _fmt_history(state: DecisionState) -> str:
    outcomes = state.strategy_outcomes
    if not outcomes:
        return "  (no completed iterations yet)"

    lines = []
    for o in outcomes:
        hv_pct = (o.actual_improvement / o.hv_before * 100) if o.hv_before > 1e-9 else 0.0
        hpp = _hv_per_pt(o)
        hpp_str = f"+{hpp:.4f}" if hpp is not None and hpp >= 0 else (f"{hpp:.4f}" if hpp is not None else "—")
        lines.append(
            f"  Iter {o.iteration}: {o.n_exploit} qEHVI + {o.n_explore} JES "
            f"→ {o.pareto_points_added:+d} Pareto pts, "
            f"HV {o.hv_before:.4f}→{o.hv_after:.4f} ({hv_pct:+.1f}%), "
            f"HV/pt={hpp_str}"
        )
    return "\n".join(lines)


def _fmt_options(state: DecisionState) -> str:
    lines = []
    for i, opt in enumerate(state.allocation_options.options):
        n_exp = getattr(opt, "num_exploitation", "?")
        n_exr = getattr(opt, "num_exploration", "?")
        ehvi = getattr(opt, "hypervolume_improvement", float("nan"))
        mi = getattr(opt, "information_gain", float("nan"))
        lines.append(
            f"  Option {i}: {n_exp} qEHVI + {n_exr} JES "
            f"| qEHVI score={ehvi:.4f} | MutualInfo={mi:.4f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class QEHVIFirstDecisionMaker(DecisionMaker):
    """
    One LLM call per iteration. The prompt is prompts/rule_swap.md filled with the campaign state.

    Parameters
    ----------
    llm :
        LangChain chat model with invoke(prompt) returning an object with .content.
    problem_description : str
    objective_names : list[str]
    log_dir : str | None
    min_seconds_between_calls : float
    max_calls_per_minute : int | None
    """

    def __init__(
        self,
        llm,
        problem_description: str = "",
        objective_names: Optional[List[str]] = None,
        log_dir: Optional[str] = None,
        min_seconds_between_calls: float = 1.0,
        max_calls_per_minute: Optional[int] = None,
    ):
        self.llm = llm
        self.problem_description = problem_description
        self.objective_names = objective_names or ["Objective 1", "Objective 2"]
        self.log_dir = log_dir
        template_path = Path(__file__).resolve().parents[2] / "prompts" / "rule_swap.md"
        self._template = template_path.read_text(encoding="utf-8")
        self._rate_limiter = _RateLimiter(
            min_seconds=min_seconds_between_calls,
            max_qpm=max_calls_per_minute,
        )
        self._decision_history: List[Dict] = []

        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def make_decision(self, state: DecisionState) -> Tuple[int, str, Optional[Dict]]:
        from resource_allocation.fixed_policy import RuleBasedPolicy

        num_options = len(state.allocation_options.options)
        prompt = self._build_prompt(state)

        self._rate_limiter.wait()
        print(f"\n{'─'*60}")
        print(f"[QEHVIFirst — Rule-Swap] Iteration {state.iteration}")
        print(f"{'─'*60}")
        print(prompt)
        try:
            response = _call_llm(self.llm, prompt)
            print(f"\n[Response]\n{response}")
            print(f"{'─'*60}")
            option_idx, reasoning = self._parse_decision(response, num_options)
        except Exception as exc:
            logger.warning(
                "[QEHVIFirst] LLM error at iter %d: %s — falling back to Option 0",
                state.iteration, exc,
            )
            option_idx = 0
            reasoning = f"[Fallback due to error: {exc}]"

        rule_choice = RuleBasedPolicy().make_decision(state)[0]

        record = {
            "iteration": state.iteration,
            "selected_option": option_idx,
            "reasoning": reasoning,
            "rule_based_choice": rule_choice,
            "budget_remaining": getattr(state, "budget_remaining", None),
            "time_remaining": getattr(state, "time_remaining", None),
        }
        self._decision_history.append(record)
        self._log(state.iteration, record)

        return option_idx, reasoning, None

    def cleanup(self):
        if self.log_dir and self._decision_history:
            path = os.path.join(self.log_dir, "decision_history.json")
            with open(path, "w") as f:
                json.dump(self._decision_history, f, indent=2, default=str)

    # ------------------------------------------------------------------
    # Prompt
    # ------------------------------------------------------------------

    def _build_prompt(self, state: DecisionState) -> str:
        objs = self.objective_names
        objectives = (
            objs[0] if len(objs) == 1
            else ", ".join(objs[:-1]) + f" and {objs[-1]}"
        )

        b = state.budget_remaining
        if state.announced_budget_remaining is not None:
            b = min(b, state.announced_budget_remaining)
        t = state.time_remaining
        if state.announced_time_remaining is not None:
            t = min(t, state.announced_time_remaining)
        q = state.allocation_options.options[0].total_batch_size
        evals_left = min(int(b // state.cost_per_point), int(t // state.time_per_point) * q)

        events = "; ".join(
            list(state.recent_events) + [f"upcoming: {e}" for e in state.upcoming_events]
        ) or "none"

        num_options = len(state.allocation_options.options)
        return self._template.format(
            problem_description=self.problem_description,
            objectives=objectives,
            history=_fmt_history(state),
            options=_fmt_options(state),
            evals_left=evals_left,
            budget_remaining=f"${state.budget_remaining:.2f} (${state.cost_per_point:.2f}/point)",
            time_remaining=f"{state.time_remaining:.1f} weeks",
            events=events,
            max_option=num_options - 1,
        )

    # ------------------------------------------------------------------
    # Parser
    # ------------------------------------------------------------------

    def _parse_decision(self, text: str, num_options: int) -> Tuple[int, str]:
        m = re.search(r"SELECTED_OPTION:\s*(\d+)", text, re.IGNORECASE)
        if m:
            idx = int(m.group(1))
            if not (0 <= idx < num_options):
                logger.warning(
                    "[QEHVIFirst] Option %d out of range [0,%d), falling back to 0",
                    idx, num_options,
                )
                idx = 0
        else:
            logger.warning("[QEHVIFirst] Could not parse SELECTED_OPTION, falling back to 0")
            idx = 0

        m = re.search(r"REASONING:\s*(.+?)(?:\n|$)", text, re.IGNORECASE | re.DOTALL)
        reasoning = m.group(1).strip() if m else text.strip()
        return idx, reasoning

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log(self, iteration: int, record: Dict):
        if not self.log_dir:
            return
        path = os.path.join(self.log_dir, f"qehvi_first_iteration_{iteration}.json")
        with open(path, "w") as f:
            json.dump(record, f, indent=2, default=str)
