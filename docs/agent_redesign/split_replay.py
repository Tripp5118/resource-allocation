"""Replay saved decision states through Agentic-RA --agent-mode split (and, for the edit test, the old menu prompt).

States: the same 25 council_facts decisions order_replay.py used (order_replay.load_states). Each is rebuilt from the
saved run: GP refit on the evaluations before that iteration, pool drawn as run_bo_experiment draws it, option points
taken from <run>_options.csv for that iteration (so the batches are the ones the agent saw), and the campaign-state
numbers, history rows and the logged note parsed from the saved trip-1 prompt. Every call forces commit on the first
round trip, as in order_replay.py.

Tests (call counts are the maximum, one retry per failed call is counted against a hard cap):
  order   25 states x {rotation 0, rotation 0 again, rotation 1, rotation 2}, split mode            100 calls
  edit    10 states x {edit A, edit B} x {split, menu}                                             40 calls
          edit A: rows with k >= 1 get the k = 0 row's NLPD change and variance reduction (and, in menu,
                  its variance reduction and MI), so k = 0 is at least as good on both scores
          edit B: rows with k < q get EHVI 0, so k = q is at least as good on both scores
Run from the worktree root:
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/src ../resource-allocation/.venv/bin/python docs/agent_redesign/split_replay.py \
      {selfcheck|order|edit|analyze}
Writes split_order.csv and split_edit.csv next to this file.
"""
import itertools
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from order_replay import MAIN, load_states, system_prompt as menu_system  # noqa: E402

from resource_allocation.acq_ucb import AcquisitionFunctionManager, AllocationOption  # noqa: E402
from resource_allocation.agent_policy import FORCED_COMMIT, TOOLS, AgentDecisionMaker, split_tools  # noqa: E402
from resource_allocation.batched_runs import compute_normalization_params  # noqa: E402
from resource_allocation.decision_state import DecisionState, ParetoStatus, StrategyOutcome  # noqa: E402
from resource_allocation.design_space import DesignSpace  # noqa: E402
from resource_allocation.experiments.config import EXPERIMENTS  # noqa: E402
from resource_allocation.gp_models import DEVICE, DTYPE, GPModelManager  # noqa: E402
from resource_allocation.pareto import pareto_mask  # noqa: E402

MAX_ATTEMPTS = 160
_attempts = itertools.count(1)
_lock = threading.Lock()
ROT = ([0, 1, 2], [1, 2, 0], [2, 0, 1])  # k shown top to bottom


class FixedOrder:
    def __init__(self, order):
        self.order = order

    def permutation(self, n):
        return np.array(self.order[:n])


@lru_cache(None)
def setup(problem):
    cfg = EXPERIMENTS[problem]
    np.random.seed(cfg["setup_seed"])
    torch.manual_seed(cfg["setup_seed"])
    ds = DesignSpace(components=cfg["components"], step=cfg["step"], seed=cfg["setup_seed"], groups=cfg.get("groups"))
    norm = compute_normalization_params(ds, cfg["model_path"], cfg["x_scaler_path"], cfg["y_scaler_path"],
                                        cfg["postprocess_fn"], n_samples=100, objective_names=cfg["objective_names"])
    return cfg, ds, norm


def _num(pat, text, cast=float):
    m = re.search(pat, text)
    return None if m is None else cast(m.group(1))


def parse_prompt(prompt):
    """Campaign-state numbers, history rows and the logged note from a saved menu-mode trip-1 prompt."""
    out = dict(budget=_num(r"budget ([\d.]+), time", prompt), time=_num(r"budget [\d.]+, time ([\d.]+), cost", prompt),
               cost=_num(r"cost per point ([\d.]+)", prompt), tpp=_num(r"time per iteration ([\d.]+)\)", prompt),
               ann_budget=_num(r"Announced cut, applies after this batch: budget ([\d.]+)", prompt),
               ann_time=_num(r"Announced cut, applies after this batch: budget [\d.n/a]+, time ([\d.]+)", prompt),
               upcoming=_num(r"Upcoming events: (.*)", prompt, str), recent=_num(r"Recent events: (.*)", prompt, str))
    m = re.search(r"Pareto front: (\d+) points, HV ([-\d.]+), change last iteration ([-\d.n/a]+) \(([-\d.n/a]+)%\)", prompt)
    out["pareto"] = None if m is None else ParetoStatus(
        num_points=int(m.group(1)), hypervolume=float(m.group(2)),
        hypervolume_change=float(m.group(3)) if m.group(3) != "n/a" else 0.0,
        hypervolume_change_pct=float(m.group(4)) if m.group(4) != "n/a" else 0.0,
        points_added_last_iter=0, points_improved_last_iter=0, status="")
    ms = re.search(r"Mean GP std over the pool.*?: ([-\d., ]+?)(?: \(last iteration: ([-\d., ]+)\))?$", prompt, re.M)
    out["prev_std"] = None if ms is None or ms.group(2) is None else np.array([float(v) for v in ms.group(2).split(",")])
    out["logged_std"] = None if ms is None else np.array([float(v) for v in ms.group(1).split(",")])
    mc = re.search(r"\(last iteration: ([\d.]+) / ([\d.]+)\)", prompt)
    out["prev_cov"] = None if mc is None else (float(mc.group(1)), float(mc.group(2)))
    hist, dec = [], {}
    for line in prompt.split("\n"):
        f = [x.strip() for x in line.split("|")]
        if len(f) == 11 and f[0].isdigit():
            hb, ha = (float(v) for v in f[3].split("->"))
            nan = lambda v: None if v == "n/a" else float(v)  # noqa: E731
            it = int(f[0])
            hist.append(StrategyOutcome(iteration=it, n_exploit=int(f[1]), n_explore=int(f[2]), score_before=0, score_after=0,
                                        improvement=0, pareto_points_added=int(f[5]), pareto_points_improved=0,
                                        expected_improvement=0, actual_improvement=float(f[4]), hv_before=hb, hv_after=ha,
                                        surprise=nan(f[10])))
            dec[it] = {"qehvi": nan(f[6]), "vr": nan(f[7]), "mi": nan(f[8])}
    out["history"], out["decisions"] = hist, dec
    note = prompt.split("YOUR NOTE FROM LAST ITERATION\n", 1)[1].rsplit("\n\nDecide this batch", 1)[0]
    out["note"] = None if note == "(none)" else note
    return out


def rebuild(st):
    """DecisionState for a saved decision (see the module docstring)."""
    cfg, ds, norm = setup(st["problem"])
    t, seed = int(st["iteration"]), int(st["seed"])
    d = MAIN / "results" / st["run"] / st["problem"] / f"seed_{seed}" / "Agentic-RA"
    ev = pd.read_csv(d / "Agentic-RA_evaluations.csv")
    ev = ev[ev.iteration < t]
    xc = sorted([c for c in ev.columns if c.startswith("x_")], key=lambda c: int(c[2:]))
    X, Yr = ev[xc].to_numpy(float), ev[cfg["objective_names"]].to_numpy(float)
    Yn = (Yr - norm["mean"]) / norm["std"]
    bounds = torch.tensor(ds.get_bounds(), dtype=DTYPE)
    gpm = GPModelManager(bounds)
    acq = AcquisitionFunctionManager(bounds=bounds, n_objectives=Yr.shape[1], explore_acq="varred")
    Xt, Yt = torch.tensor(X, dtype=DTYPE, device=DEVICE), torch.tensor(Yn, dtype=DTYPE, device=DEVICE)
    torch.manual_seed(seed + t)
    model = gpm.fit_model(Xt, Yt)
    pareto_Y, ref = acq.compute_pareto_front(Yt)
    Xp = ds.sample(cfg["pool_subsample"], method="sobol", seed=seed + t)
    done = set(map(tuple, np.round(X, 4)))
    Xp = Xp[np.array([tuple(np.round(x, 4)) not in done for x in Xp])]
    X_pool = torch.tensor(Xp, dtype=DTYPE, device=DEVICE)
    acq.pool_norm = acq._normalize_points(X_pool)
    op = pd.read_csv(d / "Agentic-RA_options.csv")
    op = op[(op.iteration == t) & (~op.is_custom)]
    opts = []
    for _, g in sorted(op.groupby("option"), key=lambda kv: kv[1].n_exp.iloc[0]):
        g = g.sort_values("point_idx")
        ex = g[g.source == "qEHVI"][xc].to_numpy(float)
        er = g[g.source != "qEHVI"][xc].to_numpy(float)
        opts.append(AllocationOption(num_exploitation=int(g.n_opt.iloc[0]), num_exploration=int(g.n_exp.iloc[0]),
                                     exploitation_points=ex.reshape(-1, len(xc)), exploration_points=er.reshape(-1, len(xc)),
                                     hypervolume_improvement=float(g.full_qehvi.iloc[0]), information_gain=float(g.full_entropy.iloc[0]),
                                     total_batch_size=cfg["total_batch_size"]))
    p = parse_prompt(st["prompt"])
    pm = pareto_mask(torch.tensor(Yr, dtype=DTYPE)).cpu().numpy().astype(bool)
    ctx = {"model": model, "gp_manager": gpm, "acq_manager": acq, "X_pool": X_pool, "X_history": X, "Y_history": Yr,
           "sources": ev.source.tolist(), "pareto_mask": pm, "pareto_Y_norm": pareto_Y, "ref_point_norm": ref,
           "mc_samples": cfg["mc_samples"], "stock_remaining": None, "stock_labels": ds.labels, "stock_initial": None,
           "stock_used_last": None}
    state = DecisionState(iteration=t, budget_remaining=p["budget"], time_remaining=p["time"], cost_per_point=p["cost"],
                          time_per_point=p["tpp"], strategy_outcomes=p["history"], pareto_status=p["pareto"],
                          total_points_evaluated=len(X), allocation_options=SimpleNamespace(options=opts),
                          upcoming_events=[p["upcoming"]] if p["upcoming"] else [],
                          recent_events=[p["recent"]] if p["recent"] else [],
                          announced_budget_remaining=p["ann_budget"], announced_time_remaining=p["ann_time"], context=ctx)
    return state, p, cfg


def render(state, p, cfg, mode, order=None, edit=None):
    """The trip-1 (system, user, tools) for one version; order = k top to bottom (split), edit = None | "A" | "B"."""
    dm = AgentDecisionMaker(client=None, problem_description=cfg["problem_text" if mode == "split" else "problem_description"],
                            objective_names=cfg["objective_names"], mode=mode, explore_acq="varred",
                            prompt_file="agent_split.md" if mode == "split" else str(MAIN / "prompts/council_facts.md"))
    if mode == "menu":
        dm.system = menu_system(cfg["name"])
        dm.note = p["note"]
    dm._state, dm._q = state, cfg["total_batch_size"]
    dm._prev_mean_std, dm._prev_cov = p["prev_std"], p["prev_cov"]
    dm._outcomes = {o.iteration: o for o in p["history"]}
    dm._decisions = dict(p["decisions"])
    state.strategy_outcomes = []
    if order is not None:
        dm._rng = FixedOrder(order)
    opts = state.allocation_options.options
    saved_ehvi = [o.hypervolume_improvement for o in opts]
    saved_mi = [o.information_gain for o in opts]
    if edit:
        wb = dm._write_workbench

        def edited(mu, sd):
            wb(mu, sd)
            i0 = next(i for i, o in enumerate(opts) if o.num_exploration == 0)
            for i, o in enumerate(opts):
                if edit == "A" and o.num_exploration > 0:
                    dm._option_vr[i] = dm._option_vr[i0]
                    if i in dm._option_nlpd:
                        dm._option_nlpd[i] = dm._option_nlpd[i0]
                    o.information_gain = saved_mi[i0]
                if edit == "B" and o.num_exploration < dm._q:
                    o.hypervolume_improvement = 0.0
        dm._write_workbench = edited
    text = dm._build_prompt()
    for o, e, m in zip(opts, saved_ehvi, saved_mi):  # undo edits on the shared option objects
        o.hypervolume_improvement, o.information_gain = e, m
    tools = split_tools(dm.arm) if mode == "split" else TOOLS
    return dm.system, text, tools, dm


def call(system, text, tools):
    from resource_allocation import llm_client
    for _ in range(2):
        with _lock:
            if next(_attempts) > MAX_ATTEMPTS:
                return None, "attempt cap reached"
        try:
            from resource_allocation.agent_policy import FORCE_TOOL, LAST_TRIP_ASK
            if not FORCE_TOOL:  # model rejects forced tool choice: ask in words (a difference from the GPT runs)
                text = text + "\n\n" + LAST_TRIP_ASK
            resp = llm_client.from_env().create(messages=[{"role": "system", "content": system}, {"role": "user", "content": text}],
                                                tools=tools, tool_choice=FORCED_COMMIT if FORCE_TOOL else "auto")
            for c in resp.choices[0].message.tool_calls or []:
                if c.function.name == "commit":
                    return json.loads(c.function.arguments), ""
            return None, "no commit call"
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:150]}"
            time.sleep(5)
    return None, err


def n_ivr(args, dm, mode):
    """Number of exploration points in the committed batch, by content."""
    if args is None:
        return None, False
    opts = dm._state.allocation_options.options
    if args.get("point_ids"):
        return sum(int(i) not in dm._qehvi_top for i in args["point_ids"]), True
    if mode == "split":
        return (int(args["n_explore"]) if args.get("n_explore") is not None else None), False
    i = args.get("option_index")
    return (opts[int(i)].num_exploration if i is not None and 0 <= int(i) < len(opts) else None), False


def selfcheck():
    """No LLM calls: rebuilt states match the logged prompts, arm text comes from code, order and k mapping hold."""
    from resource_allocation.acq_ucb import EXPLORE_ARMS
    states = load_states()
    st = states.iloc[0]
    state, p, cfg = rebuild(st)
    sysm, text, tools, dm = render(state, p, cfg, "split", order=[2, 0, 1])
    assert "IVR" in sysm and EXPLORE_ARMS["varred"][1] in sysm and "JES" not in sysm and "{arm" not in sysm
    assert "JES" not in text and "CANDIDATE SHORTLISTS" not in text and "YOUR NOTE" not in text
    assert [int(k) for k in re.findall(r"^k = (\d):", text, re.M)] == [2, 0, 1]
    for name, (label, desc) in EXPLORE_ARMS.items():
        s2 = (HERE.parents[1] / "prompts/agent_split.md").read_text().format(arm=label, arm_text=desc)
        assert label in s2 and desc in s2
    for k in (0, 1, 2):
        dm._committed = None
        r = dm._commit_split(n_explore=k, rationale="x", prediction={"hv_after": 1.0, "mean_pool_std": [0.5] * len(dm._state.context["model"].models)})
        assert r["ok"] and dm._state.allocation_options.options[dm._committed["index"]].num_exploration == k
    dm._committed = None
    assert "error" in dm._commit_split(n_explore=1, rationale="x", prediction={"hv_after": 1.0, "mean_pool_std": [0.5]})
    assert all(v <= 0 for v in dm._option_nlpd.values()), dm._option_nlpd
    print("split prompt, state 0:\n" + text[:200] + "\n...\n" + text[text.index("BATCH SPLITS"):][:900])
    print("rebuilt mean pool std", np.round(text and [float(v) for v in re.search(r"per objective \(objectives are standardized, prior std 1.0\): ([-\d., ]+?)(?: \(|$)", text, re.M).group(1).split(",")], 4),
          "logged", p["logged_std"])
    _, mtext, _, _ = render(state, p, cfg, "menu")
    a, b = mtext.split("PREPARED OPTIONS")[0].split("CAMPAIGN STATE")[1], st["prompt"].split("PREPARED OPTIONS")[0].split("CAMPAIGN STATE")[1]
    print("menu-mode rebuild, campaign state + history identical to the logged prompt:", a == b)
    print("selfcheck ok")


def run_order(workers=6):
    states = load_states()
    jobs = []
    for k, st in states.iterrows():
        state, p, cfg = rebuild(st)
        for ver, rot in (("rot0", 0), ("rot0_repeat", 0), ("rot1", 1), ("rot2", 2)):
            sysm, text, tools, dm = render(state, p, cfg, "split", order=ROT[rot])
            jobs.append((dict(state=k, run=st["run"], seed=st["seed"], iteration=st["iteration"], version=ver,
                              shown_order="".join(map(str, ROT[rot])), logged_n_ivr=st["logged_n_ivr"]), sysm, text, tools, dm))
        print("built state", k, flush=True)
    _run(jobs, HERE / "split_order.csv", "split", workers)


def run_order2(workers=6):
    """The two other non-monotone orders (k shown 0,2,1 and 1,0,2), 50 calls: does excluding the ascending and
    descending orders make the choice stable across orders?"""
    states = load_states()
    jobs = []
    for k, st in states.iterrows():
        state, p, cfg = rebuild(st)
        for ver, order in (("perm021", [0, 2, 1]), ("perm102", [1, 0, 2])):
            sysm, text, tools, dm = render(state, p, cfg, "split", order=order)
            jobs.append((dict(state=k, run=st["run"], seed=st["seed"], iteration=st["iteration"], version=ver,
                              shown_order="".join(map(str, order)), logged_n_ivr=st["logged_n_ivr"]), sysm, text, tools, dm))
    _run(jobs, HERE / "split_order2.csv", "split", workers)


def run_edit(workers=6, n=10):
    states = load_states()
    pick = states.iloc[np.linspace(0, len(states) - 1, n).round().astype(int)]
    rng = np.random.default_rng(7)
    jobs = []
    for k, st in pick.iterrows():
        state, p, cfg = rebuild(st)
        for edit in ("A", "B"):
            for mode in ("split", "menu"):
                order = list(rng.permutation(3)) if mode == "split" else None
                sysm, text, tools, dm = render(state, p, cfg, mode, order=order, edit=edit)
                jobs.append((dict(state=k, iteration=st["iteration"], edit=edit, mode=mode,
                                  shown_order="".join(map(str, order)) if order else "012",
                                  ehvi=";".join(f"{o.hypervolume_improvement:.4g}" for o in state.allocation_options.options),
                                  nlpd=";".join(f"{v:.4g}" for v in dm._option_nlpd.values())), sysm, text, tools, dm))
        print("built state", k, flush=True)
    _run(jobs, HERE / "split_edit.csv", None, workers)


def _run(jobs, out, mode, workers):
    load_dotenv(MAIN / ".env")
    print(len(jobs), "calls", flush=True)

    def one(job):
        meta, sysm, text, tools, dm = job
        args, err = call(sysm, text, tools)
        k, custom = n_ivr(args, dm, meta.get("mode", mode))
        return {**meta, "n_ivr": k, "custom": custom, "error": err, "prompt_chars": len(text),
                "rationale": (args or {}).get("rationale", "")[:400]}
    with ThreadPoolExecutor(workers) as ex:
        pd.DataFrame(list(ex.map(one, jobs))).to_csv(out, index=False)


def analyze():
    from scipy.stats import chisquare
    d = pd.read_csv(HERE / "split_order.csv")
    print("order test: errors", int(d.error.notna().sum()), "| custom", int(d.custom.sum()), "| mean prompt chars", int(d.prompt_chars.mean()))
    print(pd.crosstab(d.version, d.n_ivr.fillna(-1).astype(int)))
    w = d.pivot(index="state", columns="version", values="n_ivr")
    for v in ("rot0_repeat", "rot1", "rot2"):
        ok = w[["rot0", v]].dropna()
        print(f"n_ivr differs from rot0 under {v}: {int((ok.rot0 != ok[v]).sum())}/{len(ok)}")
    pairs = [("rot0", "rot1"), ("rot0", "rot2"), ("rot1", "rot2")]
    dis = np.mean([(w[a] != w[b]).mean() for a, b in pairs])
    print(f"mean disagreement between rotations {dis:.3f} vs repeat {(w.rot0 != w.rot0_repeat).mean():.3f}")
    r = d[d.version != "rot0_repeat"].dropna(subset=["n_ivr"])
    r = r[~r.custom.astype(bool)]
    pos = [str(o).zfill(3).index(str(int(k))) for o, k in zip(r.shown_order, r.n_ivr)]
    cnt = np.bincount(pos, minlength=3)
    print("row position picked over rotated calls (top, middle, bottom):", cnt.tolist(), "chi-square p", round(chisquare(cnt).pvalue, 3))
    e = HERE / "split_edit.csv"
    if e.exists():
        e = pd.read_csv(e)
        print("\nedit test: errors", int(e.error.notna().sum()))
        print(pd.crosstab([e["mode"], e.edit], e.n_ivr.fillna(-1).astype(int)))
        e["dominant"] = np.where(e.edit == "A", 0, 2)
        print((e.assign(hit=e.n_ivr == e.dominant).groupby(["mode", "edit"]).hit.agg(["sum", "count"])))


if __name__ == "__main__":
    {"selfcheck": selfcheck, "order": run_order, "order2": run_order2, "edit": run_edit, "analyze": analyze}[sys.argv[1]]()
