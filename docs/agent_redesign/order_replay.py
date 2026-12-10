"""Does the committed content (number of IVR points) change when only the order or numbering of the option rows changes?

25 saved trip-1 prompts run under prompts/council_facts.md (results/council_e1, Magnets-BUDGET, and
results/council_e2_smoke, SYN-HARD_BUDGET; 20 logged 1+1 commits, 4 per 5-iteration bin, and 5 logged
2+0 or 0+2 commits), each re-sent once per arm with commit forced on the
first round trip (no score_batch or run_python). The note from the last iteration is left as logged.

Arms (rows shown are always the three logged option blocks; only order and "Option k" numbers change):
  orig          as logged: rows 2+0, 1+1, 0+2 numbered 0, 1, 2
  orig_repeat   the same prompt again: how often the choice changes with nothing changed (sampling noise)
  perm_keep     rows shown in a rotated order (0+2,2+0,1+1 or 1+1,0+2,2+0), each keeping its logged number
  perm_renumber the same rotated order, numbered 0,1,2 top to bottom
  renumber_only logged order, numbers reversed (2+0 is "Option 2", 0+2 is "Option 0")
5 x 25 = 125 calls; a hard stop at 150 attempts including retries.

Run from the worktree root:
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/src ../resource-allocation/.venv/bin/python docs/agent_redesign/order_replay.py [--analyze]
Writes docs/agent_redesign/order_replay.csv.
"""
import argparse
import itertools
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
MAIN = HERE.parents[2] / "resource-allocation"
OUT = HERE / "order_replay.csv"
ARMS = ("orig", "orig_repeat", "perm_keep", "perm_renumber", "renumber_only")
ROTATIONS = ([2, 0, 1], [1, 2, 0])  # both move every row, so the 1+1 block is never in the middle
MAX_ATTEMPTS = 150
_attempts = itertools.count(1)
_lock = threading.Lock()


def option_blocks(prompt):
    head, rest = prompt.split("PREPARED OPTIONS (commit with option_index)\n", 1)
    opts, tail = rest.split("\n\nCANDIDATE SHORTLISTS", 1)
    blocks = [b.rstrip("\n") + "\n" for b in re.split(r"(?m)^(?=Option \d:)", opts) if b.strip()]
    assert len(blocks) == 3 and all(b.startswith(f"Option {i}:") for i, b in enumerate(blocks))
    return head, blocks, tail


def render(prompt, order, labels):
    """order: logged block indices top to bottom; labels: the number printed on each shown row."""
    head, blocks, tail = option_blocks(prompt)
    shown = "".join(re.sub(r"^Option \d:", f"Option {lab}:", blocks[i]) for i, lab in zip(order, labels))
    return head + "PREPARED OPTIONS (commit with option_index)\n" + shown.rstrip("\n") + "\n\nCANDIDATE SHORTLISTS" + tail


def arm_view(arm, prompt, rot):
    """Returns the prompt text and a map printed-number -> logged block index (= its number of IVR points)."""
    if arm in ("orig", "orig_repeat"):
        order, labels = [0, 1, 2], [0, 1, 2]
    elif arm == "perm_keep":
        order, labels = rot, rot
    elif arm == "perm_renumber":
        order, labels = rot, [0, 1, 2]
    else:  # renumber_only
        order, labels = [0, 1, 2], [2, 1, 0]
    return render(prompt, order, labels), dict(zip(labels, order)), order


def load_states():
    """25 of the 200 council_facts decisions, fixed seed: see the comment below."""
    rows = []
    for run in ("council_e1", "council_e2_smoke"):
        for d in sorted((MAIN / "results" / run).glob("*/seed_*/Agentic-RA/agent_logs")):
            trace = pd.read_csv(d / "agent_trace.csv").set_index("iteration")
            for line in (d / "agent_calls.jsonl").open():
                r = json.loads(line)
                if r["trip"] == 1 and r.get("prompt"):
                    rows.append(dict(run=run, problem=d.parents[2].name, seed=int(d.parents[1].name.split("_")[1]),
                                     iteration=r["iteration"], prompt=r["prompt"],
                                     logged_n_ivr=int(trace.loc[r["iteration"], "n_explore"])))
    df = pd.DataFrame(rows)
    df["bin"] = (df.iteration - 1) // 5
    rng = np.random.default_rng(20261209)
    # 4 per iteration bin among logged 1-IVR commits (the common case), plus 5 logged 0- or 2-IVR commits spread over
    # iterations (only 24 of 200 exist; drawn at random they would give about one state)
    mixed, other = df[df.logged_n_ivr == 1], df[df.logged_n_ivr != 1].sort_values("iteration")
    pick = pd.concat([g.iloc[rng.choice(len(g), 4, replace=False)] for _, g in mixed.groupby("bin")]
                     + [other.iloc[np.linspace(0, len(other) - 1, 5).round().astype(int)]])
    return pick.reset_index(drop=True)


def system_prompt(problem):
    from resource_allocation.experiments.config import EXPERIMENTS
    cfg = EXPERIMENTS[problem]
    # the prompt file as the council runs used it (the worktree copy has since gained a stocks line)
    return (MAIN / "prompts/council_facts.md").read_text() + \
        f"\n\nProblem: {cfg['problem_description']}\nObjectives: {', '.join(cfg['objective_names'])}"


def one(job):
    from resource_allocation import llm_client
    from resource_allocation.agent_policy import FORCED_COMMIT, TOOLS
    k, arm, st, system = job
    rot = ROTATIONS[k % 2]
    text, label_to_block, order = arm_view(arm, st["prompt"], rot)
    top_q = [int(x) for x in re.findall(r"id (\d+):", re.search(r"top by qEHVI:\n((?:    id .*\n)+)", text).group(1))]
    out = dict(state=k, run=st["run"], seed=st["seed"], iteration=st["iteration"], arm=arm,
               shown_order="".join(map(str, order)), logged_n_ivr=st["logged_n_ivr"], option_index=None,
               n_ivr=None, custom=False, middle_n_ivr=order[1], rationale="", error="")
    for _ in range(3):
        with _lock:
            if next(_attempts) > MAX_ATTEMPTS:
                out["error"] = "attempt cap reached"
                return out
        try:
            client = llm_client.from_env()
            resp = client.create(messages=[{"role": "system", "content": system}, {"role": "user", "content": text}],
                                 tools=TOOLS, tool_choice=FORCED_COMMIT)
            for c in resp.choices[0].message.tool_calls or []:
                if c.function.name == "commit":
                    a = json.loads(c.function.arguments)
                    if a.get("option_index") is not None:
                        out["option_index"] = int(a["option_index"])
                        out["n_ivr"] = label_to_block.get(out["option_index"])
                    elif a.get("point_ids"):
                        out["custom"] = True
                        out["n_ivr"] = sum(int(i) not in top_q for i in a["point_ids"])
                    out["rationale"] = (a.get("rationale") or "")[:400]
            out["error"] = ""
            return out
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {str(e)[:150]}"
            time.sleep(5)
    return out


def run(workers):
    load_dotenv(MAIN / ".env")
    states = load_states()
    systems = {p: system_prompt(p) for p in states.problem.unique()}
    jobs = [(k, arm, st, systems[st["problem"]]) for k, st in states.iterrows() for arm in ARMS]
    print(f"{len(jobs)} calls", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, jobs))
    pd.DataFrame(res).to_csv(OUT, index=False)


def analyze():
    d = pd.read_csv(OUT)
    print("errors:", int(d.error.notna().sum()), "| custom commits:", int(d.custom.sum()))
    print("n_ivr counts per arm:\n", pd.crosstab(d.arm, d.n_ivr.fillna(-1).astype(int)))
    w = d.pivot(index="state", columns="arm", values="n_ivr")
    print("logged vs orig agreement:", round((d[d.arm == "orig"].set_index("state").n_ivr ==
                                              d[d.arm == "orig"].set_index("state").logged_n_ivr).mean(), 3))
    for arm in ARMS[1:]:
        ok = w[["orig", arm]].dropna()
        print(f"share of states whose n_ivr differs from orig under {arm}: {(ok.orig != ok[arm]).mean():.3f} "
              f"({int((ok.orig != ok[arm]).sum())}/{len(ok)})")
    # which displayed row was picked, for the arms where a row was picked
    rows = d.dropna(subset=["n_ivr"])
    rows = rows[~rows.custom]
    rows = rows.assign(row=[o.index(str(int(n))) for o, n in zip(rows.shown_order.astype(str).str.zfill(3), rows.n_ivr)])
    print("displayed row picked (0 top, 1 middle, 2 bottom):\n", pd.crosstab(rows.arm, rows.row))
    print("option_index printed number picked:\n", pd.crosstab(rows.arm, rows.option_index))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    analyze() if a.analyze else run(a.workers)
