"""What drives Agentic-RA's commits in the saved runs, and how long its prompts are.

Reads (read-only) the saved agent logs in the main repo:
  results/{dev_agent,dev_agent_full,dev_agent_v2,dev_agent_v3,council_e2_smoke,council_e1}/*/seed_*/Agentic-RA/agent_logs
Writes docs/agent_redesign/decisions.csv (one row per decision, with state numbers parsed from the trip-1 prompt)
and docs/agent_redesign/prompt_sections.csv, and prints the tables quoted in diagnosis.md.

Run from the worktree root:
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/src ../resource-allocation/.venv/bin/python docs/agent_redesign/diagnose_logs.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tiktoken
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
MAIN = HERE.parents[2] / "resource-allocation"
RUNS = {"dev_agent": "v1", "dev_agent_full": "v1", "dev_agent_v2": "v2", "dev_agent_v3": "v3",
        "council_e2_smoke": "council_facts", "council_e1": "council_facts"}
SECTIONS = ["CAMPAIGN STATE", "HISTORY", "REALIZED SO FAR", "PREPARED OPTIONS", "CANDIDATE SHORTLISTS",
            "WORKING DIRECTORY FILES", "YOUR NOTE FROM LAST ITERATION"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
ENC = tiktoken.get_encoding("o200k_base")  # the router's model tokenizer is not public; o200k is the nearest public one


def num(pat, text, cast=float, default=np.nan):
    m = re.search(pat, text)
    return cast(m.group(1)) if m else default


def sections(prompt):
    """Characters per prompt section; a section runs from its header line to the next header."""
    pos = sorted((prompt.find("\n" + s) + 1, s) for s in SECTIONS if ("\n" + s) in prompt)
    out = {"header": pos[0][0] if pos else len(prompt)}
    for (a, s), (b, _) in zip(pos, pos[1:] + [(len(prompt), None)]):
        out[s] = b - a
    return out


def parse(prompt):
    opts = re.findall(r"Option (\d): (\d) qEHVI \+ (\d) IVR \| EHVI (\S+) .*?\| var\. reduction (\S+)", prompt)
    f = {"evals_left": num(r"Evaluations left: (\d+)", prompt, int),
         "hv_change_pct": num(r"change last iteration \S+ \((\S+)%\)", prompt),
         "mean_std": np.mean([float(x) for x in re.search(r"Mean GP std over the pool, per objective[^:]*: ([\d., ]+)", prompt).group(1).split(", ")]),
         "note_blank": "YOUR NOTE FROM LAST ITERATION\n(none)" in prompt}
    for i, ne, ni, ehvi, vr in opts:
        f[f"ehvi_{ni}ivr"] = float(ehvi) if ehvi != "n/a" else np.nan
        f[f"vr_{ni}ivr"] = float(vr) if vr != "n/a" else np.nan
        f[f"row_{i}_n_ivr"] = int(ni)
    hist = re.findall(r"(?m)^\d+ \| \d \| \d \| .* \| (\S+)$", prompt)
    f["last_surprise"] = float(hist[-1]) if hist and hist[-1] != "n/a" else np.nan
    note = prompt.split("YOUR NOTE FROM LAST ITERATION\n", 1)[-1].split("\n\nDecide", 1)[0]
    f["note_says_mixed"] = bool(re.search(r"1 ?qEHVI ?\+ ?1 ?IVR|1\+1|mixed", note, re.I))
    return f


def load():
    rows, secs = [], []
    for run, ver in RUNS.items():
        for d in sorted((MAIN / "results" / run).glob("*/seed_*/Agentic-RA/agent_logs")):
            trace = pd.read_csv(d / "agent_trace.csv").set_index("iteration")
            seed, problem = int(d.parents[1].name.split("_")[1]), d.parents[2].name
            for line in (d / "agent_calls.jsonl").open():
                r = json.loads(line)
                if r["trip"] != 1 or not r.get("prompt"):
                    continue
                it, p = r["iteration"], r["prompt"]
                t = trace.loc[it]
                custom = isinstance(t["left_menu"], str) and t["left_menu"] != ""
                rows.append(dict(run=run, prompt_version=ver, problem=problem, seed=seed, iteration=it,
                                 n_ivr=int(t["n_explore"]), custom=custom, trips_tools=t["tools"],
                                 prompt_chars=len(p), prompt_tokens_o200k=len(ENC.encode(p)),
                                 trip1_prompt_tokens_router=r["usage"]["prompt_tokens"],
                                 decision_prompt_tokens_router=int(t["prompt_tokens"]), **parse(p)))
                secs.append(dict(run=run, seed=seed, iteration=it, **sections(p)))
    df = pd.DataFrame(rows).sort_values(["run", "seed", "iteration"])
    df["prev_n_ivr"] = df.groupby(["run", "seed"])["n_ivr"].shift(1)
    df["evals_frac"] = df["evals_left"] / df.groupby(["run", "seed"])["evals_left"].transform("max")
    # scale-free option numbers: what moving 2+0 -> 1+1 (and -> 0+2) multiplies variance reduction and EHVI by
    df["vr_gain_1ivr"] = np.log(df["vr_1ivr"] / df["vr_0ivr"])
    df["ehvi_loss_1ivr"] = np.log(df["ehvi_0ivr"] / df["ehvi_1ivr"])
    df["vr_gain_2ivr"] = np.log(df["vr_2ivr"] / df["vr_0ivr"])
    return df, pd.DataFrame(secs)


def cv_accuracy(df, cols):
    """Leave-one-campaign-out accuracy of a logistic fit of P(batch has >=1 IVR point) on `cols`."""
    d = df.dropna(subset=cols)
    y = (d["n_ivr"] > 0).to_numpy()
    groups = d["run"] + "/" + d["seed"].astype(str)
    hits = []
    for g in groups.unique():
        tr, te = groups != g, groups == g
        if len(set(y[tr.to_numpy()])) < 2:
            continue
        sc = StandardScaler().fit(d.loc[tr, cols])
        m = LogisticRegression().fit(sc.transform(d.loc[tr, cols]), y[tr.to_numpy()])
        hits += list(m.predict(sc.transform(d.loc[te, cols])) == y[te.to_numpy()])
    return np.mean(hits), len(d)


def main():
    df, secs = load()
    df.to_csv(HERE / "decisions.csv", index=False)
    secs.to_csv(HERE / "prompt_sections.csv", index=False)

    print("== commits by row (in every saved run, row i is the option with i IVR points) and custom batches")
    tab = df.assign(row=np.where(df.custom, "custom", df.n_ivr.astype(str)))
    print(pd.crosstab(tab.prompt_version, tab.row, margins=True))
    print("custom batches by n_ivr:", tab[tab.custom].n_ivr.value_counts().to_dict())
    print("rows ever presented in an order other than 0,1,2 IVR:",
          int(((df.row_0_n_ivr != 0) | (df.row_1_n_ivr != 1) | (df.row_2_n_ivr != 2)).sum()))

    print("\n== same choice as the previous iteration (n_ivr)")
    d = df.dropna(subset=["prev_n_ivr"])
    print(d.groupby("prompt_version").apply(lambda g: (g.n_ivr == g.prev_n_ivr).mean()).round(3).to_dict(),
          "pooled", round((d.n_ivr == d.prev_n_ivr).mean(), 3))
    print("1+1 when the last note mentions a mixed batch:", d[d.note_says_mixed].n_ivr.eq(1).mean().round(3),
          "n", int(d.note_says_mixed.sum()), "| otherwise:", d[~d.note_says_mixed].n_ivr.eq(1).mean().round(3),
          "n", int((~d.note_says_mixed).sum()))

    print("\n== P(>=1 IVR point) by evaluations-left fraction, per prompt version")
    df["clock_bin"] = pd.cut(df.evals_frac, [0, .25, .5, .75, 1.01], labels=["0-25%", "25-50%", "50-75%", "75-100%"])
    print(df.pivot_table(index="prompt_version", columns="clock_bin", values="n_ivr",
                         aggfunc=lambda s: round((s > 0).mean(), 2), observed=False))

    print("\n== leave-one-campaign-out accuracy predicting P(>=1 IVR), with base rate")
    feats = {"clock (evals_frac, iteration)": ["evals_frac", "iteration"],
             "previous choice": ["prev_n_ivr"],
             "option numbers (vr_gain_1ivr, ehvi_loss_1ivr, vr_gain_2ivr)": ["vr_gain_1ivr", "ehvi_loss_1ivr", "vr_gain_2ivr"],
             "GP state (mean_std, last_surprise, hv_change_pct)": ["mean_std", "last_surprise", "hv_change_pct"],
             "all of the above": ["evals_frac", "iteration", "prev_n_ivr", "vr_gain_1ivr", "ehvi_loss_1ivr",
                                  "vr_gain_2ivr", "mean_std", "last_surprise", "hv_change_pct"]}
    out = []
    for ver, g in [("all", df)] + list(df.groupby("prompt_version")):
        base = max((g.n_ivr > 0).mean(), 1 - (g.n_ivr > 0).mean())
        for name, cols in feats.items():
            acc, n = cv_accuracy(g, cols)
            out.append(dict(prompt_version=ver, features=name, accuracy=round(acc, 3), base_rate=round(base, 3), n=n))
    print(pd.DataFrame(out).pivot(index="features", columns="prompt_version", values="accuracy"))
    print("base rates:", {k: round(max((g.n_ivr > 0).mean(), (g.n_ivr == 0).mean()), 3) for k, g in df.groupby("prompt_version")})

    print("\n== council_facts runs: median state numbers by committed n_ivr (iteration and evals_frac are collinear,"
          " so no joint coefficients are reported)")
    g = df[df.prompt_version == "council_facts"]
    print(g.groupby("n_ivr")[["iteration", "evals_frac", "vr_gain_1ivr", "ehvi_loss_1ivr", "mean_std", "last_surprise"]]
          .median().round(3).assign(n=g.n_ivr.value_counts()))

    print("\n== prompt length (trip 1 user message)")
    print(df.groupby("prompt_version")[["prompt_chars", "prompt_tokens_o200k", "trip1_prompt_tokens_router",
                                         "decision_prompt_tokens_router"]].describe().loc[:, (slice(None), ["mean", "min", "max"])].round(0))
    e1 = df[df.run == "council_e1"]
    print("council_e1 by iteration (chars):", e1.groupby("iteration").prompt_chars.mean().round(0).iloc[[0, 4, 9, 14, 19, 24]].to_dict())
    s = secs.merge(df[["run", "seed", "iteration", "prompt_version", "prompt_chars"]], on=["run", "seed", "iteration"])
    cols = ["header"] + SECTIONS
    share = s.groupby("prompt_version")[cols].sum().div(s.groupby("prompt_version").prompt_chars.sum(), axis=0)
    print("section share of characters:\n", (100 * share).round(1))
    print("council_e1 mean chars per section:", s[s.run == "council_e1"][cols].mean().round(0).to_dict())


if __name__ == "__main__":
    main()
