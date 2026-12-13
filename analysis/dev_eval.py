"""Development-seed readout: one strategy directory against the references on the same seed.
Usage: python analysis/dev_eval.py <problem> <seed> <strategy_dir> [<strategy_dir> ...]"""

import collections
import csv
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
REFS = ["Agentic-RA_v2", "Fixed-Mixed", "Random", "JES-only", "Rule-Based", "qEHVI"]


def metrics(d: Path) -> dict:
    csvs = list(d.glob("*_convergence.csv"))
    if not csvs:
        return {}
    c = pd.read_csv(csvs[0])
    c = c[c.iteration > 0]
    return dict(HV=c.metric_hv_ratio.iloc[-1], meanHV=c.metric_hv_ratio.mean(),
                NLPD=c[["metric_nlpd_obj0", "metric_nlpd_obj1"]].mean(axis=1).iloc[-1],
                cov90=c[["metric_cov90_obj0", "metric_cov90_obj1"]].mean(axis=1).iloc[-1],
                cumMI=c.information_gain.fillna(0).sum(), JES=c.selected_n_exp.sum())


def main(problem, seed, targets):
    base = REPO / "results/_dev" / problem / f"seed_{seed}"
    print(f"{problem} seed {seed}\n{'strategy':16s} {'HV':>6s} {'meanHV':>7s} {'NLPD':>7s} {'cov90':>6s} {'cumMI':>6s} {'JES':>4s}")
    for name in targets + REFS:
        m = metrics(base / name)
        if m:
            print(f"{name:16s} {m['HV']:6.3f} {m['meanHV']:7.3f} {m['NLPD']:7.3f} {m['cov90']:6.3f} {m['cumMI']:6.1f} {m['JES']:4.0f}")
    for name in targets:
        logs = base / name / "agent_logs"
        if not (logs / "agent_trace.csv").exists():
            continue
        rows = list(csv.DictReader(open(logs / "agent_trace.csv")))
        print(f"\n{name} alloc: " + " ".join(f"{r['n_exploit']}{r['n_explore']}{'*' if r['left_menu'] else ''}" for r in rows))
        tools = [json.loads(l) for l in open(logs / "agent_tools.jsonl")] if (logs / "agent_tools.jsonl").exists() else []
        calls = [json.loads(l) for l in open(logs / "agent_calls.jsonl")]
        print("tools:", dict(collections.Counter(t["tool"] for t in tools)),
              "| tokens", sum(c["usage"]["prompt_tokens"] + c["usage"]["completion_tokens"] for c in calls),
              "| fallbacks", sum(r["fallback"] == "True" for r in rows))
        for t in tools:
            if t["tool"] == "set_plan":
                a = json.loads(t["arguments"])
                print(f"  plan @ iter {t['iteration']}: {a.get('explore_batches')} whole exploratory batches, mixed through {a.get('mixed_through')} "
                      f"| reason: {str(a.get('reason'))[:120]}")
        for r in rows:
            if r["reason_code"] in ("event_response", "endgame") or r["n_explore"] == "2" or r["left_menu"]:
                print(f"  iter {r['iteration']:>2} {r['n_exploit']}/{r['n_explore']} [{r['reason_code']}] {r['rationale'][:140]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
