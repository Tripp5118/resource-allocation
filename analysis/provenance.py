"""One row per final run: where its data is, the command that produced it, the task list that held that command,
when it ran, and a hash of its evaluations file. Output: paper/provenance/runs.csv and a per-folder summary printed.
Purpose: any number in the paper can be traced from its figure to the exact runs behind it (paper/nervous_system.md).
    .venv/bin/python analysis/provenance.py"""
import csv, hashlib, json, re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STOCK = REPO.parent / "resource-allocation-stock"
AGENT = REPO.parent / "resource-allocation-agent"
# result folder -> (label used in the paper plan, extra run_campaign flags if no task list line is found)
SETS = {
    REPO / "results/v4": "",
    REPO / "results/v4_controls": "",
    REPO / "results/burst22": "",
    REPO / "results/v4_agent_opus": "--explore-acq varred --agent-mode split",
    REPO / "results/stock_1.0_opus": "--stock-level 1.0 --explore-acq varred --agent-mode split",
    REPO / "results/stock_1.25_opus": "--stock-level 1.25 --explore-acq varred --agent-mode split",
    STOCK / "results/stock_1.0": "--stock-level 1.0 --explore-acq varred",
    STOCK / "results/stock_1.25": "--stock-level 1.25 --explore-acq varred",
}
# every task list anywhere: "<experiment> <seed> <strategy> <output dir> [flags]"
tasks = {}
for root in (REPO, STOCK, AGENT):
    for f in (root / "hpc").rglob("*.txt"):
        for n, line in enumerate(f.read_text(errors="ignore").splitlines(), 1):
            p = line.split()
            if len(p) >= 4 and p[1].isdigit():
                tasks.setdefault((p[0], p[1], p[2], Path(p[3]).name), []).append((f"{f.relative_to(REPO.parent)}:{n}", " ".join(p[4:])))

rows = []
for d, default_flags in SETS.items():
    for ev in sorted(d.glob("*/seed_*/*/*_evaluations.csv")):
        strat, seed, prob = ev.parent.name, ev.parent.parent.name[5:], ev.parent.parent.parent.name
        if "failed" in strat:
            continue
        meta = next(iter(ev.parent.glob("*_metadata.json")), None)
        m = json.loads(meta.read_text()) if meta else {}
        hit = tasks.get((prob, seed, strat, d.name), [])
        flags = hit[0][1] if hit else default_flags
        model = ""
        prov = ev.parent / "agent_logs/llm_provider.jsonl"
        if prov.exists():
            model = ",".join(sorted(set(re.findall(r'"answered_by": "([^"]+)"', prov.read_text()))))
        rows.append(dict(
            result_set=str(d.relative_to(REPO.parent)), problem=prob, seed=seed, strategy=strat,
            command=f"python -m resource_allocation.experiments.run_campaign --experiment {prob} --seeds {seed} "
                    f"--strategies {strat} --output-dir results/{d.name} {flags}".strip(),
            task_list=";".join(h[0] for h in hit) or "NOT FOUND", status=m.get("status", ""),
            iterations=m.get("iterations_completed", ""), started=m.get("start_time", "")[:19], ended=m.get("end_time", "")[:19],
            llm_model=model, n_rows=sum(1 for _ in open(ev)) - 1,
            sha256_evaluations=hashlib.sha256(ev.read_bytes()).hexdigest()[:16], evaluations_file=str(ev.relative_to(REPO.parent))))
out = REPO / "paper/provenance/runs.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} runs -> {out.relative_to(REPO)}")
import collections
g = collections.defaultdict(list)
for r in rows:
    g[r["result_set"]].append(r)
for k, v in g.items():
    nf = sum(r["task_list"] == "NOT FOUND" for r in v)
    st = collections.Counter(r["status"] for r in v)
    print(f"{k}: {len(v)} runs, {len(set(r['strategy'] for r in v))} strategies, task line missing for {nf}, "
          f"status {dict(st)}, started {min(r['started'] for r in v)} to {max(r['started'] for r in v)}, "
          f"rows per run {min(r['n_rows'] for r in v)}-{max(r['n_rows'] for r in v)}")
