"""Supplementary tables of the revised manuscript, written as LaTeX from the numbers files.

    .venv/bin/python analysis/paper_tables.py

Output in paper/drafts/supp/: tab_steps.tex (paired change between neighbouring balances), tab_adaptive.tex (each
strategy that reads the campaign state against the fixed balances), tab_peaks.tex (peaks of the synthetic problem
evaluated), tab_search.tex (largest correlation found by the search and the shuffled level), tab_detection.tex
(smallest planted effect recovered). Values are a mean paired difference with its standard error over seeds."""
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "paper/drafts/supp"
S = {"qEHVI": "exploitation only", "IVR-only": "exploration only", "Fixed-Mixed": "exploration-first schedule",
     "Exploit-First": "exploitation-first schedule", "Seq-22": "initial-exploration schedule", "Rule-Based": "rule-based strategy",
     "Rule-Based-replay": "rule-based strategy replayed from another seed", "GP-Hedge": "GP-Hedge", "Agentic-RA": "LLM agent",
     "JES-only": "joint entropy search only", **{f"Random-{p}pct-IVR": f"random allocation at {p}\\%" for p in (12, 25, 50, 75)}}
P = {"Magnets-MAIN": ("Fe-Co-Ni", "none"), "Magnets-BUDGET": ("Fe-Co-Ni", "budget cut"), "Magnets-DUAL": ("Fe-Co-Ni", "budget and time cut"),
     "MP-D_MAIN": ("refractory alloy", "none"), "MP-D_BUDGET": ("refractory alloy", "budget cut"),
     "MP-D_DUAL": ("refractory alloy", "budget and time cut"), "SYN-PEAKS_MAIN": ("synthetic", "none")}


def table(name, label, caption, cols, rows, align=None):
    body = " \\\\\n".join(" & ".join(str(c) for c in r) for r in rows)
    (OUT / name).write_text(f"\\begin{{longtable}}{{{align or 'l' * len(cols)}}}\n\\caption{{{caption}}}\\label{{{label}}}\\\\\n\\hline\n"
                            + " & ".join(cols) + " \\\\\n\\hline\n\\endhead\n" + body + " \\\\\n\\hline\n\\end{longtable}\n")
    print(f"{name}: {len(rows)} rows")


pm = lambda d, t, nd=3: f"${d:+.{nd}f} \\pm {abs(d / t) if t else 0:.{nd}f}$"
pmd = lambda d, t: pm(d, t) + ("$^{*}$" if abs(t) >= 2 else "")      # an asterisk marks a distinguishable difference

# paired steps between neighbouring balances
txt = (REPO / "figures/v4/storyline_checks.txt").read_text().split("## 2.")[0]
rows, prob = {}, None
for line in txt.splitlines():
    if line.startswith("###"):
        prob = P[line[4:].strip()][0]
    m = re.match(r"\s+(HV|NLPD)\s+(\S+) -> (\S+): ([-+][\d.]+) \+- ([\d.]+)", line)
    if m:
        lab = lambda s: "0\\%" if s == "qEHVI" else "100\\%" if s == "IVR-only" else re.search(r"\d+", s).group(0) + "\\%"
        rows.setdefault((prob, f"{lab(m.group(2))} to {lab(m.group(3))}"), {})[m.group(1)] = f"${m.group(4)} \\pm {m.group(5)}$"
table("tab_steps.tex", "tab:steps",
      "Change in final hypervolume and in NLPD between neighbouring balances, as the mean over 25 seeds of the paired difference with its standard error. "
      "A balance is given as its percentage of exploration.",
      ["Problem", "Change of balance", "Final hypervolume", "NLPD (nats)"], [(k[0], k[1], v["HV"], v["NLPD"]) for k, v in rows.items()])

# adaptive strategies against fixed balances
a = pd.read_csv(REPO / "figures/v4/adaptive_table.csv", dtype={"level": str})
FB = {"qEHVI": 0, "Random-12pct-IVR": .125, "Random-25pct-IVR": .25, "Random-50pct-IVR": .5}
a = a[a.against.isin(FB)].assign(gap=lambda x: (x["share"] - x.against.map(FB)).abs())
a = a.loc[a.groupby(["level", "problem", "strategy"]).gap.idxmin()]        # the fixed balance nearest the strategy's own
rows = []
for _, r in a.iterrows():
    prob, con = P[r.problem]
    con = con if r.level == "none" else f"stock limit, level {r.level}"
    rows.append((prob, con, S[r.strategy], f"{100 * r['share']:.0f}\\%", S[r.against], pmd(r.HV_diff, r.HV_t), pmd(r.NLPD_diff, r.NLPD_t), pmd(r.speed_diff, r.speed_t)))
table("tab_adaptive.tex", "tab:adaptive-full",
      "Each strategy that chooses the division of a batch from the campaign state, compared with the fixed balance nearest its own, "
      "for every problem and constraint. Each value is the mean over 25 seeds of the paired difference, strategy minus comparison, "
      "with its standard error. The fourth column is the percentage of exploration the strategy chose. An asterisk marks a distinguishable difference, "
      "one larger than two of its standard errors before rounding.",
      ["Problem", "Constraint", "Strategy", "Expl.", "Compared with", "Final hypervolume", "NLPD (nats)", "Mean hypervolume"], rows,
      "p{1.4cm}p{1.8cm}p{2.2cm}lp{2.6cm}lll")

# peaks evaluated
pk = (REPO / "figures/v4/peaks_found.txt").read_text()
rows = [(S[m.group(1)], m.group(3), m.group(4), m.group(5)) for m in
        re.finditer(r"^(\S+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+[\d.]+$", pk, re.M)]
table("tab_peaks.tex", "tab:peaks",
      "Peaks of the synthetic problem evaluated in a campaign, as means over 25 seeds. The problem has three peaks. A peak counts as evaluated when a "
      "measured composition lies on its centre or on a neighbouring composition of the composition grid.",
      ["Strategy", "Peaks evaluated per run", "Fraction of runs with a peak", "Peaks evaluated in the first two iterations"], rows)

# search: largest correlation and shuffled level
st = pd.read_csv(REPO / "figures/testbed/secondary/search_targets.csv").set_index("target")
H = [("1step", "next batch"), ("br2", "2 batches"), ("br4", "4 batches"), ("br9", "9 batches"), ("brend", "end of campaign")]
O = [("HV", "hypervolume"), ("NLPD", "NLPD"), ("COV", "coverage")]
rows = []
for o, on in O:
    for h, hn in H:
        r = st.loc[f"{h}_{o}_d10"]
        rows.append((on, hn, *(f"{r['max' + g]:.2f} / {r['f' + g]:.2f}" for g in "ABC"), f"{int(r.n_pass):,}".replace(",", "{,}")))
table("tab_search.tex", "tab:search",
      "Search for features of the campaign state that predict the effect of giving one point of a batch to exploration. For each outcome and each number "
      "of batches after the decision, the largest rank correlation of any candidate with the effect and the shuffled level, in each of the three groups "
      "of problems, and the number of candidates that pass in all three.",
      ["Outcome", "After", "Generated, first half", "Generated, second half", "Named problems", "Candidates passing"], rows)

# planted effects
pl = pd.read_csv(REPO / "figures/testbed/secondary/search_plants.csv")
rows = []
for (form, target), g in pl.groupby(["form", "target"], sort=False):
    ok = g[g.recovered]
    o = dict(O)[target.split("_")[1]]
    h = dict(H)[target.split("_")[0]]
    rows.append((form.split()[0], o, h, f"{ok.c.min():g}" if len(ok) else "not recovered", f"{ok['size'].min():.4f}" if len(ok) else ""))
table("tab_detection.tex", "tab:detection",
      "Smallest planted effect the search recovers. An effect of known size, in standard deviations of the effect within a problem, is added to the data and "
      "tied to one feature, and the search is run unchanged. The last column is the same size in the units of the outcome.",
      ["Form of the feature", "Outcome", "After", "Smallest size recovered (s.d.)", "In outcome units"], rows)

# every strategy, no constraint: final hypervolume, NLPD over the test set, NLPD at the true Pareto front, coverage
fm = pd.concat([pd.read_csv(REPO / f"results/{r}/final_metrics.csv") for r in ["v4", "v4_controls", "burst22", "v4_agent_opus"]])
fm = fm[fm.strategy.isin(S) & fm.problem.str.endswith("MAIN")].drop_duplicates(["problem", "strategy", "seed"])
g = fm.groupby(["problem", "strategy"])[["HV", "NLPD", "front_NLPD", "cov90"]]
m, e = g.mean(), g.sem()
order = list(S)
rows = [(P[p][0], S[s], *(f"${m.loc[(p, s), c]:.3f} \\pm {e.loc[(p, s), c]:.3f}$" for c in ["HV", "NLPD", "front_NLPD", "cov90"]))
        for p in ["Magnets-MAIN", "MP-D_MAIN", "SYN-PEAKS_MAIN"] for s in sorted(m.loc[p].index, key=order.index)]
table("tab_outcomes.tex", "tab:outcomes-full",
      "Outcomes of every strategy without a constraint, as the mean over 25 seeds with its standard error. NLPD at the Pareto front is the NLPD of the final "
      "model over the compositions of the Pareto front of the full design space. Joint entropy search used alone is an information-based acquisition function "
      "included for comparison.",
      ["Problem", "Strategy", "Final hypervolume", "NLPD (nats)", "NLPD at the Pareto front", "Coverage of the 90\\% interval"], rows, "p{1.6cm}p{4.2cm}llll")
m.round(6).to_csv(REPO / "figures/v4/outcomes_table.csv")
