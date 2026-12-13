"""Per-strategy means of the six post-campaign metrics (plus cumulative MI) on results/v3.

Writes figures/v3/summary.csv and prints one table per problem, magnets first.
"""

import glob
import re
import warnings
from pathlib import Path

import pandas as pd

warnings.simplefilter("ignore")
REPO = Path(__file__).resolve().parents[1]
ORDER = ["qEHVI", "Random-25pct-IVR", "Random-50pct-IVR", "Random-75pct-IVR", "IVR-only",
         "Fixed-Mixed", "Rule-Based", "GP-Hedge", "Agentic-RA"]
PROBLEMS = ["Magnets-MAIN", "Magnets-BUDGET", "Magnets-DUAL", "MP-D_MAIN", "MP-D_BUDGET", "MP-D_DUAL", "SYN-PEAKS_MAIN"]


def load(root="results/v3"):
    rows = []
    for f in glob.glob(str(REPO / root / "*/seed_*/*/*_convergence.csv")):
        d = pd.read_csv(f)

        def m(p):
            return d[[c for c in d.columns if re.fullmatch(p, c)]].mean(axis=1).iloc[-1]
        rows.append(dict(problem=f.split("/")[-4], seed=f.split("/")[-3], strategy=f.split("/")[-2],
                         hv=d.metric_hv_ratio.iloc[-1], recall=d.metric_pareto_recall.iloc[-1],
                         infhv=d.metric_inferred_hv_ratio.iloc[-1], front=m(r"metric_nlpd_front_obj\d"),
                         nlpd=m(r"metric_nlpd_obj\d"), cov90=m(r"metric_cov90_obj\d"),
                         mi=d.information_gain.fillna(0).sum(), ivr_share=d.selected_n_exp.fillna(0).sum() / (2 * (len(d) - 1))))
    return pd.DataFrame(rows)


def main():
    R = load()
    (REPO / "figures/v3").mkdir(exist_ok=True)
    R.to_csv(REPO / "figures/v3/per_run.csv", index=False)
    S = R.drop(columns="seed").groupby(["problem", "strategy"]).agg(["mean", "sem"])
    S.to_csv(REPO / "figures/v3/summary.csv")
    for p in PROBLEMS:
        if p not in R.problem.values:
            continue
        n = R[R.problem == p].groupby("strategy").size().min()
        print(f"\n{p}  (n={n} seeds; mean ± 1 s.e.)")
        print(f"  {'strategy':18s} {'HV':>13s} {'recall':>6s} {'infHV':>6s} {'frontNLPD':>13s} {'NLPD':>12s} {'cov90':>6s} {'cumMI':>6s} {'IVR%':>5s}")
        for s in ORDER:
            if (p, s) not in S.index:
                continue
            r = S.loc[(p, s)]
            print(f"  {s:18s} {r[('hv','mean')]:.3f}±{r[('hv','sem')]:.3f} {r[('recall','mean')]:6.3f} {r[('infhv','mean')]:6.3f} "
                  f"{r[('front','mean')]:7.2f}±{r[('front','sem')]:4.2f} {r[('nlpd','mean')]:6.2f}±{r[('nlpd','sem')]:4.2f} "
                  f"{r[('cov90','mean')]:6.3f} {r[('mi','mean')]:6.0f} {100*r[('ivr_share','mean')]:5.0f}")


if __name__ == "__main__":
    main()
