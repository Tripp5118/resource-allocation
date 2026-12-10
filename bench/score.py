"""Score a candidate allocator against the frozen baselines on benchmark draws (frozen 2026-12-10).

Per draw, from each run's logged convergence rows (iteration >= 1):
  final HV  = last row's HV ratio;  HV-AUC = mean HV ratio over all rows (rewards getting there early);
  NLPD      = last row's pool NLPD, averaged over the two objectives.
Frontier margin of the candidate on a draw, for X in {final HV, HV-AUC}:
  X(candidate) - max{ X(b) : baseline b with NLPD(b) <= NLPD(candidate) }
  (if no baseline is that accurate, the baseline with the lowest NLPD is used).
So the candidate scores > 0 only if no baseline gets as much hypervolume at the same or better model accuracy.

PASS needs all of, over >= 20 draws:
  1. mean final-HV margin >= 0.02 and mean HV-AUC margin >= 0.02, each with one-sided Wilcoxon p < 0.01;
  2. against Rule-Based, paired: final HV and HV-AUC higher (one-sided Wilcoxon p < 0.05 each), and median NLPD
     difference <= 0.
A draw where the candidate's run did not finish counts as margin -1. Draws where a baseline did not finish
are dropped.
    python bench/score.py <baseline results dir> <candidate results dir> <candidate strategy name> [draws...]"""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

BASELINES = ["qEHVI", "IVR-only", "Random-12pct-IVR", "Random-25pct-IVR", "Random-50pct-IVR", "Random-75pct-IVR",
             "Fixed-Mixed", "Rule-Based", "GP-Hedge", "qEHVI-depletion"]
MARGIN, P_FRONT, P_RULE, MIN_DRAWS = 0.02, 0.01, 0.05, 20


def run_metrics(root, draw, strat):
    f = glob.glob(f"{root}/BENCH-{draw}/seed_*/{strat}/{strat}_convergence.csv")
    m = glob.glob(f"{root}/BENCH-{draw}/seed_*/{strat}/{strat}_metadata.json")
    if not f or not m or json.load(open(m[0])).get("status") != "completed":
        return None
    c = pd.read_csv(f[0]); c = c[c.iteration >= 1]
    if c.empty:
        return None
    nl = [k for k in c.columns if k.startswith("metric_nlpd_obj")]
    return dict(final=float(c.metric_hv_ratio.iloc[-1]), auc=float(c.metric_hv_ratio.mean()),
                nlpd=float(c[nl].iloc[-1].mean()))


def score(base_root, cand_root, cand, draws):
    rows = []
    for d in draws:
        B = {s: run_metrics(base_root, d, s) for s in BASELINES}
        B = {s: v for s, v in B.items() if v is not None or s != "qEHVI-depletion"}  # depletion only exists with stocks
        if any(v is None for v in B.values()):
            continue
        a = run_metrics(cand_root, d, cand)
        if a is None:
            rows.append(dict(draw=d, m_final=-1.0, m_auc=-1.0, rb_final=-1.0, rb_auc=-1.0, rb_nlpd=np.inf)); continue
        ok = [v for v in B.values() if v["nlpd"] <= a["nlpd"]] or [min(B.values(), key=lambda v: v["nlpd"])]
        rb = B["Rule-Based"]
        rows.append(dict(draw=d, m_final=a["final"] - max(v["final"] for v in ok), m_auc=a["auc"] - max(v["auc"] for v in ok),
                         rb_final=a["final"] - rb["final"], rb_auc=a["auc"] - rb["auc"], rb_nlpd=a["nlpd"] - rb["nlpd"],
                         cand_final=a["final"], cand_auc=a["auc"], cand_nlpd=a["nlpd"]))
    R = pd.DataFrame(rows)
    p = lambda x: float(wilcoxon(x, alternative="greater").pvalue) if len(x) and np.any(x != 0) else 1.0
    out = dict(n_draws=len(R))
    if len(R):
        out.update(mean_margin_final=R.m_final.mean(), p_margin_final=p(R.m_final - MARGIN),
                   mean_margin_auc=R.m_auc.mean(), p_margin_auc=p(R.m_auc - MARGIN),
                   vs_rule_final=R.rb_final.mean(), p_rule_final=p(R.rb_final),
                   vs_rule_auc=R.rb_auc.mean(), p_rule_auc=p(R.rb_auc), vs_rule_nlpd_median=float(R.rb_nlpd.median()))
        out["PASS"] = bool(len(R) >= MIN_DRAWS and out["mean_margin_final"] >= MARGIN and out["mean_margin_auc"] >= MARGIN
                           and out["p_margin_final"] < P_FRONT and out["p_margin_auc"] < P_FRONT
                           and out["p_rule_final"] < P_RULE and out["p_rule_auc"] < P_RULE and out["vs_rule_nlpd_median"] <= 0)
    return out, R


if __name__ == "__main__":
    base, cand_root, cand = sys.argv[1:4]
    draws = [int(x) for x in sys.argv[4:]] or sorted({int(p.split("BENCH-")[1].split("/")[0]) for p in glob.glob(f"{cand_root}/BENCH-*/")})
    out, R = score(base, cand_root, cand, draws)
    print(R.round(4).to_string(index=False)); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}, indent=1))
