"""Score a candidate allocator against reference strategies on benchmark draws (bar revised 2026-12-10).

Per run, from the logged convergence rows (iteration >= 1):
  final = last row's HV ratio;  speed = mean HV ratio over all rows (higher = the front is found sooner);
  nlpd  = last row's pool NLPD, averaged over objectives;  share = fraction of points from IVR.
References, per draw:
  OWN-SHARE   random allocation at the candidate's own realized share on that draw: the fixed-share runs
              (qEHVI, Random-12/25/50/75, IVR-only) interpolated linearly at their own realized shares. Beating it means the
              candidate's decisions matter, not just how much it explores.
  ONE-SIZE    random allocation at one share for every draw: the candidate's mean share over all draws,
              interpolated the same way. Beating it means adapting the share to the problem pays.
  RULE-BASED  the deterministic controller coded from the original LLM rules.
The candidate BEATS a reference if, paired over draws, it is better on at least one of {final, speed, nlpd}
(one-sided Wilcoxon p < 0.05; lower nlpd is better) and significantly worse on none (p < 0.05 the other way).
PASS = >= 20 draws and the candidate beats all three references.
A draw where the candidate's run did not finish counts as final = speed = 0 and nlpd = worst baseline + 1.
Draws where a baseline did not finish are dropped.
    python bench/score.py <baseline results dir> <candidate results dir> <candidate strategy name> [draws...]"""
import glob, json, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

FIXED = {"qEHVI": 0.0, "Random-12pct-IVR": 0.12, "Random-25pct-IVR": 0.25, "Random-50pct-IVR": 0.5,
         "Random-75pct-IVR": 0.75, "IVR-only": 1.0}
BASELINES = list(FIXED) + ["Fixed-Mixed", "Rule-Based", "GP-Hedge", "qEHVI-depletion"]
P, MIN_DRAWS, OBJ = 0.05, 20, {"final": 1, "speed": 1, "nlpd": -1}


def run_metrics(root, draw, strat):
    f = glob.glob(f"{root}/BENCH-{draw}/seed_*/{strat}/{strat}_convergence.csv")
    m = glob.glob(f"{root}/BENCH-{draw}/seed_*/{strat}/{strat}_metadata.json")
    if not f or not m or json.load(open(m[0])).get("status") != "completed":
        return None
    c = pd.read_csv(f[0]); c = c[c.iteration >= 1]
    if c.empty:
        return None
    nl = [k for k in c.columns if k.startswith("metric_nlpd_obj")]
    return dict(final=float(c.metric_hv_ratio.iloc[-1]), speed=float(c.metric_hv_ratio.mean()),
                nlpd=float(c[nl].iloc[-1].mean()), share=float(c.selected_n_exp.sum() / (2 * len(c))))


def at_share(B, s):
    """Fixed-share runs of one draw, interpolated linearly at share s, placed at their realized shares."""
    pts = sorted((B[n]["share"], n) for n in FIXED)
    return {k: float(np.interp(s, [x for x, _ in pts], [B[n][k] for _, n in pts])) for k in OBJ}


def beats(R, ref):
    out = {}
    for k, sign in OBJ.items():
        d = sign * (R[f"cand_{k}"] - R[f"{ref}_{k}"])
        nz = np.any(d != 0)
        out[k] = dict(mean=float(sign * d.mean()),
                      p_better=float(wilcoxon(d, alternative="greater").pvalue) if nz else 1.0,
                      p_worse=float(wilcoxon(d, alternative="less").pvalue) if nz else 1.0)
    win = any(v["p_better"] < P for v in out.values()) and not any(v["p_worse"] < P for v in out.values())
    return win, out


def score(base_root, cand_root, cand, draws):
    rows = []
    for d in draws:
        B = {s: run_metrics(base_root, d, s) for s in BASELINES}
        B = {s: v for s, v in B.items() if v is not None or s != "qEHVI-depletion"}  # depletion only exists with stocks
        if any(v is None for v in B.values()):
            continue
        a = run_metrics(cand_root, d, cand) or dict(final=0.0, speed=0.0, nlpd=max(v["nlpd"] for v in B.values()) + 1,
                                                    share=np.nan)
        rows.append(dict(draw=d, B=B, **{f"cand_{k}": v for k, v in a.items()}))
    if not rows:
        return dict(n_draws=0, PASS=False), pd.DataFrame()
    R = pd.DataFrame(rows)
    one = float(np.nanmean(R.cand_share))
    for i, r in R.iterrows():
        own = at_share(r.B, one if np.isnan(r.cand_share) else r.cand_share)
        for ref, v in [("own", own), ("one", at_share(r.B, one)), ("rule", r.B["Rule-Based"])]:
            for k in OBJ:
                R.loc[i, f"{ref}_{k}"] = v[k]
    R = R.drop(columns="B")
    out = dict(n_draws=len(R), candidate_mean_share=round(one, 3))
    wins = {}
    for ref, name in [("own", "OWN-SHARE"), ("one", "ONE-SIZE"), ("rule", "RULE-BASED")]:
        wins[name], out[name] = beats(R, ref)
        out[name]["BEATS"] = wins[name]
    out["PASS"] = bool(len(R) >= MIN_DRAWS and all(wins.values()))
    return out, R


if __name__ == "__main__":
    base, cand_root, cand = sys.argv[1:4]
    draws = [int(x) for x in sys.argv[4:]] or sorted({int(p.split("BENCH-")[1].split("/")[0]) for p in glob.glob(f"{cand_root}/BENCH-*/")})
    out, R = score(base, cand_root, cand, draws)
    print(R.round(4).to_string(index=False))
    print(json.dumps(out, indent=1, default=lambda v: round(v, 4) if isinstance(v, float) else v))
