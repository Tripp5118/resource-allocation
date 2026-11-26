"""Two checks for the Fe-Co-Ni oracle.

1. Does hardness derived from yield strength help a composition-grouped HV model?
   The HV-YS conversion is fitted inside each training fold; every method is scored
   on the same held-out measured-HV compositions.
2. How much does the hypervolume reference point change the random-search baseline?
   Compares min(Y) - 0.1 (current) with the nadir of the true Pareto front minus a
   margin, for the original and the per-property oracle.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
MAG = ROOT / "FeCoNiVMoCrCuMnCWTaNbAlTiSi-Magnets"
ELEMENTS = ["Fe", "Co", "Ni", "V", "Mo", "Cr", "Cu", "Mn", "C", "W", "Ta", "Nb", "Al", "Ti", "Si"]
RF_PARAMS = dict(n_estimators=134, max_depth=113, min_samples_split=7, random_state=0, n_jobs=-1)
KGF_MM2_TO_MPA = 9.80665

# HV (kgf/mm2) from YS (MPa). Each returns a function fitted on the given rows.
CONVERSIONS = {
    "tabor_fixed": lambda ys, hv: (lambda y: 3.0 * y / KGF_MM2_TO_MPA),
    "proportional_fit": lambda ys, hv: (lambda y, k=float((ys * hv).sum() / (ys * ys).sum()): k * y),
    "linear_fit": lambda ys, hv: (lambda y, p=np.polyfit(ys, hv, 1): np.polyval(p, y)),
}


def hv_check(df, key):
    hv_meas = df["HV"].notna().to_numpy()
    ys_meas = df["YS"].notna().to_numpy()
    X = df[ELEMENTS].to_numpy()
    out = {}
    folds = list(GroupKFold(5).split(X[hv_meas], groups=key[hv_meas]))
    idx_hv = np.flatnonzero(hv_meas)
    for name in ["measured_only", *CONVERSIONS]:
        errs = []
        for tr, te in folds:
            train_rows = idx_hv[tr]
            test_rows = idx_hv[te]
            held = set(key[test_rows])
            y_tr = np.log10(df["HV"].to_numpy()[train_rows])
            X_tr = X[train_rows]
            if name != "measured_only":
                both = train_rows[ys_meas[train_rows]]
                conv = CONVERSIONS[name](df["YS"].to_numpy()[both], df["HV"].to_numpy()[both])
                add = np.flatnonzero(ys_meas & ~hv_meas & ~np.isin(key, list(held)))
                X_tr = np.vstack([X_tr, X[add]])
                y_tr = np.concatenate([y_tr, np.log10(conv(df["YS"].to_numpy()[add]))])
            pred = RandomForestRegressor(**RF_PARAMS).fit(X_tr, y_tr).predict(X[test_rows])
            errs.append(np.abs(pred - np.log10(df["HV"].to_numpy()[test_rows])))
        e = np.concatenate(errs)
        out[name] = {"mae_log10hv": float(e.mean()), "n_test_rows": int(len(e))}
    both = hv_meas & ys_meas
    ys, hv = df.loc[both, "YS"].to_numpy(), df.loc[both, "HV"].to_numpy()
    out["conversion_fit_on_all_89_rows"] = {
        n: {"mae_hv": float(np.abs(CONVERSIONS[n](ys, hv)(ys) - hv).mean())} for n in CONVERSIONS}
    out["conversion_fit_on_all_89_rows"]["proportional_slope"] = float((ys * hv).sum() / (ys * ys).sum())
    return out


def refpoint_check(Y, budget=200, draws=20, margin_frac=0.05):
    U = np.unique(Y, axis=0)
    w = np.random.default_rng(0).dirichlet(np.ones(U.shape[1]), 300)
    Z = (U - U.mean(0)) / U.std(0)
    keep = np.ones(len(U), bool)
    for a in U[np.unique((Z @ w.T).argmax(0))]:
        keep &= ~((U <= a).all(1) & (U < a).any(1))
    cand = torch.tensor(U[keep], dtype=torch.double)
    front = cand[is_non_dominated(cand)]
    refs = {
        "min_minus_0.1 (current)": torch.tensor(U.min(0) - 0.1, dtype=torch.double),
        f"front_nadir_minus_{margin_frac}_of_front_range": front.min(0).values - margin_frac * (front.max(0).values - front.min(0).values),
    }
    rng = np.random.default_rng(0)
    draws_idx = [rng.choice(len(Y), budget, replace=False) for _ in range(draws)]
    out = {}
    for name, ref in refs.items():
        hv = Hypervolume(ref_point=ref)
        max_hv = hv.compute(front)
        ratios = []
        for d in draws_idx:
            S = torch.tensor(Y[d], dtype=torch.double)
            S = S[(S > ref).all(1)]
            ratios.append(hv.compute(S[is_non_dominated(S)]) / max_hv if len(S) else 0.0)
        out[name] = {"ref_point": [round(float(v), 3) for v in ref], f"random_{budget}_hv_ratio_mean": float(np.mean(ratios)),
                     f"random_{budget}_hv_ratio_min": float(np.min(ratios))}
    return out


def main():
    df = pd.read_csv(ROOT / "data" / "FeNiCo_comp-prop.csv")
    df[ELEMENTS] = df[ELEMENTS] / 100.0
    key = df[ELEMENTS].round(4).astype(str).agg("|".join, axis=1).to_numpy()
    report = {"hv_from_ys_grouped_cv": hv_check(df, key)}

    Xd = pd.read_csv(MAG / "design_space_inputs.csv")[ELEMENTS].to_numpy()
    pp = MAG / "per_property"
    new = np.column_stack([joblib.load(pp / "Ms_RFR.pkl").predict(Xd), -joblib.load(pp / "LogHc_RFR.pkl").predict(Xd),
                           joblib.load(pp / "LogHv_RFR.pkl").predict(Xd)])
    old_raw = pd.read_csv(MAG / "design_space_predictions.csv")
    old = np.column_stack([old_raw["Ms"], -old_raw["LogHC"], old_raw["LogHV"]])
    report["reference_point"] = {"original_oracle": refpoint_check(old), "per_property_oracle": refpoint_check(new)}
    (pp / "check_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
