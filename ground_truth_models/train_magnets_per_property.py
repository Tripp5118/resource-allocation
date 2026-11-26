"""Train one random forest per Fe-Co-Ni property on measured values only.

Targets: Ms, log10(Hc), log10(HV), each fitted on the rows where that property was
measured (no imputed values, no HV derived from yield strength). Reports a random
80/20 row split (with train/test composition overlap) and a composition-grouped
5-fold CV, compares how hard the resulting design space is against the original
oracle, and writes the oracle's predictions over the design space.

Usage: python ground_truth_models/train_magnets_per_property.py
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
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, train_test_split

ROOT = Path(__file__).resolve().parent
MAG = ROOT / "FeCoNiVMoCrCuMnCWTaNbAlTiSi-Magnets"
OUT = MAG / "per_property"
ELEMENTS = ["Fe", "Co", "Ni", "V", "Mo", "Cr", "Cu", "Mn", "C", "W", "Ta", "Nb", "Al", "Ti", "Si"]
RF_PARAMS = dict(n_estimators=134, max_depth=113, min_samples_split=7, random_state=0, n_jobs=-1)
SEED = 0


def rf():
    return RandomForestRegressor(**RF_PARAMS)



def evaluate(X, y, groups):
    keys = pd.Series(groups)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED)
    m = rf().fit(X[tr], y[tr])
    overlap = keys.iloc[te].isin(set(keys.iloc[tr])).mean()
    res = {"rows": len(y), "unique_compositions": int(keys.nunique()),
           "random_split": {"r2": r2_score(y[te], m.predict(X[te])),
                            "mae": mean_absolute_error(y[te], m.predict(X[te])),
                            "test_rows_whose_composition_is_in_train": float(overlap)}}
    pred = np.empty_like(y)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        pred[te] = rf().fit(X[tr], y[tr]).predict(X[te])
    res["grouped_cv"] = {"r2": r2_score(y, pred), "mae": mean_absolute_error(y, pred)}
    return res


def difficulty(Y, budget=200, draws=20):
    """Pareto size of the full space and how close random search gets with `budget` points."""
    U = np.unique(Y, axis=0)
    # Drop points dominated by strong anchors (best under random weightings) before the O(n^2) exact pass.
    w = np.random.default_rng(SEED).dirichlet(np.ones(U.shape[1]), 300)
    Z = (U - U.mean(0)) / U.std(0)
    keep = np.ones(len(U), bool)
    for a in U[np.unique((Z @ w.T).argmax(0))]:
        keep &= ~((U <= a).all(1) & (U < a).any(1))
    Yt = torch.tensor(U, dtype=torch.double)
    cand = torch.tensor(U[keep], dtype=torch.double)
    front = cand[is_non_dominated(cand)]
    ref = Yt.min(0).values - 0.1
    hv = Hypervolume(ref_point=ref)
    max_hv = hv.compute(front)
    rng = np.random.default_rng(SEED)
    ratios = []
    for _ in range(draws):
        S = torch.tensor(Y[rng.choice(len(Y), budget, replace=False)], dtype=torch.double)
        ratios.append(hv.compute(S[is_non_dominated(S)]) / max_hv)
    return {"pareto_points": int(len(front)), "unique_outputs": int(len(Yt)),
            f"random_{budget}_hv_ratio_mean": float(np.mean(ratios)),
            f"random_{budget}_hv_ratio_min": float(np.min(ratios))}


def main():
    df = pd.read_csv(ROOT / "data" / "FeNiCo_comp-prop.csv")
    df[ELEMENTS] = df[ELEMENTS] / 100.0  # dataset is in at%, the design space in fractions
    key = df[ELEMENTS].round(4).astype(str).agg("|".join, axis=1).to_numpy()
    targets = {"Ms": df["Ms"], "LogHc": np.log10(df["Hc"]), "LogHv": np.log10(df["HV"])}

    OUT.mkdir(exist_ok=True)
    report = {"properties": {}}
    models = {}
    for name, t in targets.items():
        ok = t.notna().to_numpy()
        X, y, g = df.loc[ok, ELEMENTS].to_numpy(), t[ok].to_numpy(), key[ok]
        report["properties"][name] = evaluate(X, y, g)
        models[name] = rf().fit(X, y)
        joblib.dump(models[name], OUT / f"{name}_RFR.pkl")

    Xd = pd.read_csv(MAG / "design_space_inputs.csv")[ELEMENTS].to_numpy()
    pred = pd.DataFrame({k: models[k].predict(Xd) for k in ("Ms", "LogHc", "LogHv")})
    pred.rename(columns={"LogHc": "LogHC", "LogHv": "LogHV"}).to_csv(OUT / "design_space_predictions.csv", index=False)
    new = np.column_stack([pred["Ms"], -pred["LogHc"], pred["LogHv"]])
    old_raw = pd.read_csv(MAG / "design_space_predictions.csv")
    old = np.column_stack([old_raw["Ms"], -old_raw["LogHC"], old_raw["LogHV"]])
    report["design_space_difficulty"] = {
        "objectives": "Ms, -log10(Hc), log10(HV), all maximized",
        "original_oracle": difficulty(old),
        "per_property_oracle": difficulty(new),
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
