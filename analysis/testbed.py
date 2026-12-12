"""Branching test bed: what does each split actually do, from the same state, on problems of varied character?

A campaign is the paper's loop with the paper's parts: GPModelManager (one SingleTaskGP per objective, refit by
marginal likelihood every iteration), qLogEHVI for the exploitation points, greedy integrated variance reduction
(IVR) for the exploration points, q = 2, 40 iterations after 5 initial points. Differences from batched_runs.py, for
speed: the true objective values are precomputed on a fixed candidate pool (evaluation is a lookup), and the pool is
fixed instead of a fresh Sobol sample each iteration.

Base strategy (fixed, never reads the state): each run draws a share p from {0, .25, .5, .75, 1}; each batch's IVR
count k is Binomial(2, p), drawn in advance for the whole run.

Measured at every iteration t, from the same state, for every split k in {0, 1, 2}: the batch the split picks, its
true values, the refit GP, and the true outcomes after that batch (HV ratio of the measured points, pool NLPD and
90% coverage of the refit GP, HV ratio of the GP's predicted front, Pareto recall). The run then continues with
the drawn k. At the branch iterations every other split is also continued to the end with the same later k's, so
the final outcomes of all three splits from one state are known.

Features are everything computable at t from the data so far (no true values): see features().

Problems: generated instances with random character (see make_generated), and MP-D, Fe-Co-Ni and SYN-PEAKS with
truth precomputed on a pool.

Run one campaign:  python analysis/testbed.py <problem> <instance> <seed> <out_dir> [fixed share]
  problem: GEN (instance = generator seed), MP-D, Magnets, SYN-PEAKS"""
import os
import pickle
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from botorch.utils.multi_objective.hypervolume import Hypervolume  # noqa: E402

from resource_allocation import menu_metrics  # noqa: E402
from resource_allocation.acq_ucb import AcquisitionFunctionManager  # noqa: E402
from resource_allocation.gp_models import GPModelManager  # noqa: E402
from resource_allocation.oracle_metrics import OracleMetrics  # noqa: E402
from resource_allocation.pareto import pareto_mask  # noqa: E402

DTYPE = torch.double
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INIT, ITERS, Q, MC = 5, 40, 2, 128
BRANCH_AT = (2, 8, 16, 26)
SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)
CACHE = Path(os.environ.get("TESTBED_CACHE", "/tmp/claude-1002/s/403556383855/scratchpad/testbed_cache"))
# Explore arm: "varred" (IVR, the frozen benchmark) or "ucb" (scalarized UCB, beta 2, random weights per pick).
# With ucb the random-numbers-only continuation (null=1) is skipped: the IVR run already measured that spread.
EXPLORE = os.environ.get("TESTBED_EXPLORE", "varred")


# ---------------------------------------------------------------- problems
def simplex_grid(d, step):
    n = int(round(1 / step))
    out = []
    def rec(prefix, left):
        if len(prefix) == d - 1:
            out.append(prefix + [left])
            return
        for i in range(left + 1):
            rec(prefix + [i], left - i)
    rec([], n)
    return np.array(out, float) / n


def make_generated(inst):
    """A two-objective problem with random character. Every choice is drawn from inst:
    dimension 3-6 on a simplex grid; objective 1 linear, objective 2 a random mix of the negated trend (trade-off
    strength rho) and quadratic terms; 0-6 smooth bumps (width .08-.3) on one or both objectives; random Fourier
    texture of random lengthscale and amplitude; with probability 1/2, 1-3 narrow hidden peaks on both objectives
    (width .04-.08) that lift points above the base front; observation noise 0, 1% or 3% of the objective range."""
    r = np.random.default_rng(10_000 + inst)
    d = int(r.choice([3, 4, 5, 6]))
    X = simplex_grid(d, {3: 0.02, 4: 0.05, 5: 0.1, 6: 0.1}[d])
    a = r.uniform(0.5, 1.5, d)
    rho = r.uniform(0.2, 1.2)
    B = r.normal(0, r.uniform(0, 0.6), (d, d)); B = (B + B.T) / 2
    f1 = X @ a
    f2 = -rho * (X @ a) + X @ r.normal(0, 0.3, d) + np.einsum("ni,ij,nj->n", X, B, X)
    desc = dict(d=d, n=len(X), rho=rho)
    nb = int(r.integers(0, 7))
    for _ in range(nb):
        c, w, amp = X[r.integers(len(X))], r.uniform(0.08, 0.3), r.uniform(0.2, 1.0) * r.choice([-1, 1])
        g = amp * np.exp(-((X - c) ** 2).sum(1) / (2 * w ** 2))
        which = r.integers(3)
        f1 = f1 + g * (which != 1); f2 = f2 + g * (which != 0)
    tex = r.uniform(0, 0.4); ell = r.uniform(0.08, 0.4)
    for f in (0, 1):
        W = r.normal(0, 1 / ell, (40, d)); ph = r.uniform(0, 2 * np.pi, 40)
        t = np.cos(X @ W.T + ph) @ r.normal(0, 1, 40) / np.sqrt(20)
        if f == 0: f1 = f1 + tex * t * f1.std()
        else: f2 = f2 + tex * t * f2.std()
    desc.update(bumps=nb, texture=tex, texture_ls=ell)
    Y = np.column_stack([f1, f2])
    npk = int(r.integers(1, 4)) if r.random() < 0.5 else 0
    if npk:
        nd = pareto_mask(torch.as_tensor(Y)).numpy()
        far = np.linalg.norm(X[:, None] - X[nd][None], axis=-1).min(1) > 0.25
        cand = np.where(far)[0] if far.any() else np.arange(len(X))
        for c in X[r.choice(cand, npk, replace=False)]:
            w = r.uniform(0.04, 0.08)
            g = np.exp(-((X - c) ** 2).sum(1) / (2 * w ** 2))
            Y = Y + g[:, None] * r.uniform(0.3, 0.8) * (Y.max(0) - Y.min(0))
    desc.update(peaks=npk)
    noise = float(r.choice([0, 0.01, 0.03]))
    desc.update(noise=noise)
    return X, Y, noise * (Y.max(0) - Y.min(0)), desc


def make_real(name, n_pool=3000):
    f = CACHE / f"{name}.npz"
    if f.exists():
        z = np.load(f)
        return z["X"], z["Y"], np.zeros(z["Y"].shape[1]), dict(d=z["X"].shape[1], n=len(z["X"]), real=name)
    from resource_allocation.experiments.config import EXPERIMENTS
    from resource_allocation.design_space import DesignSpace
    from resource_allocation.truth_interface import TruthModelEvaluator
    cfg = EXPERIMENTS[{"MP-D": "MP-D_MAIN", "Magnets": "Magnets-MAIN", "SYN-PEAKS": "SYN-PEAKS_MAIN"}[name]]
    P = lambda v: str(REPO / v) if isinstance(v, str) else v
    ds = DesignSpace(components=cfg["components"], step=cfg["step"], seed=cfg["setup_seed"], groups=cfg.get("groups"))
    X = ds.space if len(ds.space) <= n_pool else ds.space[np.random.default_rng(0).choice(len(ds.space), n_pool, replace=False)]
    ev = TruthModelEvaluator(model_path=P(cfg["model_path"]), x_scaler_path=P(cfg["x_scaler_path"]),
                             y_scaler_path=P(cfg["y_scaler_path"]), postprocess_outputs=cfg["postprocess_fn"],
                             normalize_outputs=False)
    Y = ev.evaluate(X).y
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, X=X, Y=Y)
    return X, Y, np.zeros(Y.shape[1]), dict(d=X.shape[1], n=len(X), real=name)


# ---------------------------------------------------------------- one campaign
class Campaign:
    def __init__(self, X, Y, noise_sd, seed):
        self.X, self.Y = X, Y
        self.rng = np.random.default_rng(seed)
        self.noise_sd = noise_sd
        lo, hi = X.min(0), X.max(0)
        hi = np.where(hi > lo, hi, lo + 1e-6)
        self.bounds = torch.tensor(np.stack([lo, hi]), dtype=DTYPE)
        samp = Y[np.random.default_rng(1).choice(len(Y), 100, replace=False)]
        self.mean, self.std = samp.mean(0), samp.std(0)
        self.ref_raw = Y.min(0) - 0.1
        Yn = (Y - self.mean) / self.std
        self.oracle = OracleMetrics(X, Y, Yn, self.ref_raw)
        self.gpm = GPModelManager(bounds=self.bounds)
        self.M = Y.shape[1]
        self.acq = AcquisitionFunctionManager(bounds=self.bounds, n_objectives=self.M, explore_acq=EXPLORE)
        # observation noise is drawn once per pool point, so every branch sees the same measured value
        self.Yobs = Y + self.rng.normal(0, 1, Y.shape) * noise_sd

    def fit(self, idx):
        torch.manual_seed(0)
        Yn = (self.Yobs[idx] - self.mean) / self.std
        return self.gpm.fit_model(torch.tensor(self.X[idx]), torch.tensor(Yn))

    def outcomes(self, model, idx):
        hv_meas = float(Hypervolume(ref_point=torch.as_tensor(self.ref_raw, dtype=DTYPE)).compute(
            torch.as_tensor(self.Y[idx])[pareto_mask(torch.as_tensor(self.Y[idx]))]))
        m = self.oracle.compute(model, self.gpm, self.X[idx], hv_meas)
        avg = lambda key: float(np.mean([m[f"metric_{key}_obj{j}"] for j in range(self.M)]))
        return dict(HV=m["metric_hv_ratio"], NLPD=avg("nlpd"), COV=avg("cov90"), NLPD_front=avg("nlpd_front"),
                    INF_HV=m["metric_inferred_hv_ratio"], RECALL=m["metric_pareto_recall"])

    def options(self, model, idx, seed_off=0):
        """The batches of k = 0, 1, 2 IVR points (index into the pool), and the allocation objects. The random
        numbers (MC samples, posterior paths) are seeded by the data size, so branches share them; seed_off != 0
        gives a replicate that differs only in those random numbers."""
        torch.manual_seed(len(idx) + 1_000_003 * seed_off)
        avail = np.setdiff1d(np.arange(len(self.X)), idx)
        Xa = torch.tensor(self.X[avail], dtype=DTYPE)
        Yn = torch.tensor((self.Yobs[idx] - self.mean) / self.std, dtype=DTYPE, device=DEV)
        front, ref = self.acq.compute_pareto_front(Yn)
        res = self.acq.compute_all_allocations(model, front, ref, MC, Q, Xa)
        batches = []
        for opt in res.options:  # ordered k = 0 (all qEHVI), 1, 2
            P = opt.all_points
            j = [avail[np.argmin(np.abs(self.X[avail] - p).sum(1))] for p in P]
            batches.append(np.array(j))
        return batches, res.options, front, ref, Yn


def features(c, model, idx, opts, front, ref, Yn, hist, k_hist):
    """Everything computable at this iteration from the data so far (no true values)."""
    f = {}
    q = menu_metrics.state_quantities(model, c.acq, Yn, ref, hist["src"], c.Yobs[idx])
    q.update(menu_metrics.option_quantities(model, c.acq, opts, Yn, ref))
    f.update({k.replace("menu_", ""): v for k, v in q.items()})
    Yo = torch.as_tensor(c.Yobs[idx])
    nd = pareto_mask(Yo)
    f["hv_measured_raw"] = float(Hypervolume(ref_point=torch.as_tensor(c.Yobs[idx].min(0) - 0.1 * c.std)).compute(Yo[nd]))
    f["hv_norm"] = float(Hypervolume(ref_point=ref).compute(Yn[pareto_mask(Yn)]))
    f["pareto_size"] = int(nd.sum()); f["n_data"] = len(idx)
    for j, opt in enumerate(opts):
        f[f"opt{j}_ehvi"] = opt.hypervolume_improvement
        f[f"opt{j}_mi"] = opt.information_gain
    # GP details: lengthscales (min / max over dims), output scale, noise, LOO NLPD and coverage per objective
    for m, gp in enumerate(model.models):
        ls = gp.covar_module.lengthscale.detach().ravel() if hasattr(gp.covar_module, "lengthscale") else gp.covar_module.base_kernel.lengthscale.detach().ravel()
        f[f"ls_min_obj{m}"], f[f"ls_max_obj{m}"] = float(ls.min()), float(ls.max())
        os_ = getattr(gp.covar_module, "outputscale", None)
        f[f"outscale_obj{m}"] = float(os_) if os_ is not None else np.nan
        X_, y_ = gp.train_inputs[0], gp.train_targets
        with torch.no_grad():
            K = gp.covar_module(X_).to_dense() + gp.likelihood.noise * torch.eye(len(y_), dtype=X_.dtype)
            Ki = torch.linalg.inv(K)
            dd = torch.diagonal(Ki)
            res = (Ki @ (y_ - gp.mean_module(X_))) / dd
            z = res * torch.sqrt(dd)
            f[f"loo_nlpd_obj{m}"] = float((0.5 * torch.log(2 * np.pi / dd) + 0.5 * z ** 2).mean())
            f[f"loo_absz_obj{m}"] = float(z.abs().mean())
            f[f"loo_maxz_obj{m}"] = float(z.abs().max())
            f[f"loo_z_last2_obj{m}"] = float(z[-2:].abs().mean())  # the latest batch
    # the candidate points: posterior mean and sd per objective, distance to data, Pareto membership
    pool = c.acq.pool_norm
    Xtr = model.models[0].train_inputs[0]
    for j, name in ((0, "ehvi"), (2, "ivr")):
        P = c.acq._normalize_points(torch.as_tensor(opts[j].all_points, dtype=DTYPE))
        with torch.no_grad():
            post = model.posterior(P)
            mu, sd = post.mean, post.variance.clamp_min(0).sqrt()
            dist = torch.cdist(P, Xtr).min(1).values
            sel = (pool.unsqueeze(1) == P.unsqueeze(0)).all(-1).any(1).nonzero().squeeze(-1)
        for p in range(P.shape[0]):
            for m in range(c.M):
                f[f"{name}{p}_mu{m}"], f[f"{name}{p}_sd{m}"] = float(mu[p, m]), float(sd[p, m])
            f[f"{name}{p}_dist"] = float(dist[p])
        f[f"{name}_member_max"] = float(c.acq._member[sel].max()) if len(sel) else np.nan
        f[f"{name}_pair_dist"] = float(torch.cdist(P[:1], P[1:]).min()) if P.shape[0] > 1 else np.nan
    with torch.no_grad():
        f["data_spread"] = float(torch.pdist(Xtr).mean())
        f["front_mu_sd"] = float(Yn[pareto_mask(Yn)].std()) if nd.sum() > 1 else 0.0
    # history the controller has seen
    f["k_lag1"] = k_hist[-1] if k_hist else np.nan
    f["share_so_far"] = float(np.mean(k_hist)) / 2 if k_hist else np.nan
    f["cum_var_red_queried"] = hist["cum_var_red"]
    f["hv_gain_lag1"] = hist["hv_gain"][-1] if hist["hv_gain"] else np.nan
    f["surprise_lag1"] = hist["surprise"][-1] if hist["surprise"] else np.nan
    f["surprise_ivr_cum"], f["surprise_qehvi_cum"] = hist["sur_ivr"], hist["sur_q"]
    return f


def load(problem, inst, seed):
    X, Y, noise_sd, desc = make_generated(inst) if problem == "GEN" else make_real(problem)
    return Campaign(X, Y, noise_sd, seed), desc, np.random.default_rng(seed).choice(len(X), INIT, replace=False)


def run_fixed(problem, inst, seed, share, out_dir):
    """Fixed share, no branches or features: k ~ Binomial(2, share) per batch. Final outcomes only."""
    t0 = time.time()
    c, desc, idx = load(problem, inst, seed)
    ks = np.random.default_rng(seed + 11).binomial(2, share, ITERS)
    model = c.fit(idx)
    for t in range(ITERS):
        b, *_ = c.options(model, idx)
        idx = np.concatenate([idx, b[ks[t]]])
        model = c.fit(idx)
    out = dict(desc=desc, share=share, ks=ks, final=c.outcomes(model, idx), seconds=time.time() - t0)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / f"fixed_{problem}_{inst}_{seed}_{share}.pkl", "wb") as fh:
        pickle.dump(out, fh)
    return out


def cheap_explore_value(c, model, opts):
    """The one-step search's passing feature ehvi1_mu * ehvi1_sd: posterior mean times sd of the second qEHVI point,
    each averaged over objectives (testbed.features() names: ehvi1_mu{m}, ehvi1_sd{m})."""
    P = c.acq._normalize_points(torch.as_tensor(opts[0].all_points, dtype=DTYPE))
    with torch.no_grad():
        post = model.posterior(P[1:2])
    return float(post.mean.mean()) * float(post.variance.clamp_min(0).sqrt().mean())


def run_policy(problem, inst, seed, out_dir):
    """T10 rule: explore (k = 2) when the second qEHVI point's mean x sd is below the median of its earlier values in
    this run, else exploit (k = 0); k = 1 for the first 3 batches. Final outcomes only, like run_fixed."""
    t0 = time.time()
    c, desc, idx = load(problem, inst, seed)
    model = c.fit(idx)
    vals, ks = [], []
    for t in range(ITERS):
        b, opts, *_ = c.options(model, idx)
        v = cheap_explore_value(c, model, opts)
        k = 1 if t < 3 else (2 if v < np.median(vals) else 0)
        vals.append(v); ks.append(k)
        idx = np.concatenate([idx, b[k]])
        model = c.fit(idx)
    out = dict(desc=desc, policy="cheap_explore", ks=np.array(ks), final=c.outcomes(model, idx), seconds=time.time() - t0)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / f"policy_{problem}_{inst}_{seed}.pkl", "wb") as fh:
        pickle.dump(out, fh)
    return out


def run(problem, inst, seed, out_dir, check=False):
    """check=True also continues the main run's own split from the first branch point with the same random numbers
    (stored with null=-1); it must reproduce the main run (test T2)."""
    t0 = time.time()
    c, desc, idx0 = load(problem, inst, seed)
    X = c.X
    rng = np.random.default_rng([seed, inst, zlib.crc32(problem.encode())])  # share and k's differ across problems
    share = float(rng.choice(SHARES))
    ks = rng.binomial(2, share, ITERS)

    def continue_from(idx, t_start, seed_off=0):
        """Play the drawn k's from iteration t_start to the end. Snapshots are keyed by the number of batches
        since the branch decision, the branch batch included (main-run equivalent: rows[t_branch + h]["now"])."""
        idx = idx.copy()
        snaps = {}
        model = c.fit(idx)
        for t in range(t_start, ITERS):
            b, *_ = c.options(model, idx, seed_off)
            idx = np.concatenate([idx, b[ks[t]]])
            model = c.fit(idx)
            h = t - t_start + 2
            if h in (2, 4, 9) or t == ITERS - 1:
                snaps["end" if t == ITERS - 1 else h] = c.outcomes(model, idx)
        return snaps

    rows, branches = [], []
    idx = idx0.copy()
    src = ["init"] * INIT
    hist = dict(src=src, cum_var_red=0.0, hv_gain=[], surprise=[], sur_ivr=0.0, sur_q=0.0)
    model = c.fit(idx)
    for t in range(ITERS):
        batches, opts, front, ref, Yn = c.options(model, idx)
        feat = features(c, model, idx, opts, front, ref, Yn, hist, list(ks[:t]))
        now = c.outcomes(model, idx)
        row = dict(problem=problem, inst=inst, seed=seed, share=share, t=t, k=int(ks[t]), **{f"f_{k}": v for k, v in feat.items()},
                   **{f"now_{k}": v for k, v in now.items()})
        models_after = {}
        for kk in range(3):
            idx_k = np.concatenate([idx, batches[kk]])
            m_k = c.fit(idx_k)
            models_after[kk] = m_k
            for k2, v in c.outcomes(m_k, idx_k).items():
                row[f"y1_{k2}_k{kk}"] = v
        rows.append(row)
        if t in BRANCH_AT:
            # the other two splits, continued with the same later k's and random numbers; the main run is the third.
            # null=1: the main run's own split continued with different random numbers only (MC samples, posterior
            # paths), so main minus null is the spread that comes from the random numbers alone.
            jobs = [(kk, 0) for kk in range(3) if kk != ks[t]] + ([(int(ks[t]), 1)] if EXPLORE == "varred" else [])
            if check and t == BRANCH_AT[0]:
                jobs.append((int(ks[t]), -1))
            for kk, null in jobs:
                snaps = continue_from(np.concatenate([idx, batches[kk]]), t + 1, max(null, 0))
                branches.append(dict(problem=problem, inst=inst, seed=seed, t=t, k=kk, null=null, **{f"{h}_{k2}": v for h, s in snaps.items() for k2, v in s.items()}))
        # advance the main run with the drawn k
        kk = int(ks[t])
        new = batches[kk]
        with torch.no_grad():
            sur = menu_metrics.realized_surprise(model, c.acq, X[new], (c.Yobs[new] - c.mean) / c.std)
        hist["surprise"].append(sur)
        hist["sur_ivr"] += sur * (kk / 2); hist["sur_q"] += sur * (1 - kk / 2)
        hist["cum_var_red"] += feat.get(f"opt{kk}_var_red", 0.0)
        hv_before = feat["hv_norm"]
        idx = np.concatenate([idx, new])
        src = src + ["qEHVI"] * (Q - kk) + ["explore"] * kk
        hist["src"] = src
        model = models_after[kk]
        Yn2 = torch.tensor((c.Yobs[idx] - c.mean) / c.std, dtype=DTYPE)
        hist["hv_gain"].append(float(Hypervolume(ref_point=ref).compute(Yn2[pareto_mask(Yn2)])) - hv_before)
    final = c.outcomes(model, idx)
    out = dict(desc=desc, share=share, ks=ks, rows=rows, branches=branches, final=final, seconds=time.time() - t0)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / f"{problem}_{inst}_{seed}.pkl", "wb") as fh:
        pickle.dump(out, fh)
    return out


if __name__ == "__main__":
    p, inst, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    if os.environ.get("TESTBED_ITERS"):
        ITERS = int(os.environ["TESTBED_ITERS"])
        BRANCH_AT = tuple(b for b in BRANCH_AT if b < ITERS - 1)
    if len(sys.argv) > 5 and sys.argv[5] == "policy":  # T10 rule
        r = run_policy(p, inst, seed, out)
        print(f"policy {p} {inst} {seed} share {np.mean(r['ks']) / 2:.2f} final {r['final']} in {r['seconds']:.0f}s")
        sys.exit()
    if len(sys.argv) > 5:  # fixed share
        r = run_fixed(p, inst, seed, float(sys.argv[5]), out)
        print(f"fixed {p} {inst} {seed} share {r['share']} final {r['final']} in {r['seconds']:.0f}s")
        sys.exit()
    r = run(p, inst, seed, out)
    print(f"{p} {inst} {seed} share {r['share']} final {r['final']} in {r['seconds']:.0f}s")
