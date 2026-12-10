"""Per-iteration quantities a controller could see, logged so they can be correlated with post-campaign metrics.

State quantities (one per iteration) and option quantities (one per allocation option k):
  menu_pool_var            mean posterior variance over a pool subsample, averaged over objectives
  menu_front_spread        std over posterior samples of the sample-front hypervolume (how unsettled the predicted front is)
  menu_member_total        expected number of pool points on the Pareto front (sum of membership probabilities)
  menu_ls_objk, menu_noise_objk   fitted lengthscale (geometric mean over dims) and noise per objective
  menu_loo_cov90           leave-one-out 90% coverage on the data collected so far, averaged over objectives
  menu_hit_exploit, menu_hit_explore   fraction of past qEHVI / exploration picks that are currently non-dominated
  menu_opt{k}_p_improve    probability (over posterior samples) that option k adds at least one non-dominated point
  menu_opt{k}_member       sum over option k's points of their Pareto-membership probability
  menu_opt{k}_var_red      expected reduction in mean pool posterior variance from evaluating option k
  menu_opt{k}_var_red_front / _far   the same split by Pareto-membership probability of the pool points
  menu_surprise            (after evaluation) mean NLPD of the new observations under the model that chose them
All posterior quantities use the normalized objective space and the normalized pool.
"""

import numpy as np
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume

from resource_allocation.pareto import pareto_mask

DTYPE = torch.double
N_SUB = 1000  # pool subsample for variance-reduction quantities


def loo_z(gp) -> torch.Tensor:
    """Leave-one-out standardized residual (y - mu_loo) / sd_loo per training point, closed form."""
    X, y = gp.train_inputs[0], gp.train_targets
    with torch.no_grad():
        K = gp.covar_module(X).to_dense() + gp.likelihood.noise * torch.eye(len(y), dtype=X.dtype, device=X.device)
        Kinv = torch.linalg.inv(K)
        r = y - gp.mean_module(X)
        d = torch.diagonal(Kinv)
        return (Kinv @ r) / d * torch.sqrt(d)


def _loo_cov90(gp) -> float:
    return float((loo_z(gp).abs() <= 1.645).double().mean())


def state_quantities(model, acq_manager, Y_hist_norm, ref_norm, sources, Y_hist_raw) -> dict:
    out = {}
    F = acq_manager.pool_F  # (S, n, M) posterior samples over the pool
    pool = acq_manager.pool_norm
    S = F.shape[0]
    with torch.no_grad():
        member = torch.stack([pareto_mask(F[s]) for s in range(S)]).double().mean(0)  # (n,)
        hv = Hypervolume(ref_point=ref_norm)
        hvs = [hv.compute(F[s][pareto_mask(F[s])]) for s in range(S)]
        out["menu_front_spread"] = float(np.std(hvs))
        out["menu_member_total"] = float(member.sum())
        sub = pool[:N_SUB]
        var = torch.stack([gp.posterior(sub).variance.squeeze(-1) for gp in model.models], -1)  # (n_sub, M)
        out["menu_pool_var"] = float(var.mean())
        for k, gp in enumerate(model.models):
            ls = gp.covar_module.lengthscale.detach().ravel() if hasattr(gp.covar_module, "lengthscale") else gp.covar_module.base_kernel.lengthscale.detach().ravel()
            out[f"menu_ls_obj{k}"] = float(torch.exp(torch.log(ls).mean()))
            out[f"menu_noise_obj{k}"] = float(gp.likelihood.noise.item())
        out["menu_loo_cov90"] = float(np.mean([_loo_cov90(gp) for gp in model.models]))
    nd = pareto_mask(torch.as_tensor(Y_hist_raw, dtype=DTYPE)).numpy()
    src = np.asarray(sources)
    for name, tag in (("exploit", "qEHVI"), ("explore", "explore")):
        m = src == tag
        out[f"menu_hit_{name}"] = float(nd[m].mean()) if m.any() else np.nan
    acq_manager._member = member
    return out


def option_quantities(model, acq_manager, options, Y_hist_norm, ref_norm) -> dict:
    out = {}
    F, pool, member = acq_manager.pool_F, acq_manager.pool_norm, acq_manager._member
    S = F.shape[0]
    front = Y_hist_norm[pareto_mask(Y_hist_norm)]
    sub = pool[:N_SUB]
    w_front = member[:N_SUB]
    with torch.no_grad():
        for k, opt in enumerate(options):
            pts = torch.as_tensor(opt.all_points, dtype=DTYPE, device=pool.device)
            pts = acq_manager._normalize_points(pts)
            idx = (pool.unsqueeze(1) == pts.unsqueeze(0)).all(-1).any(1).nonzero().squeeze(-1)
            if len(idx) == 0:
                continue
            # probability that at least one option point is non-dominated by the current observed front
            improves = 0
            for s in range(S):
                f = F[s, idx]  # (q, M)
                dominated = (front.unsqueeze(0) >= f.unsqueeze(1)).all(-1).any(1)
                improves += int((~dominated).any())
            out[f"menu_opt{k}_p_improve"] = improves / S
            out[f"menu_opt{k}_member"] = float(member[idx].sum())
            # expected pool variance reduction from conditioning on the option points (noise-free fantasy)
            red_front, red_far, red = 0.0, 0.0, 0.0
            for gp in model.models:
                post = gp.posterior(torch.cat([pts, sub]))
                C = post.mvn.covariance_matrix
                q = pts.shape[0]
                Cbb, Cpb = C[:q, :q], C[q:, :q]
                jitter = 1e-6 * torch.eye(q, dtype=C.dtype, device=C.device)
                r = (Cpb @ torch.linalg.solve(Cbb + jitter, Cpb.T)).diagonal()  # per-pool-point variance reduction
                red += float(r.mean())
                red_front += float((r * w_front).sum() / w_front.sum().clamp_min(1e-9))
                red_far += float((r * (1 - w_front)).sum() / (1 - w_front).sum().clamp_min(1e-9))
            M = len(model.models)
            out[f"menu_opt{k}_var_red"] = red / M
            out[f"menu_opt{k}_var_red_front"] = red_front / M
            out[f"menu_opt{k}_var_red_far"] = red_far / M
    return out


def realized_surprise(model, acq_manager, X_new, Y_new_norm) -> float:
    with torch.no_grad():
        X = acq_manager._normalize_points(torch.as_tensor(X_new, dtype=DTYPE, device=acq_manager.pool_norm.device))
        Y = torch.as_tensor(Y_new_norm, dtype=DTYPE, device=X.device)
        vals = []
        for k, gp in enumerate(model.models):
            post = gp.posterior(X, observation_noise=True)
            mu, var = post.mean.squeeze(-1), post.variance.squeeze(-1)
            vals.append(0.5 * torch.log(2 * np.pi * var) + (Y[:, k] - mu) ** 2 / (2 * var))
        return float(torch.stack(vals).mean())
